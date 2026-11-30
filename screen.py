#!/usr/bin/env python
"""screen.py - which dials matter? One-at-a-time screening around a baseline config.

Trains a baseline a few times (to measure noise), then moves each dial with everything else fixed.
A dial "matters" if the F1 change is bigger than the noise. Jobs can run in parallel (--workers).
Uses the same pipeline as window_search.py (train, sweep_thresholds.py, detect, evaluate).

  python screen.py --dry            # print the plan and estimated cost, train nothing
  python screen.py --workers 3      # run it (safe to stop and restart: finished runs are reused)
  python screen.py --report         # re-print the table from finished runs

Run from ~/COMET with the venv active.
"""
import argparse, glob, json, math, os, re, statistics as st, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TRAIN_PCT = "99.5"
EXTRA_PCTS = ["99.0", "99.9"]
BASE = dict(window_size=60, stride=10, train_test_split=0.2, hidden_size=32, num_layers=1,
            epochs=3, batch_size=128, learning_rate=0.005)
DIALS = {"window_size": [30, 120], "stride": [5, 20], "hidden_size": [16, 64],
         "num_layers": [2], "epochs": [5], "learning_rate": [0.001, 0.01]}
LOCK = threading.Lock()


def est(cfg):
    """Rough minutes. Window/stride rule was measured on CATS; the model-size factors are GUESSES."""
    m = 1.15 * cfg["window_size"] * 10 / cfg["stride"] * (cfg["train_test_split"] / 0.2)
    return m * cfg["epochs"] / 3 * cfg["num_layers"] * (cfg["hidden_size"] / 32) ** 0.5


def make_plan(a):
    runs = [(f"base_r{i}", "base", None, dict(BASE)) for i in range(1, a.repeats + 1)]
    for d in a.dials:
        for v in DIALS[d]:
            runs.append((f"{d}_{v}", d, v, {**BASE, d: v}))
    return runs


def sh(cmd, env):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[2:6])}\n{p.stdout[-800:]}\n{p.stderr[-800:]}")
    return p.stdout


def read_state(path):
    return json.loads(path.read_text()) if path.exists() else {}


def eval_file(a, key, pct):
    f = glob.glob(f"{a.root}/eval/{key}_p{pct}/*_evaluation_summary.json")
    return f[0] if f else None


def is_done(a, key, state):
    ids = state.get(key, {}).get("ids", {})
    return len(ids) == 1 + len(EXTRA_PCTS) and all(eval_file(a, key, p) for p in ids)


def do_run(a, key, cfg, delay):
    time.sleep(delay)
    root, py = Path(a.root), sys.executable
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
    sp = root / "state.json"
    try:
        with LOCK:
            ent = read_state(sp).get(key)
        if not ent:
            t0 = time.time()
            full = dict(window_size=cfg["window_size"], stride=cfg["stride"], threshold_percentile=TRAIN_PCT,
                        **{k: v for k, v in cfg.items() if k not in ("window_size", "stride")})
            cp = root / "configs" / f"{key}.yaml"
            cp.write_text("".join(f"{k}: {v}\n" for k, v in full.items()))
            out = sh([py, "-m", "src.cli", "train", "--dataset-id", str(a.dataset_id), "--config", str(cp)], env)
            base_id = re.search(r"model_id=(\d+)", out).group(1)
            out = sh([py, "sweep_thresholds.py", "--dataset-id", str(a.dataset_id), "--model-id", base_id,
                      "--percentiles", *EXTRA_PCTS], env)
            ids = {TRAIN_PCT: base_id}
            for pct, mid in re.findall(r"percentile=([\d.]+)\s+threshold=\S+\s+new_model_id=(\d+)", out):
                ids[pct] = mid
            ent = {"ids": ids, "train_min": round((time.time() - t0) / 60, 1)}
            with LOCK:
                s = read_state(sp)
                s[key] = ent
                sp.write_text(json.dumps(s, indent=2))
        for pct, mid in ent["ids"].items():
            if eval_file(a, key, pct):
                continue
            od = root / "eval" / f"{key}_p{pct}"
            sh([py, "-m", "src.cli", "detect", "--dataset-id", str(a.dataset_id), "--model-id", mid], env)
            sh([py, "-m", "src.cli", "evaluate", "--dataset-id", str(a.dataset_id), "--model-id", mid,
                "--metadata", a.metadata, "--output-dir", str(od)], env)
        print(f"  done {key}", flush=True)
        return key, None
    except Exception as e:  # keep the other runs going
        print(f"  FAILED {key}: {e}", flush=True)
        return key, str(e)


def results(a, state, runs):
    res = {}
    for key, *_ in runs:
        ids = state.get(key, {}).get("ids", {})
        if not is_done(a, key, state):
            continue
        best = None
        for pct in ids:
            r = json.load(open(eval_file(a, key, pct)))
            if best is None or r["f1"] > best[0]:
                best = (r["f1"], pct, r["precision"], r["recall"])
        res[key] = best
    return res


def write_verdicts(a, vd, mean, sd, band):
    """Save the screen's verdict per dial so tune.py --from-screen can read it."""
    out = {"baseline_f1": mean, "noise_sd": sd, "band": band, "dials": {}}
    for d, levels in vd.items():
        done = [(v, x) for v, x in levels if x is not None]
        kinds = ["matters" if abs(x) > 2 * band else ("maybe" if abs(x) > band else "none") for _, x in done]
        verdict = "matters" if "matters" in kinds else ("maybe" if "maybe" in kinds else "none")
        best = max(done, key=lambda t: t[1]) if done else None
        out["dials"][d] = {"verdict": verdict, "incomplete": len(done) < len(levels), "baseline_value": BASE[d],
                           "best_value": best[0] if best and best[1] > 0 else BASE[d],
                           "levels": [{"value": v, "dF1": x} for v, x in levels]}
    Path(a.root, "verdicts.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {a.root}/verdicts.json (read by tune.py --from-screen)")


def report(a, state, runs):
    res = results(a, state, runs)
    base = [res[k][0] for k, d, _, _ in runs if d == "base" and k in res]
    print("\n== screening result (F1 = best of 3 percentiles per run) ==")
    if not base:
        print("no finished baseline runs yet")
        return
    n, mean = len(base), st.mean(base)
    var = st.variance(base) if n > 1 else 0.0
    sd = math.sqrt((var * (n - 1) + a.noise ** 2 * 2) / (n + 1))   # sample sd, shrunk toward the prior noise
    band = sd * math.sqrt(1 + 1 / n)                                # sd of (single run - baseline mean)
    print(f"baseline: {n} run(s), F1 {', '.join(f'{x:.3f}' for x in base)}  mean {mean:.3f}  noise sd {sd:.3f}")
    print(f"a change counts as real if |dF1| > {2 * band:.3f}, 'maybe' if > {band:.3f}\n")
    print("dial            value    F1     dF1     pct   cost x  verdict")
    size, vd = {}, {}
    for key, d, v, cfg in runs:
        if d == "base":
            continue
        if key not in res:
            print(f"{d:<15} {v:<8} (not finished)")
            vd.setdefault(d, []).append((v, None))
            continue
        f1, pct, _, _ = res[key]
        delta = f1 - mean
        verdict = "MATTERS" if abs(delta) > 2 * band else ("maybe" if abs(delta) > band else "no clear effect")
        if abs(delta) > band:
            verdict += " (better)" if delta > 0 else " (worse)"
        size[d] = max(size.get(d, 0), abs(delta))
        vd.setdefault(d, []).append((v, delta))
        print(f"{d:<15} {v:<8} {f1:<6.3f} {delta:+.3f}  {pct:<5} {est(cfg) / est(BASE):<7.1f} {verdict}")
    if size:
        print("\nbiggest effect per dial: " + ", ".join(f"{d} {x:.3f}" for d, x in sorted(size.items(), key=lambda t: -t[1])))
    print("Caveats: one run per level, so only large effects are visible; dials are moved one at a time (no interactions);")
    print("a dial that does nothing at this baseline could still matter elsewhere.")
    write_verdicts(a, vd, mean, sd, band)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per job (OMP_NUM_THREADS)")
    ap.add_argument("--stagger", type=int, default=45, help="seconds between the first jobs' starts")
    ap.add_argument("--repeats", type=int, default=3, help="baseline runs, used to measure noise")
    ap.add_argument("--noise", type=float, default=0.02, help="prior noise sd of F1")
    ap.add_argument("--dials", default=",".join(DIALS), help="comma list, from: " + ",".join(DIALS))
    ap.add_argument("--root", default="experiments/screen")
    ap.add_argument("--dataset-id", type=int, default=4)
    ap.add_argument("--metadata", default="cats_data/metadata.csv")
    a = ap.parse_args()
    a.dials = [d for d in a.dials.split(",") if d]
    bad = [d for d in a.dials if d not in DIALS]
    if bad:
        sys.exit(f"unknown dial(s): {bad}")
    runs = make_plan(a)
    root = Path(a.root)
    state = read_state(root / "state.json")
    todo = [r for r in runs if not is_done(a, r[0], state)]

    if a.report:
        report(a, state, runs)
        return
    print(f"screen.py: {len(runs)} runs ({len(runs) - len(todo)} already done), workers {a.workers}, "
          f"threads/job {a.threads}" + ("  [dry run]" if a.dry else ""))
    print("run                       est_min  status")
    for key, d, v, cfg in runs:
        print(f"{key:<25} {est(cfg):<8.0f} {'done' if (key, d, v, cfg) not in todo else 'todo'}")
    tot = sum(est(r[3]) for r in todo)
    print(f"\nestimated training still to do: {tot / 60:.1f} h one at a time; about {1.25 * tot / 60 / max(a.workers, 1):.1f} h "
          f"with {a.workers} workers (assumes ~25% slowdown per job). Scoring adds ~10 min per run.")
    print("(model-size factors for hidden/layers/epochs are guesses; the window/stride rule overestimates at stride 20)")
    if a.dry:
        return
    if not Path("sweep_thresholds.py").exists():
        sys.exit("run this from ~/COMET (sweep_thresholds.py not found)")
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "eval").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(a.workers, 1)) as ex:
        futs = [ex.submit(do_run, a, k, c, a.stagger * i if i < a.workers else 0) for i, (k, d, v, c) in enumerate(todo)]
        failed = [f.result() for f in futs if f.result()[1]]
    report(a, read_state(root / "state.json"), runs)
    if failed:
        print(f"\n{len(failed)} run(s) FAILED: {[k for k, _ in failed]}. Re-run the same command to retry them.")


if __name__ == "__main__":
    main()
