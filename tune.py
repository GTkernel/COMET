#!/usr/bin/env python
"""tune.py - budgeted, noise-aware search for COMET's LSTM detector (window, stride, threshold).

Recipe (ideas: NAS survey - hill climbing as a simple search; HyperSched - explore under a time budget):
  0. training fraction: --train-frac auto = train on everything before the first known incident
  1. keep the model small and cheap (fixed in window_search.py BASE)
  2. step the WINDOW up/down at a fixed stride until F1 stops improving
  3. step the STRIDE up/down at the best window
  4. the threshold percentile is swept for free (window_search.py trains once, scores 3 percentiles)
  5. stop when the time budget would be exceeded
  6. recommend the cheapest config whose F1 is within run-to-run noise of the best
  7. --confirm N: repeat the finalists N more times and decide on averages, not single runs

Run from ~/COMET with the venv active.   Free replay of finished results:  python tune.py --dry
"""
import argparse, csv, datetime as dt, json, math, os, re, sqlite3, statistics as st, subprocess, sys, time

WINDOWS = [30, 60, 90, 120, 150, 180]   # keep in sync with window_search.py
STRIDES = [5, 10, 20]                   # keep in sync with window_search.py
DEFAULT_STATE = "experiments/window_search/state.json"
STATE = os.environ.get("TUNE_STATE", DEFAULT_STATE)
SCRIPT = os.environ.get("TUNE_SCRIPT", "window_search.py")
CONFIRM_SCRIPT = os.environ.get("TUNE_CONFIRM_SCRIPT", "seed_repeats_auto.py")
OUTDIR = os.environ.get("TUNE_OUT", "experiments/tune")
ORIG_ROOT = os.path.dirname(STATE)      # folder holding window_search's state.json and eval/
BASE_FRAC = 0.2                         # training fraction the existing results and the cost rule come from
ROW = re.compile(r"^(w\d+_s\d+)\s+(\d+(?:\.\d+)?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$")
RUNROW = re.compile(r"^w(\d+)_s(\d+)\s+(orig|r\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")


class Stop(Exception):
    pass


def done_keys():
    try:
        return set(json.load(open(STATE)))
    except Exception:
        return set()


def parse(out):
    res = {}
    for line in out.splitlines():
        m = ROW.match(line.strip())
        if m:
            key, pct, model, p, r, f1, _det = m.groups()
            res.setdefault(key, []).append((float(f1), pct, int(model), float(p), float(r)))
    return res


def choose_frac(first_row, n, max_window):
    """Largest training fraction (a multiple of 0.01) whose training windows all end before the first incident."""
    frac = math.floor(100 * first_row / n) / 100
    while frac > 0 and frac * n + max_window > first_row:
        frac = round(frac - 0.01, 2)
    return max(frac, 0.0)


def auto_train_frac(a):
    with open(a.metadata, encoding="utf-8-sig") as f:
        first = min(dt.datetime.fromisoformat(r["start_time"]) for r in csv.DictReader(f))
    con = sqlite3.connect(a.db)
    table = f"model_ready_dataset_{a.dataset_id}"
    n = con.execute(f"select count(*) from {table}").fetchone()[0]
    first_row = con.execute(f"select count(*) from {table} where timestamp < ?", (first.isoformat(),)).fetchone()[0]
    return choose_frac(first_row, n, max(WINDOWS)), first_row, n, first


class Search:
    def __init__(self, a, frac, env):
        self.a, self.frac, self.env = a, frac, env
        self.k = a.min_per_unit      # minutes per unit of (window * 10 / stride), at BASE_FRAC
        self.cache = {}              # (w, s) -> (f1, pct, model, precision, recall)
        self.how = {}                # (w, s) -> reused / trained / simulated
        self.spent = 0.0             # minutes (measured live, estimated in --dry)
        self.scratch = 0.0           # estimated minutes if every combo were trained from scratch

    def est(self, w, s):
        return self.k * w * 10.0 / s * (self.frac / BASE_FRAC)

    def left(self):
        return self.a.budget_hours * 60 - self.spent

    def evaluate(self, w, s):
        if (w, s) in self.cache:
            return self.cache[(w, s)][0]
        key = f"w{w}_s{s}"
        already = key in done_keys()
        simulated = already and self.a.dry
        cost = self.est(w, s) if (simulated or not already) else 0.0
        if cost > self.left():
            raise Stop(f"budget: {key} needs ~{cost:.0f} min, only {max(self.left(), 0):.0f} min left")
        if self.a.dry and not already:
            raise Stop(f"--dry: {key} is not trained yet (~{cost:.0f} min)")
        t0 = time.time()
        r = subprocess.run([sys.executable, SCRIPT, f"{w},{s}"], capture_output=True, text=True, env=self.env)
        mins = (time.time() - t0) / 60
        if r.returncode != 0:
            sys.exit(f"{SCRIPT} {w},{s} failed:\n{r.stderr[-1500:]}")
        rows = parse(r.stdout).get(key)
        if not rows:
            sys.exit(f"could not find {key} in {SCRIPT} output")
        self.cache[(w, s)] = max(rows)
        self.scratch += self.est(w, s)
        if simulated:
            self.spent += cost
            self.how[(w, s)] = "simulated"
        elif already:
            self.how[(w, s)] = "reused"
        else:
            self.spent += mins
            self.how[(w, s)] = "trained"
            if mins > 1:
                self.k = mins / (w * 10.0 / s) / (self.frac / BASE_FRAC)   # re-calibrate the cost rule from a real run
        print(f"  {key}: F1 {self.cache[(w, s)][0]:.3f} @p{self.cache[(w, s)][1]}  [{self.how[(w, s)]}]", flush=True)
        return self.cache[(w, s)][0]

    def line(self, axis, fixed, start):
        """Walk along the window list (axis 'w') or stride list (axis 's') while F1 keeps improving."""
        grid = WINDOWS if axis == "w" else STRIDES
        f = (lambda v: self.evaluate(v, fixed)) if axis == "w" else (lambda v: self.evaluate(fixed, v))
        best_i = grid.index(start)
        best = f(grid[best_i])

        def walk(step):
            nonlocal best_i, best
            moved = False
            j = best_i + step
            while 0 <= j < len(grid):
                v = f(grid[j])
                if v > best + self.a.min_gain:
                    best_i, best, moved = j, v, True
                    j += step
                else:
                    break
            return moved

        if not walk(+1):
            walk(-1)
        return grid[best_i], best

    def confirm(self, finalists, pct, root):
        """Repeat each finalist (--confirm extra runs). Returns {(w, s): [F1 of original run, F1 of each repeat]}."""
        cstate = os.path.join(root, "state.json")
        have = set(json.load(open(cstate))) if os.path.exists(cstate) else set()
        out = {}
        for (w, s) in finalists:
            need = [r for r in range(1, self.a.confirm + 1) if f"w{w}_s{s}_r{r}" not in have]
            cost = len(need) * self.est(w, s)
            if need and self.a.dry:
                print(f"  confirm w{w}_s{s}: --dry, would train {len(need)} more run(s) (~{cost:.0f} min)")
                continue
            if cost > self.left():
                print(f"  confirm w{w}_s{s}: skipped, needs ~{cost:.0f} min, only {max(self.left(), 0):.0f} min left")
                continue
            env = dict(self.env, TUNE_CONFIGS=json.dumps([[w, s]]), TUNE_NEW_RUNS=str(self.a.confirm),
                       TUNE_PCT=str(pct), TUNE_CONFIRM_ROOT=root, TUNE_ORIG_ROOT=ORIG_ROOT)
            t0 = time.time()
            r = subprocess.run([sys.executable, CONFIRM_SCRIPT], capture_output=True, text=True, env=env)
            if r.returncode != 0:
                sys.exit(f"{CONFIRM_SCRIPT} failed for w{w}_s{s}:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
            if need:
                self.spent += (time.time() - t0) / 60
            f1s = []
            for line in r.stdout.splitlines():
                m = RUNROW.match(line.strip())
                if m and (int(m.group(1)), int(m.group(2))) == (w, s):
                    f1s.append(float(m.group(6)))
            out[(w, s)] = f1s
            print(f"  confirm w{w}_s{s}: F1 runs {', '.join(f'{x:.3f}' for x in f1s)}", flush=True)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-hours", type=float, default=12.0)
    ap.add_argument("--start-window", type=int, default=60)
    ap.add_argument("--start-stride", type=int, default=10)
    ap.add_argument("--min-gain", type=float, default=0.003, help="F1 gain needed to keep walking")
    ap.add_argument("--min-per-unit", type=float, default=1.15, help="minutes per (window*10/stride); measured on ionix")
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.02, help="std-dev of F1 between repeat runs of the same config (CATS: about 0.02)")
    ap.add_argument("--tie-sigmas", type=float, default=1.5, help="F1 gaps under tie-sigmas * (std-error of the gap) count as ties")
    ap.add_argument("--train-frac", default="0.2", help='training fraction, or "auto" = everything before the first known incident')
    ap.add_argument("--metadata", default="cats_data/metadata.csv")
    ap.add_argument("--db", default="db/satellite_operator.db")
    ap.add_argument("--dataset-id", type=int, default=4)
    ap.add_argument("--min-frac", type=float, default=0.05, help="refuse auto mode if less of the data than this is clean")
    ap.add_argument("--confirm", type=int, default=0, help="extra repeat runs per finalist (0 = skip the confirm step)")
    ap.add_argument("--finalists", type=int, default=2)
    ap.add_argument("--confirm-root", default=None, help="folder for the repeat runs (default: <out>/confirm)")
    ap.add_argument("--from-screen", nargs="?", const="experiments/screen/verdicts.json", default=None,
                    help="read screen.py's verdicts: climb only the dials it flagged, start at its best levels")
    ap.add_argument("--dry", action="store_true", help="never train; only use runs that already exist")
    a = ap.parse_args()
    assert a.start_window in WINDOWS and a.start_stride in STRIDES

    climb_w = climb_s = True
    screen_info = None
    if a.from_screen:
        try:
            D = json.load(open(a.from_screen))["dials"]
        except FileNotFoundError:
            sys.exit(f"{a.from_screen} not found: run `python screen.py --report` first (it writes this file).")
        ws, ss = D.get("window_size"), D.get("stride")
        on = lambda info: info is None or info["verdict"] in ("matters", "maybe")   # not screened -> climb as usual
        climb_w, climb_s = on(ws), on(ss)

        def pick(info, grid, current):
            if info is None:
                return current
            v = info["best_value"] if info["verdict"] != "none" else info["baseline_value"]
            return v if v in grid else current

        a.start_window, a.start_stride = pick(ws, WINDOWS, a.start_window), pick(ss, STRIDES, a.start_stride)
        print("screen: " + "; ".join(
            f"{n} {i['verdict'] if i else 'not screened'} -> {'climb from' if c else 'hold at'} {v}"
            for n, i, c, v in (("window", ws, climb_w, a.start_window), ("stride", ss, climb_s, a.start_stride))))
        other = [(d, i["verdict"]) for d, i in D.items() if d not in ("window_size", "stride") and i["verdict"] in ("matters", "maybe")]
        if other:
            print("screen flagged " + ", ".join(f"{d} ({v})" for d, v in other) +
                  ": tune.py cannot search these yet, so they stay at the baseline values.")
        incomplete = [d for d, i in D.items() if i.get("incomplete")]
        if incomplete:
            print("warning: screen results are incomplete for " + ", ".join(incomplete))
        screen_info = {"file": a.from_screen, "climb_window": climb_w, "climb_stride": climb_s,
                       "start_window": a.start_window, "start_stride": a.start_stride, "flagged_but_not_searched": other}

    if a.train_frac == "auto":
        frac, first_row, n, first_ts = auto_train_frac(a)
        print(f"train fraction: auto -> {frac:.2f}   (first incident {first_ts} = row {first_row:,} "
              f"= {100 * first_row / n:.2f}% of {n:,} rows)")
        if frac < a.min_frac:
            sys.exit(f"Only {frac:.2f} of the data comes before the first incident: too little clean data. "
                     f"Pass --train-frac explicitly.")
    else:
        frac = float(a.train_frac)
    if abs(frac - BASE_FRAC) > 1e-9:
        if STATE == DEFAULT_STATE:
            sys.exit(f"Train fraction {frac} differs from {BASE_FRAC}: use a separate folder so old results are not reused. "
                     f"Set TUNE_STATE=<folder>/state.json and TUNE_SCRIPT=window_search_auto.py (and TUNE_OUT=<folder>).")
        if "TUNE_TRAIN_FRAC" not in open(SCRIPT).read():
            sys.exit(f"{SCRIPT} can't take a training fraction. Use TUNE_SCRIPT=window_search_auto.py (see make_auto_scripts.py).")
    env = dict(os.environ, TUNE_TRAIN_FRAC=str(frac), TUNE_WS_ROOT=ORIG_ROOT)

    S = Search(a, frac, env)
    w, s = a.start_window, a.start_stride
    reason = "converged (no neighbour improved F1)"
    print(f"tune.py: start window {w}, stride {s}, budget {a.budget_hours} h, train fraction {frac}"
          + ("  [dry run]" if a.dry else ""))
    try:
        for _ in range(a.max_rounds):
            if climb_w:
                w2, _ = S.line("w", s, w)
            else:
                S.evaluate(w, s)
                w2 = w
            if climb_s:
                s2, _ = S.line("s", w2, s)
            else:
                S.evaluate(w2, s)
                s2 = s
            changed = (w2, s2) != (w, s)
            w, s = w2, s2
            if not changed:
                break
    except Stop as e:
        reason = str(e)

    # ---- single-run result: highest F1, then the cheapest config that is tied with it ----
    ranked = sorted(S.cache.items(), key=lambda kv: -kv[1][0])
    (bw, bs), (bf1, bpct, bmodel, bp, br) = ranked[0]
    band = a.tie_sigmas * a.noise * 2 ** 0.5
    tied = [kv for kv in ranked if kv[1][0] >= bf1 - band]
    cost_key = lambda c: (c[0] * 10.0 / c[1], 0)
    (rw, rs), (rf1, rpct, rmodel, rp, rr) = min(tied, key=lambda kv: (cost_key(kv[0]), -kv[1][0]))

    print("\n== tune.py result (single runs) ==")
    print("combo      pct    model  precision recall  f1     est_min  note")
    tied_set = {c for c, _ in tied}
    for (cw, cs), (f1, pct, model, p, r) in ranked:
        note = ("tied " if (cw, cs) in tied_set else "") + ("<- recommended" if (cw, cs) == (rw, rs) else "")
        print(f"w{cw}_s{cs:<4} {pct:<6} {model:<6} {p:<9.3f} {r:<7.3f} {f1:<6.3f} {S.est(cw, cs):<8.0f} {note}  [{S.how[(cw, cs)]}]")
    print(f"\nHighest F1 : window {bw}, stride {bs}, percentile {bpct}, F1 {bf1:.3f} (model {bmodel}, ~{S.est(bw, bs):.0f} min)")
    print(f"Noise band : single runs vary by about +/-{a.noise}, so F1 gaps under {band:.3f} are not a real difference")
    cheaper = 100 * (1 - S.est(rw, rs) / S.est(bw, bs))
    print(f"RECOMMENDED (single runs): window {rw}, stride {rs}, percentile {rpct}, F1 {rf1:.3f} "
          f"(model {rmodel}, ~{S.est(rw, rs):.0f} min, {cheaper:.0f}% cheaper than the highest-F1 config)")
    print(f"stopped: {reason}")

    # ---- optional confirm step: repeat the finalists, decide on averages ----
    final = {"window": rw, "stride": rs, "percentile": rpct, "how": "single runs"}
    confirmed_stats = {}
    if a.confirm > 0:
        order, seen = [], set()
        for c in [(bw, bs), (rw, rs)] + [c for c, _ in ranked]:
            if c not in seen:
                seen.add(c)
                order.append(c)
        finalists = order[:a.finalists]
        root = a.confirm_root or os.path.join(OUTDIR, "confirm")
        print(f"\n== confirm step: {a.confirm} extra run(s) for {', '.join(f'w{c[0]}_s{c[1]}' for c in finalists)} ==")
        runs = S.confirm(finalists, bpct, root)
        stats = {}
        for c, f1s in runs.items():
            n_ = len(f1s)
            if n_ == 0:
                continue
            var = st.variance(f1s) if n_ > 1 else 0.0
            sd = math.sqrt((var * (n_ - 1) + a.noise ** 2 * 2) / (n_ + 1))   # sample sd, shrunk toward the prior noise
            stats[c] = (st.mean(f1s), sd / math.sqrt(n_), sd, n_)
        if len(stats) >= 2:
            top = max(stats, key=lambda c: stats[c][0])
            tied_c = [c for c in stats
                      if stats[top][0] - stats[c][0] <= a.tie_sigmas * math.sqrt(stats[top][1] ** 2 + stats[c][1] ** 2)]
            pick = min(tied_c, key=lambda c: (cost_key(c), -stats[c][0]))
            print("\ncombo      runs  mean F1  sd     std-err  note")
            for c in sorted(stats, key=lambda c: -stats[c][0]):
                m_, se_, sd_, n_ = stats[c]
                note = ("tied " if c in tied_c else "") + ("<- recommended" if c == pick else "")
                print(f"w{c[0]}_s{c[1]:<4} {n_:<5} {m_:<8.3f} {sd_:<6.3f} {se_:<8.3f} {note}")
            gap = stats[top][0] - stats[pick][0]
            print(f"\nRECOMMENDED (after confirm): window {pick[0]}, stride {pick[1]}, percentile {bpct}, "
                  f"mean F1 {stats[pick][0]:.3f} over {stats[pick][3]} runs"
                  + (f"  (cheaper than w{top[0]}_s{top[1]}; gap {gap:.3f} is within noise)" if pick != top else
                     (f"  (best average; no cheaper config is tied with it)" if len(tied_c) == 1 else "")))
            final = {"window": pick[0], "stride": pick[1], "percentile": bpct, "how": f"mean of {stats[pick][3]} runs"}
            confirmed_stats = {f"w{c[0]}_s{c[1]}": {"runs": runs[c], "mean": stats[c][0], "sd": stats[c][2], "se": stats[c][1]}
                               for c in stats}
        else:
            print("\nconfirm step incomplete (budget or --dry): keeping the single-run recommendation.")

    print(f"\ncombos evaluated: {len(S.cache)}   est. cost from scratch: {S.scratch / 60:.1f} h   spent this run: {S.spent / 60:.1f} h")
    os.makedirs(OUTDIR, exist_ok=True)
    with open(OUTDIR + "/result.json", "w") as fh:
        json.dump({"train_fraction": frac, "highest_f1": {"window": bw, "stride": bs, "percentile": bpct, "f1": bf1, "model": bmodel},
                   "recommended_single_run": {"window": rw, "stride": rs, "percentile": rpct, "f1": rf1, "model": rmodel},
                   "recommended_final": final, "confirm": confirmed_stats,
                   "noise": a.noise, "band": band, "stopped": reason, "dry": a.dry, "budget_hours": a.budget_hours, "screen": screen_info,
                   "evaluated": [{"window": cw, "stride": cs, "pct": v[1], "f1": v[0], "model": v[2], "how": S.how[(cw, cs)]}
                                 for (cw, cs), v in S.cache.items()]}, fh, indent=1)


if __name__ == "__main__":
    main()
