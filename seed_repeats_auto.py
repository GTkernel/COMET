import glob, json, os, re, statistics as st, subprocess, sys, time
from pathlib import Path

DATASET_ID = 4
METADATA = "cats_data/metadata.csv"
CONFIGS = [tuple(c) for c in json.loads(os.environ.get("TUNE_CONFIGS", "[[120, 10], [90, 10]]"))]
NEW_RUNS = int(os.environ.get("TUNE_NEW_RUNS", "2"))
PCT = os.environ.get("TUNE_PCT", "99.9")
ORIG_ROOT = os.environ.get("TUNE_ORIG_ROOT", "experiments/window_search")
BASE = dict(train_test_split=float(os.environ.get("TUNE_TRAIN_FRAC", "0.2")), hidden_size=32, num_layers=1,
            epochs=3, batch_size=128, learning_rate=0.005)

ROOT = Path(os.environ.get("TUNE_CONFIRM_ROOT", "experiments/seed_repeats"))
(ROOT / "configs").mkdir(parents=True, exist_ok=True)
STATE = ROOT / "state.json"
state = json.loads(STATE.read_text()) if STATE.exists() else {}

def run(cmd):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:]); print(p.stderr[-2000:])
        sys.exit("FAILED: " + " ".join(cmd))
    print(f"  ok {time.time()-t:.0f}s: {' '.join(cmd[2:6])}", flush=True)
    return p.stdout

py = sys.executable
for w, s in CONFIGS:
    for r in range(1, NEW_RUNS + 1):
        key = f"w{w}_s{s}_r{r}"
        print(f"== {key}", flush=True)
        if key not in state:
            cfg = dict(window_size=w, stride=s, threshold_percentile=PCT, **BASE)
            path = ROOT / "configs" / f"{key}.yaml"
            path.write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
            out = run([py, "-m", "src.cli", "train", "--dataset-id", str(DATASET_ID),
                       "--config", str(path)])
            state[key] = re.search(r"model_id=(\d+)", out).group(1)
            STATE.write_text(json.dumps(state, indent=2))
        out_dir = ROOT / "eval" / key
        if not glob.glob(str(out_dir / "*_evaluation_summary.json")):
            mid = state[key]
            run([py, "-m", "src.cli", "detect", "--dataset-id", str(DATASET_ID), "--model-id", mid])
            run([py, "-m", "src.cli", "evaluate", "--dataset-id", str(DATASET_ID), "--model-id", mid,
                 "--metadata", METADATA, "--output-dir", str(out_dir)])

print("\nconfig    run    precision recall  f1")
for w, s in CONFIGS:
    files = []
    orig = glob.glob(f"{ORIG_ROOT}/eval/w{w}_s{s}_p{PCT}/*_evaluation_summary.json")
    if orig: files.append(("orig", orig[0]))
    for r in range(1, NEW_RUNS + 1):
        g = glob.glob(str(ROOT / "eval" / f"w{w}_s{s}_r{r}" / "*_evaluation_summary.json"))
        if g: files.append((f"r{r}", g[0]))
    f1s = []
    for name, f in files:
        d = json.load(open(f)); f1s.append(d["f1"])
        print(f"w{w}_s{s:<4} {name:<6} {d['precision']:<9.3f} {d['recall']:<7.3f} {d['f1']:.3f}")
    if len(f1s) > 1:
        print(f"  -> w{w}_s{s} F1 mean {st.mean(f1s):.3f} +/- {st.stdev(f1s):.3f} (n={len(f1s)})")
