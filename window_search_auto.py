import csv, glob, json, os, re, subprocess, sys, time
from pathlib import Path

DATASET_ID = 4
METADATA = "cats_data/metadata.csv"
WINDOWS = [30, 60, 90, 120, 150, 180]
STRIDES = [5, 10, 20]
TRAIN_PCT = "99.5"
EXTRA_PCTS = ["99.0", "99.9"]
BASE = dict(train_test_split=float(os.environ.get("TUNE_TRAIN_FRAC", "0.2")), hidden_size=32, num_layers=1,
            epochs=3, batch_size=128, learning_rate=0.005)

ROOT = Path(os.environ.get("TUNE_WS_ROOT", "experiments/window_search"))
CFG_DIR = ROOT / "configs"
STATE = ROOT / "state.json"
CFG_DIR.mkdir(parents=True, exist_ok=True)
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
combos = [(w, s) for w in WINDOWS for s in STRIDES]
if len(sys.argv) > 1:   # optional filter, e.g.  python window_search.py 60,20
    keep = {tuple(int(x) for x in a.split(",")) for a in sys.argv[1:]}
    combos = [c for c in combos if c in keep]

for w, s in combos:
    key = f"w{w}_s{s}"
    print(f"== {key}", flush=True)
    if key not in state:
        cfg = dict(window_size=w, stride=s, threshold_percentile=TRAIN_PCT, **BASE)
        cfg_path = CFG_DIR / f"{key}.yaml"
        cfg_path.write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
        out = run([py, "-m", "src.cli", "train", "--dataset-id", str(DATASET_ID),
                   "--config", str(cfg_path)])
        base_id = re.search(r"model_id=(\d+)", out).group(1)
        out = run([py, "sweep_thresholds.py", "--dataset-id", str(DATASET_ID),
                   "--model-id", base_id, "--percentiles", *EXTRA_PCTS])
        ids = {TRAIN_PCT: base_id}
        for pct, mid in re.findall(r"percentile=([\d.]+)\s+threshold=\S+\s+new_model_id=(\d+)", out):
            ids[pct] = mid
        state[key] = ids
        STATE.write_text(json.dumps(state, indent=2))
    for pct, mid in state[key].items():
        out_dir = ROOT / "eval" / f"{key}_p{pct}"
        if glob.glob(str(out_dir / "*_evaluation_summary.json")):
            continue
        run([py, "-m", "src.cli", "detect", "--dataset-id", str(DATASET_ID), "--model-id", mid])
        run([py, "-m", "src.cli", "evaluate", "--dataset-id", str(DATASET_ID),
             "--model-id", mid, "--metadata", METADATA, "--output-dir", str(out_dir)])

rows = []
for key, ids in state.items():
    for pct, mid in ids.items():
        f = glob.glob(str(ROOT / "eval" / f"{key}_p{pct}" / "*_evaluation_summary.json"))
        if f:
            r = json.load(open(f[0]))
            rows.append((key, pct, mid, r["precision"], r["recall"], r["f1"], r["detected_anomalies"]))
rows.sort(key=lambda x: -x[5])
with open(ROOT / "results.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["config", "percentile", "model_id", "precision", "recall", "f1", "detected"])
    wr.writerows(rows)
print("config    pct    model  precision recall  f1     detected")
for r in rows:
    print(f"{r[0]:<9} {r[1]:<6} {r[2]:<6} {r[3]:<9.3f} {r[4]:<7.3f} {r[5]:<6.3f} {r[6]}")
