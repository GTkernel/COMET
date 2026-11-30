import glob, json, re, subprocess, sys, time
from pathlib import Path

DATASET_ID = 4
METADATA = "cats_data/metadata.csv"
W, S = 120, 10
SPLITS = ["0.1", "0.4"]
PCT = "99.9"
BASE = dict(hidden_size=32, num_layers=1, epochs=3, batch_size=128, learning_rate=0.005)

ROOT = Path("experiments/split_sweep")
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
for sp in SPLITS:
    key = f"w{W}_s{S}_split{sp}"
    print(f"== {key}", flush=True)
    if key not in state:
        cfg = dict(window_size=W, stride=S, train_test_split=sp, threshold_percentile=PCT, **BASE)
        path = ROOT / "configs" / f"{key}.yaml"
        path.write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
        out = run([py, "-m", "src.cli", "train", "--dataset-id", str(DATASET_ID), "--config", str(path)])
        state[key] = re.search(r"model_id=(\d+)", out).group(1)
        STATE.write_text(json.dumps(state, indent=2))
    out_dir = ROOT / "eval" / key
    if not glob.glob(str(out_dir / "*_evaluation_summary.json")):
        mid = state[key]
        run([py, "-m", "src.cli", "detect", "--dataset-id", str(DATASET_ID), "--model-id", mid])
        run([py, "-m", "src.cli", "evaluate", "--dataset-id", str(DATASET_ID), "--model-id", mid,
             "--metadata", METADATA, "--output-dir", str(out_dir)])

print("\nsplit  model  precision recall  f1")
ref = glob.glob(f"experiments/window_search/eval/w{W}_s{S}_p{PCT}/*_evaluation_summary.json")
if ref:
    d = json.load(open(ref[0]))
    print(f"0.2    {d['model_id']:<6} {d['precision']:<9.3f} {d['recall']:<7.3f} {d['f1']:.3f}  (earlier run)")
for sp in SPLITS:
    g = glob.glob(str(ROOT / "eval" / f"w{W}_s{S}_split{sp}" / "*_evaluation_summary.json"))
    if g:
        d = json.load(open(g[0]))
        print(f"{sp:<6} {d['model_id']:<6} {d['precision']:<9.3f} {d['recall']:<7.3f} {d['f1']:.3f}")
