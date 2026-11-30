import argparse, json
from src.db import get_model, insert_model_metadata
from src.modeling import train_model as tm
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--dataset-id", type=int, required=True)
ap.add_argument("--model-id", type=int, required=True)
ap.add_argument("--percentiles", type=float, nargs="+", required=True)
a = ap.parse_args()

row = get_model(a.model_id)
assert row and int(row["dataset_id"]) == a.dataset_id, "model/dataset mismatch"
ckpt = torch.load(row["model_path"], weights_only=False, map_location="cpu")
cfg = ckpt["config"]
data = tm._load_training_data(
    a.dataset_id, ckpt.get("model_ready_table") or f"model_ready_dataset_{a.dataset_id}", db_path=None
)
windows = tm.create_sliding_windows(
    data.values, window_size=int(cfg["window_size"]), stride=int(cfg["stride"])
)
split = min(max(1, int(windows.size(0) * float(cfg["train_test_split"]))), windows.size(0))
model = tm.LSTMAutoencoder(
    num_features=len(data.feature_columns),
    hidden_size=int(cfg["hidden_size"]),
    num_layers=int(cfg["num_layers"]),
)
model.load_state_dict(ckpt["model_state_dict"])
errors = tm._reconstruction_errors(model, windows[:split])

print("stored threshold    :", row["threshold"])
print("recomputed threshold:", tm._percentile(errors, float(row["threshold_percentile"])))

summary = json.loads(row["training_summary_json"] or "{}")
meta = json.loads(row["metadata_json"] or "{}")
for pct in a.percentiles:
    thr = tm._percentile(errors, pct)
    new_id = insert_model_metadata(
        a.dataset_id, row["model_path"],
        config_path=row.get("config_path"),
        threshold=thr,
        threshold_method="training_reconstruction_error_percentile",
        threshold_percentile=pct,
        training_summary=summary, metadata=meta, db_path=None,
    )
    print(f"percentile={pct}  threshold={thr:.6f}  new_model_id={new_id}")
