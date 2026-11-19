"""Build frontend/data/reliability_bins.json from the v2 predictions.

Same schema as the v1 export (export_reliability_bins.py), but reads
stage4_outputs/quadrant_labeled_predictions_v2/ (confidence_raw, confidence_ts,
confidence_dcn, label) and uses the same 15-bin function as calibration_metrics.py.

After writing, ECE recomputed from the exported bins is checked against
stage5_outputs/calibration_results_v2.csv for every row; any difference aborts.

Run from the repo root:  python data_prep/export_reliability_bins_v2.py
"""
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import csv
import json
import sys

sys.path.insert(0, project_path("data_prep"))
from calibration_metrics import bin_statistics

QUADRANT_DIR = project_path("stage4_outputs", "quadrant_labeled_predictions_v2")
CALIBRATION_CSV = project_path("stage5_outputs", "calibration_results_v2.csv")
OUT_PATH = project_path("frontend", "data", "reliability_bins.json")

CORRUPTIONS = ["gaussian_noise", "motion_blur", "brightness_variation", "jpeg_compression"]
SEVERITIES = [1, 2, 3, 4, 5]
MODELS = ["yolov8", "rtdetr"]
CONF_FIELDS = {"raw": "confidence_raw", "ts": "confidence_ts", "dcn": "confidence_dcn"}
N_BINS = 15
TOLERANCE = 1e-9


def collect(model, condition):
    with open(f"{QUADRANT_DIR}/{model}_{condition}_quadrant.json") as f:
        data = json.load(f)
    per_method = {m: ([], []) for m in CONF_FIELDS}
    for entry in data:
        for pred in entry["predictions"]:
            label = pred.get("label")
            if label is None:
                continue
            for method, field in CONF_FIELDS.items():
                per_method[method][0].append(pred[field])
                per_method[method][1].append(int(label))
    return per_method


def ece_from_bins(entry):
    total = sum(entry["count"])
    return sum(
        c / total * abs(a - conf)
        for c, a, conf in zip(entry["count"], entry["accuracy"], entry["confidence"])
    )


if __name__ == "__main__":
    conditions = ["clean"] + [f"{c}_S{s}" for c in CORRUPTIONS for s in SEVERITIES]
    output = {}
    for model in MODELS:
        for condition in conditions:
            for method, (conf, labels) in collect(model, condition).items():
                stats = bin_statistics(conf, labels, N_BINS, min_bin_count=1)
                output[f"{model}__{condition}__{method}"] = {
                    "confidence": stats["confidence"].tolist(),
                    "accuracy": stats["accuracy"].tolist(),
                    "count": stats["count"].tolist(),
                    "n_bins_populated": stats["n_bins_populated"],
                }

    with open(OUT_PATH, "w") as f:
        json.dump(output, f)
    print(f"wrote {len(output)} entries -> {OUT_PATH}")

    # verification against the stage 5 v2 table
    with open(CALIBRATION_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    worst = 0.0
    for r in rows:
        key = f"{r['model']}__{r['condition']}__{r['confidence_type']}"
        entry = output[key]
        diff = abs(ece_from_bins(entry) - float(r["ece"]))
        worst = max(worst, diff)
        if diff > TOLERANCE or entry["n_bins_populated"] != int(r["n_bins_populated"]):
            sys.exit(f"MISMATCH {key}: ECE from bins differs from calibration_results_v2.csv by {diff}")
    print(f"verified {len(rows)} rows: ECE from exported bins matches the v2 CSV (max abs diff {worst:.2e})")
