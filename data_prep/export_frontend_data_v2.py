"""Export the v2 results to frontend/data/ (calibration, per-image, NLL).

Nothing is recomputed: every metric is read from the existing v2 outputs and
only reformatted for the frontend.

  stage5_outputs/calibration_results_v2.csv   -> frontend/data/calibration_results.json
  stage4_outputs/temperature_scaling_params.json  (clean-fit T, added to TS rows)
  stage4_outputs/quadrant_labeled_predictions_v2/ -> frontend/data/per_image/*.json
  stage5_outputs/nll_results.csv              -> frontend/data/nll_results.json

Run from the repo root:  python data_prep/export_frontend_data_v2.py
Needs the local (git-ignored) stage4_outputs/quadrant_labeled_predictions_v2/.
The committed JSON in frontend/data/ is the artifact the website serves.
"""
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import csv
import json
from pathlib import Path

CALIBRATION_CSV = project_path("stage5_outputs", "calibration_results_v2.csv")
CALIBRATION_JSON_V2 = project_path("stage5_outputs", "calibration_results_v2.json")
NLL_CSV = project_path("stage5_outputs", "nll_results.csv")
TS_PARAMS = project_path("stage4_outputs", "temperature_scaling_params.json")
QUADRANT_DIR = project_path("stage4_outputs", "quadrant_labeled_predictions_v2")
OUT_DIR = Path(project_path("frontend", "data"))

CORRUPTIONS = ["gaussian_noise", "motion_blur", "brightness_variation", "jpeg_compression"]
SEVERITIES = [1, 2, 3, 4, 5]
MODELS = ["yolov8", "rtdetr"]

# Gaussian noise S2-S5 are degenerate (mAP@0.50 = 0, near-empty YOLOv8 output).
# The export asserts the mAP = 0 claim against the data instead of trusting it.
DEGENERATE = {("gaussian_noise", s) for s in (2, 3, 4, 5)}


def read_calibration_rows():
    with open(CALIBRATION_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append({
            "model": r["model"],
            "condition": r["condition"],
            "corruption_type": r["corruption_type"],
            "severity": int(r["severity"]),
            "confidence_type": r["confidence_type"],
            "ece": float(r["ece"]),
            "mce": float(r["mce"]),
            "dece": float(r["dece"]),
            "rmsd": float(r["rmsd"]),
            "map50": float(r["map50"]),
            "n_predictions": int(r["n_predictions"]),
            "n_bins_populated": int(r["n_bins_populated"]),
            "map_is_tied_to_raw": r["map_is_tied_to_raw"] == "True",
        })
    return out


def check_against_json(rows):
    """The CSV and the JSON that stage 5 wrote must agree exactly."""
    with open(CALIBRATION_JSON_V2) as f:
        ref = json.load(f)
    assert ref == rows, "calibration_results_v2.csv and .json disagree"


def export_calibration():
    rows = read_calibration_rows()
    check_against_json(rows)

    with open(TS_PARAMS) as f:
        temperature = {m: v["temperature"] for m, v in json.load(f).items()}

    raw_map = {(r["model"], r["condition"]): r["map50"]
               for r in rows if r["confidence_type"] == "raw"}
    for r in rows:
        if r["confidence_type"] == "ts":
            r["temperature"] = temperature[r["model"]]
        r["degenerate"] = (r["corruption_type"], r["severity"]) in DEGENERATE
        if r["degenerate"]:
            assert raw_map[(r["model"], r["condition"])] == 0.0, (
                f"{r['model']} {r['condition']} is flagged degenerate but raw mAP != 0"
            )

    with open(OUT_DIR / "calibration_results.json", "w") as f:
        json.dump(rows, f)
    n_deg = sum(1 for r in rows if r["degenerate"])
    print(f"calibration_results.json: {len(rows)} rows ({n_deg} flagged degenerate)")


def export_per_image():
    out_root = OUT_DIR / "per_image"
    out_root.mkdir(parents=True, exist_ok=True)
    conditions = ["clean"] + [f"{c}_S{s}" for c in CORRUPTIONS for s in SEVERITIES]
    total = 0
    for model in MODELS:
        for condition in conditions:
            with open(f"{QUADRANT_DIR}/{model}_{condition}_quadrant.json") as f:
                data = json.load(f)
            output = {}
            for entry in data:
                preds = []
                for pred in entry["predictions"]:
                    preds.append({
                        "bbox": pred.get("bbox_xyxy"),
                        "confidence_raw": pred.get("confidence_raw"),
                        "confidence_ts": pred.get("confidence_ts"),
                        "confidence_dcn": pred.get("confidence_dcn"),
                        "quadrant": pred.get("quadrant"),
                        "label": pred.get("label"),
                        "iou": pred.get("best_iou"),
                    })
                output[Path(entry["image_path"]).name] = preds
            path = out_root / f"{model}__{condition}.json"
            with open(path, "w") as f:
                json.dump(output, f)
            total += path.stat().st_size
    print(f"per_image/: {len(MODELS) * len(conditions)} files, {total / 1024 / 1024:.1f} MB")


def export_nll():
    with open(NLL_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    output = {
        f"{r['model']}__{r['condition']}": {
            "nll_raw": float(r["nll_raw"]),
            "nll_ts": float(r["nll_ts"]),
        }
        for r in rows
    }
    with open(OUT_DIR / "nll_results.json", "w") as f:
        json.dump(output, f)
    print(f"nll_results.json: {len(output)} entries")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_calibration()
    export_per_image()
    export_nll()
