# adds per-quadrant AP@0.50 to table_10_per_quadrant_v2 and checks the overall AP against calibration_results_v2.csv
from __future__ import annotations
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import csv
import json
from pathlib import Path

import numpy as np

from compute_map import greedy_match, compute_ap, load_gt_boxes_by_filename
from assign_quadrants_v2 import assign_quadrant

MODELS = ["yolov8", "rtdetr"]
CONF_KEYS = {"raw": "confidence_raw", "ts": "confidence_ts", "dcn": "confidence_dcn"}
QUADRANTS = [1, 2, 3, 4]
# impacted ground-truth boxes in the 201 test images
EXPECTED_GT = 175
# allowed gap between the recomputed and the stored mAP
TOL = 1e-6

QUAD_DIR = project_path("stage4_outputs", "quadrant_labeled_predictions_v2")
GT_JSON = project_path("data_prep", "repool_output", "dentex_merged_1005_resized.json")
IN_CSV = project_path("stage5_outputs", "table_10_per_quadrant_v2.csv")
CAL_CSV = project_path("stage5_outputs", "calibration_results_v2.csv")
OUT_CSV = project_path("stage5_outputs", "table_10_per_quadrant_v2_ap.csv")
OUT_JSON = project_path("stage5_outputs", "table_10_per_quadrant_v2_ap.json")


def load_preds(model):
    with open(f"{QUAD_DIR}/{model}_clean_quadrant.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    dets = []
    for e in data:
        fn = Path(e["image_path"]).name
        for p in e["predictions"]:
            dets.append({"filename": fn, "bbox": p["bbox_xyxy"],
                         "quadrant": int(p["quadrant"]),
                         "conf": {s: float(p[k]) for s, k in CONF_KEYS.items()}})
    return dets, {Path(e["image_path"]).name for e in data}


def existing_map50(model, ctype):
    try:
        with open(CAL_CSV, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r["model"], r["condition"], r["confidence_type"]) == (model, "clean", ctype):
                    return float(r["map50"])
    except Exception as exc:
        print(f"  (could not read existing mAP: {exc})")
    return None


def main():
    gt_all = load_gt_boxes_by_filename(GT_JSON)
    results = {}
    problems = []

    for model in MODELS:
        print(f"\n=== {model} (clean) ===")
        dets, test_files = load_preds(model)
        gt = {fn: boxes for fn, boxes in gt_all.items() if fn in test_files}

        # ground-truth count per quadrant, by GT box center (same assign_quadrant)
        gt_q = {q: 0 for q in QUADRANTS}
        for boxes in gt.values():
            for b in boxes:
                gt_q[assign_quadrant(b)] += 1
        n_gt = sum(gt_q.values())
        ok = (n_gt == EXPECTED_GT)
        print(f"  GT per quadrant: {gt_q}  total={n_gt}  [{'PASS' if ok else 'FAIL'} vs {EXPECTED_GT}]")
        if not ok:
            problems.append(f"{model}: GT total {n_gt} != {EXPECTED_GT}")

        for ctype in CONF_KEYS:
            # match ONCE over all predictions (one-to-one), then split by quadrant
            scored = [{"filename": d["filename"], "bbox": d["bbox"],
                       "confidence": d["conf"][ctype]} for d in dets]
            labels, order = greedy_match(scored, gt)

            overall = compute_ap(labels[order], n_gt)["ap"]
            ref = existing_map50(model, ctype)
            if ref is None:
                print(f"  [{ctype}] overall AP={overall:.6f}  (no existing mAP to compare)")
            else:
                same = abs(overall - ref) <= TOL
                print(f"  [{ctype}] overall AP={overall:.6f}  existing mAP={ref:.6f}  [{'PASS' if same else 'FAIL'}]")
                if not same:
                    problems.append(f"{model}/{ctype}: overall AP {overall:.6f} != existing {ref:.6f}")

            conf = np.array([d["conf"][ctype] for d in dets])
            quad = np.array([d["quadrant"] for d in dets])
            for q in QUADRANTS:
                idx = np.where(quad == q)[0]
                idx = idx[np.argsort(-conf[idx], kind="stable")]
                rec = {"n_ground_truth": gt_q[q], "tp": int(labels[idx].sum()), "ap50": None}
                if gt_q[q] == 0:
                    problems.append(f"{model} Q{q} {ctype}: no ground truth, AP undefined")
                else:
                    try:
                        rec["ap50"] = compute_ap(labels[idx], gt_q[q])["ap"]
                    except ValueError as exc:
                        problems.append(f"{model} Q{q} {ctype}: {exc}")
                results[(model, q, ctype)] = rec
                ap_txt = "n/a" if rec["ap50"] is None else f"{rec['ap50']:.4f}"
                print(f"    Q{q} [{ctype}] AP50={ap_txt}  tp={rec['tp']}  gt={gt_q[q]}  n_pred={len(idx)}")

    # merge into a COPY of the existing Table 10 CSV (original columns untouched)
    with open(IN_CSV, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        cols = list(rows[0].keys())
    out_cols = cols + ["ap50", "n_ground_truth", "tp"]
    for r in rows:
        rec = results.get((r["model"], int(r["quadrant"]), r["confidence_type"]), {})
        r["ap50"] = rec.get("ap50")
        r["n_ground_truth"] = rec.get("n_ground_truth")
        r["tp"] = rec.get("tp")
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        w.writerows(rows)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {OUT_CSV}\nwrote {OUT_JSON}")

    print("\nPROBLEMS:" if problems else "\nAll checks passed.")
    for p in problems:
        print("  -", p)


if __name__ == "__main__":
    main()