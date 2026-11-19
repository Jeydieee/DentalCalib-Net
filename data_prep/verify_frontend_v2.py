"""Verify frontend/data/ against the v2 sources and the thesis tables.

Checks (prints PASS/FAIL per line, exits 1 on any failure):
  - row counts (clean + 20 corrupted conditions x 2 models x 3 confidence types)
  - frontend calibration_results.json == stage5 v2 CSV (every metric)
  - per_image DCN/raw/TS confidences, labels and quadrants == v2 predictions
  - reliability bins reproduce every ECE in the v2 CSV
  - thesis spot-checks (clean ECE / MCE / D-ECE / mAP@0.50, per-quadrant AP@0.50)
  - all-20 averages == thesis Table 14 (YOLOv8) and Table 15 (RT-DETR) averages, and Table 16 reductions (both models)
  - no v1 reference left in frontend/{index.html,script.js,style.css}

Run from the repo root:  python data_prep/verify_frontend_v2.py
"""
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import csv
import json
import re
import sys
from pathlib import Path

DATA = Path(project_path("frontend", "data"))
CSV_PATH = project_path("stage5_outputs", "calibration_results_v2.csv")
QUADRANT_DIR = Path(project_path("stage4_outputs", "quadrant_labeled_predictions_v2"))
T10_PATH = project_path("stage5_outputs", "table_10_per_quadrant_v2_ap.csv")
T14_PATH = project_path("stage5_outputs", "out_table14_v2.txt")
T15_PATH = project_path("stage5_outputs", "out_table15_v2.txt")
T16_PATH = project_path("stage5_outputs", "out_table16_v2.txt")

failures = []


def check(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text)
    if not ok:
        failures.append(text)


def close(a, b, tol):
    return abs(a - b) <= tol


with open(CSV_PATH, newline="") as f:
    csv_rows = list(csv.DictReader(f))
with open(DATA / "calibration_results.json") as f:
    cal = json.load(f)

# ---- counts
conditions = {r["condition"] for r in cal}
check(len(cal) == 126, f"calibration_results.json rows = {len(cal)} (expect 126)")
check(len(conditions) == 21, f"conditions = {len(conditions)} (clean + 20 corrupted)")
check(len(csv_rows) == len(cal), "row count equals calibration_results_v2.csv")
per_image_files = sorted((DATA / "per_image").glob("*.json"))
check(len(per_image_files) == 42, f"per_image files = {len(per_image_files)} (expect 42)")

# ---- frontend == CSV, metric by metric
key = lambda r: (r["model"], r["condition"], r["confidence_type"])
by_key = {key(r): r for r in cal}
worst = 0.0
for r in csv_rows:
    o = by_key[key(r)]
    for col in ("ece", "mce", "dece", "rmsd", "map50"):
        worst = max(worst, abs(o[col] - float(r[col])))
    assert o["n_predictions"] == int(r["n_predictions"])
check(worst == 0.0, f"frontend metrics identical to v2 CSV (max abs diff {worst})")

deg = [r for r in cal if r["degenerate"]]
check(
    len(deg) == 24 and all(r["corruption_type"] == "gaussian_noise" and r["severity"] >= 2 for r in deg),
    f"degenerate flag = Gaussian noise S2-S5 only ({len(deg)} rows = 4 conditions x 2 models x 3 types)",
)
check(all(r["map50"] == 0.0 for r in cal if r["degenerate"] and r["confidence_type"] == "raw"),
      "all flagged rows have raw mAP@0.50 = 0")

# ---- per-image data == v2 predictions
bad = 0
n_preds = 0
for path in per_image_files:
    model, condition = path.stem.split("__")
    with open(path) as f:
        fe = json.load(f)
    with open(QUADRANT_DIR / f"{model}_{condition}_quadrant.json") as f:
        src = json.load(f)
    src_by_name = {Path(e["image_path"]).name: e["predictions"] for e in src}
    if set(fe) != set(src_by_name) or len(fe) != 201:
        bad += 1
        continue
    for name, preds in fe.items():
        sp = src_by_name[name]
        if len(preds) != len(sp):
            bad += 1
            break
        for a, b in zip(preds, sp):
            n_preds += 1
            if (a["confidence_raw"], a["confidence_ts"], a["confidence_dcn"], a["label"],
                    a["quadrant"], a["iou"], a["bbox"]) != (
                    b["confidence_raw"], b["confidence_ts"], b["confidence_dcn"], b["label"],
                    b["quadrant"], b["best_iou"], b["bbox_xyxy"]):
                bad += 1
                break
check(bad == 0, f"per_image == quadrant_labeled_predictions_v2 ({len(per_image_files)} files, {n_preds} predictions, 201 images each)")

# ---- reliability bins reproduce the ECE of every row
with open(DATA / "reliability_bins.json") as f:
    bins = json.load(f)
check(len(bins) == 126, f"reliability_bins.json keys = {len(bins)} (expect 126)")
worst = 0.0
for r in csv_rows:
    e = bins[f"{r['model']}__{r['condition']}__{r['confidence_type']}"]
    total = sum(e["count"])
    ece = sum(c / total * abs(a - cf) for c, a, cf in zip(e["count"], e["accuracy"], e["confidence"]))
    worst = max(worst, abs(ece - float(r["ece"])))
check(worst < 1e-9, f"ECE recomputed from exported bins matches the CSV for all 126 rows (max abs diff {worst:.2e})")

# ---- thesis spot-checks (clean test set)
spot = {
    ("yolov8", "raw"): (.0605, .3215, .1087, .9099), ("yolov8", "ts"): (.0578, .2878, .1379, .9099),
    ("yolov8", "dcn"): (.0369, .3107, .1179, .9121), ("rtdetr", "raw"): (.0120, .3298, .0421, .8871),
    ("rtdetr", "ts"): (.0065, .3202, .0369, .8871), ("rtdetr", "dcn"): (.0063, .1916, .0245, .9049),
}
for (m, t), want in spot.items():
    r = by_key[(m, "clean", t)]
    got = tuple(round(r[c], 4) for c in ("ece", "mce", "dece", "map50"))
    check(got == want, f"clean {m} {t}: ECE/MCE/D-ECE/mAP = {got} (thesis {want})")

with open(T10_PATH, newline="") as f:
    t10 = list(csv.DictReader(f))
ap = {
    "yolov8": [.8942, .9469, .9208, .9338],
    "rtdetr": [.9136, .9618, .8610, .9367],
}
for m, want in ap.items():
    for t in ("raw", "ts"):
        got = [round(float(r["ap50"]), 4) for r in t10
               if r["model"] == m and r["confidence_type"] == t]
        check(got == want, f"per-quadrant AP@0.50 {m} {t} Q1-Q4 = {got} (thesis {want})")

# ---- all-20 averages vs thesis Table 14 (YOLOv8) and Table 15 (RT-DETR)
mean = lambda rows, c: sum(r[c] for r in rows) / len(rows)
for model, path in (("yolov8", T14_PATH), ("rtdetr", T15_PATH)):
    text = Path(path).read_text(encoding="utf-8-sig")
    avg_line = next(l for l in text.splitlines() if l.startswith("Average"))
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", avg_line)]
    assert len(nums) == 12, f"{path}: expected 12 numbers on the Average line"
    i = 0
    for t in ("raw", "ts", "dcn"):
        rows = [r for r in cal if r["model"] == model and r["confidence_type"] == t and r["corruption_type"] != "none"]
        assert len(rows) == 20
        for c in ("ece", "mce", "dece", "map50"):
            exact = mean(rows, c)
            got, want = round(exact, 4), nums[i]
            check(got == want,
                  f"{model} {t} average over all 20 corrupted, {c}: {got:.4f} "
                  f"(thesis {Path(path).name} {want:.4f}, difference {got - want:+.4f}, unrounded {exact:.6f})")
            i += 1

# ---- RT-DETR (and YOLOv8 again) via thesis Table 16 reductions: raw average - method average
t16 = Path(T16_PATH).read_text(encoding="utf-8-sig")
model_now = None
for line in t16.splitlines():
    m = re.match(r"\[(yolov8|rtdetr)\]", line.strip())
    if m:
        model_now = m.group(1)
        continue
    m = re.match(r"\s*(ECE|MCE|D-ECE) Reduction\s+-- TS: ([+-]\d+\.\d+)\s+DCN: ([+-]\d+\.\d+)", line)
    if m and model_now:
        col = {"ECE": "ece", "MCE": "mce", "D-ECE": "dece"}[m.group(1)]
        rows = lambda t: [r for r in cal if r["model"] == model_now and r["confidence_type"] == t
                          and r["corruption_type"] != "none"]
        for t, want in (("ts", float(m.group(2))), ("dcn", float(m.group(3)))):
            got = round(mean(rows("raw"), col) - mean(rows(t), col), 4)
            check(got == want, f"{model_now} {m.group(1)} reduction over all 20, {t}: {got:+.4f} (Table 16 {want:+.4f})")

# ---- no v1 left in the UI code
for name in ("index.html", "script.js", "style.css"):
    s = (Path(project_path("frontend", name))).read_text(encoding="utf-8")
    hits = [p for p in (r"\bv1\b", r"labeled_predictions\b", r"recalibrated_predictions\b",
                        r"calibration_results\.csv", r"DentCalib\b") if re.search(p, s)]
    check(not hits, f"{name}: no v1 reference {hits if hits else ''}")

print()
if failures:
    print(f"{len(failures)} check(s) FAILED")
    sys.exit(1)
print("all checks passed")
