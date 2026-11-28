# One reliability diagram per model and condition with raw, TS and DentalCalib-Net together (TS and DCN highlighted).
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, project_path("data_prep"))
from calibration_metrics import bin_statistics, compute_ece

# prediction folder and results table of each version; the ECE in every legend is checked against the table
VERSIONS = {
    "v1": (project_path("stage4_outputs", "quadrant_labeled_predictions"),
           project_path("stage5_outputs", "calibration_results.csv")),
    "v2": (project_path("stage4_outputs", "quadrant_labeled_predictions_v2"),
           project_path("stage5_outputs", "calibration_results_v2.csv")),
}
DEFAULT_OUT_DIR = project_path("stage5_outputs", "reliability_diagrams_combined")

MODEL_NAMES = {"yolov8": "YOLOv8", "rtdetr": "RT-DETR"}
CORRUPTIONS = {"gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur",
               "brightness_variation": "Brightness variation", "jpeg_compression": "JPEG compression"}
N_BINS = 15
TOLERANCE = 1e-9

# TS and DCN carry the figure; raw is drawn thin and grey behind them. Marker shapes differ so it survives grayscale print.
STYLE = {
    "raw": dict(label="Raw", color="#9A9A9A", lw=1.3, marker="o", ms=3.5, alpha=0.8, zorder=2),
    "ts": dict(label="Temperature scaling", color="#3F5F8F", lw=2.6, marker="o", ms=6.5, alpha=1.0, zorder=4),
    "dcn": dict(label="DentalCalib-Net", color="#1E6E63", lw=2.6, marker="s", ms=6.5, alpha=1.0, zorder=5),
}
FIELDS = {"raw": "confidence_raw", "ts": "confidence_ts", "dcn": "confidence_dcn"}

# mAP@0.50 is 0 here and YOLOv8 returns almost no boxes, so the bins mean little
DEGENERATE = {f"gaussian_noise_S{s}" for s in (2, 3, 4, 5)}


def condition_label(condition):
    if condition == "clean":
        return "clean test set"
    corruption, severity = condition.rsplit("_S", 1)
    return f"{CORRUPTIONS[corruption].lower()}, severity {severity}"


def load_predictions(pred_dir, model, condition):
    with open(f"{pred_dir}/{model}_{condition}_quadrant.json") as f:
        entries = json.load(f)
    return [p for e in entries for p in e["predictions"] if p.get("label") is not None]


def load_table_ece(results_csv):
    with open(results_csv, newline="") as f:
        return {(r["model"], r["condition"], r["confidence_type"]): float(r["ece"]) for r in csv.DictReader(f)}


def plot_combined(preds, model, condition, table_ece, out_path):
    labels = [int(p["label"]) for p in preds]
    fig, ax = plt.subplots(figsize=(6.5, 7.3))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=1, alpha=0.6, label="Perfect calibration", zorder=1)

    for method in ("raw", "ts", "dcn"):
        conf = [p[FIELDS[method]] for p in preds]
        stats = bin_statistics(conf, labels, N_BINS, min_bin_count=1)
        ece = compute_ece(conf, labels, N_BINS, min_bin_count=1)
        if abs(ece - table_ece[(model, condition, method)]) > TOLERANCE:
            sys.exit(f"ECE mismatch for {model} {condition} {method}: figure {ece}, table {table_ece[(model, condition, method)]}")
        st = STYLE[method]
        ax.plot(stats["confidence"], stats["accuracy"], color=st["color"], lw=st["lw"], marker=st["marker"],
                ms=st["ms"], alpha=st["alpha"], zorder=st["zorder"], label=f"{st['label']} (ECE {ece:.4f})")

    title = f"{MODEL_NAMES[model]}: {condition_label(condition)}"
    if condition in DEGENERATE:
        title += "\n(degenerate: mAP = 0)"
    ax.set_title(title, fontsize=12, pad=20)
    ax.text(0.5, 1.012, f"n = {len(preds)} predictions", transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence", fontsize=11)
    ax.set_ylabel("Observed accuracy", fontsize=11)
    ax.grid(alpha=0.25)
    # legend sits under the plot so it never covers a curve
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9.5, frameon=False)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_version(version, out_root):
    pred_dir, results_csv = VERSIONS[version]
    out_dir = Path(out_root) / version
    out_dir.mkdir(parents=True, exist_ok=True)
    table_ece = load_table_ece(results_csv)
    conditions = ["clean"] + [f"{c}_S{s}" for c in CORRUPTIONS for s in range(1, 6)]
    count = 0
    for model in MODEL_NAMES:
        for condition in conditions:
            plot_combined(load_predictions(pred_dir, model, condition), model, condition, table_ece,
                          out_dir / f"{model}_{condition}_combined.png")
            count += 1
    print(f"{version}: wrote {count} figures -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="combined raw / TS / DentalCalib-Net reliability diagrams")
    parser.add_argument("--version", choices=["v1", "v2", "both"], default="both")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    for v in (["v1", "v2"] if args.version == "both" else [args.version]):
        run_version(v, args.out_dir)
