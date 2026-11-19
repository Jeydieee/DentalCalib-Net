# Reliability diagram per model, condition and method, from the final per-prediction files.
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, project_path("data_prep"))
from calibration_metrics import bin_statistics, compute_ece

PRED_DIR = project_path("stage4_outputs", "quadrant_labeled_predictions_v2")
DEFAULT_OUT_DIR = project_path("stage5_outputs", "reliability_diagrams_v2")

MODELS = ["yolov8", "rtdetr"]
CORRUPTIONS = ["gaussian_noise", "motion_blur", "brightness_variation", "jpeg_compression"]
METHODS = {"raw": "confidence_raw", "ts": "confidence_ts", "dcn": "confidence_dcn"}
METHOD_COLORS = {"raw": "#C4501E", "ts": "#3F5F8F", "dcn": "#1E6E63"}  # same as the website
N_BINS = 15

# mAP@0.50 is 0 here and YOLOv8 returns almost no boxes, so the bins mean little
DEGENERATE = {f"gaussian_noise_S{s}" for s in (2, 3, 4, 5)}


def load_predictions(model, condition):
    with open(f"{PRED_DIR}/{model}_{condition}_quadrant.json") as f:
        entries = json.load(f)
    return [p for e in entries for p in e["predictions"] if p.get("label") is not None]


def plot_diagram(confidences, labels, title, color, out_path):
    stats = bin_statistics(confidences, labels, N_BINS, min_bin_count=1)
    ece = compute_ece(confidences, labels, N_BINS, min_bin_count=1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(stats["confidence"], stats["accuracy"], marker="o", color=color, label="Observed")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    ax.text(0.05, 0.92,
            f"ECE = {ece:.4f}\nn = {len(confidences)} predictions\n"
            f"{stats['n_bins_populated']}/{N_BINS} bins populated",
            transform=ax.transAxes, fontsize=8, verticalalignment="top")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    conditions = ["clean"] + [f"{c}_S{s}" for c in CORRUPTIONS for s in range(1, 6)]
    count = 0
    for model in MODELS:
        for condition in conditions:
            preds = load_predictions(model, condition)
            for method, field in METHODS.items():
                title = f"{model.upper()} - {condition} - {method.upper()}"
                if condition in DEGENERATE:
                    title += "\n(degenerate: mAP = 0)"
                out_path = f"{out_dir}/{model}_{condition}_{method}_reliability.png"
                plot_diagram([p[field] for p in preds], [int(p["label"]) for p in preds],
                             title, METHOD_COLORS[method], out_path)
                count += 1
    print(f"wrote {count} diagrams -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="reliability diagrams per model, condition and method")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    main(parser.parse_args().out_dir)
