# ECE and mAP@0.50 across the 21 conditions, one plot per model and method (final results).
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_CSV = project_path("stage5_outputs", "calibration_results_v2.csv")
STAT_TESTS_JSON = project_path("stage5_outputs", "statistical_tests_v2.json")
DEFAULT_OUT_DIR = project_path("stage5_outputs", "ood_degradation_plots_v2")

MODELS = ["yolov8", "rtdetr"]
METHODS = ["raw", "ts", "dcn"]
METHOD_COLORS = {"raw": "#C4501E", "ts": "#3F5F8F", "dcn": "#1E6E63"}  # same as the website
CORRUPTIONS = ["gaussian_noise", "motion_blur", "brightness_variation", "jpeg_compression"]
CONDITIONS = ["clean"] + [f"{c}_S{s}" for c in CORRUPTIONS for s in range(1, 6)]

# mAP@0.50 is 0 for these, so they are drawn but left out of the correlation
DEGENERATE = {f"gaussian_noise_S{s}" for s in (2, 3, 4, 5)}


def load_results():
    with open(RESULTS_CSV, newline="") as f:
        return {(r["model"], r["condition"], r["confidence_type"]): r for r in csv.DictReader(f)}


def spearman_result(model, method):
    """Family C row: mAP vs ECE over the 17 usable conditions, Bonferroni-corrected."""
    with open(STAT_TESTS_JSON) as f:
        for e in json.load(f):
            if (e.get("family") == "C_map_vs_ece_spearman" and e.get("model") == model
                    and e.get("confidence_type") == method):
                return e["spearman_rho"], e["p_bonferroni"], e["significant_bonferroni_0.05"]
    raise KeyError(f"no Spearman row for {model} {method}")


def status_label(rho, significant):
    if not significant:
        return "Stable (no detectable relationship)"
    return "Coupled" if rho < 0 else "Decoupled"


def plot_degradation(results, model, method, out_dir):
    rho, p, significant = spearman_result(model, method)
    ece = [float(results[(model, c, method)]["ece"]) for c in CONDITIONS]
    map50 = [float(results[(model, c, method)]["map50"]) for c in CONDITIONS]
    x = range(len(CONDITIONS))

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.plot(x, ece, color=METHOD_COLORS[method], marker="o", markersize=4, label="ECE")
    ax1.set_ylabel("ECE", color=METHOD_COLORS[method])
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(CONDITIONS, rotation=90, fontsize=7)
    ax1.set_xlabel("Condition (clean, then 4 corruption types x 5 severities)")

    ax2 = ax1.twinx()
    ax2.plot(x, map50, color="dimgray", linestyle="--", marker="s", markersize=4, label="mAP@0.50")
    ax2.set_ylabel("mAP@0.50", color="dimgray")

    for i, c in enumerate(CONDITIONS):
        if c in DEGENERATE:
            ax1.axvspan(i - 0.5, i + 0.5, color="lightgray", alpha=0.5)
    ax1.text(3.5, 0.5, "degenerate\n(mAP = 0)\nnot in the\ncorrelation", ha="center", va="center",
             fontsize=8, transform=ax1.get_xaxis_transform())

    ax1.set_title(f"{model.upper()} - {method.upper()}\n"
                  f"Spearman rho over the 17 usable conditions = {rho:.3f} "
                  f"(Bonferroni p = {p:.3f}) - {status_label(rho, significant)}", fontsize=11)
    fig.tight_layout()
    out_path = f"{out_dir}/{model}_{method}_full_degradation.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"{model} / {method}: rho={rho:.3f}, p_bonferroni={p:.3f} -> {out_path}")


def main(out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    results = load_results()
    for model in MODELS:
        for method in METHODS:
            plot_degradation(results, model, method, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECE and mAP@0.50 across all conditions, one plot per model and method")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    main(parser.parse_args().out_dir)
