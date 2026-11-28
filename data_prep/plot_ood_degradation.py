# ECE and mAP@0.50 across the 21 conditions, one plot per model and method, for v1 and v2, sized for a portrait letter page (6 in wide).
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

# v1 correlates over all 21 conditions; v2 leaves out the degenerate Gaussian noise S2-S5 (17 conditions)
VERSIONS = {
    "v1": dict(results=project_path("stage5_outputs", "calibration_results.csv"),
               stats=project_path("stage5_outputs", "statistical_tests.json"),
               scope="all 21 conditions", note="degenerate\n(mAP = 0)"),
    "v2": dict(results=project_path("stage5_outputs", "calibration_results_v2.csv"),
               stats=project_path("stage5_outputs", "statistical_tests_v2.json"),
               scope="the 17 usable conditions", note="degenerate\n(mAP = 0),\nnot in the\ncorrelation"),
}
DEFAULT_OUT_ROOT = project_path("stage5_outputs")

MODELS = ["yolov8", "rtdetr"]
METHODS = ["raw", "ts", "dcn"]
MODEL_NAMES = {"yolov8": "YOLOv8", "rtdetr": "RT-DETR"}
METHOD_NAMES = {"raw": "Raw confidence", "ts": "Temperature scaling", "dcn": "DentalCalib-Net"}
METHOD_COLORS = {"raw": "#C4501E", "ts": "#3F5F8F", "dcn": "#1E6E63"}  # same as the website
CORRUPTIONS = {"gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur",
               "brightness_variation": "Brightness variation", "jpeg_compression": "JPEG compression"}
CONDITIONS = ["clean"] + [f"{c}_S{s}" for c in CORRUPTIONS for s in range(1, 6)]

# mAP@0.50 is 0 for these, so they are drawn and shaded
DEGENERATE = {f"gaussian_noise_S{s}" for s in (2, 3, 4, 5)}


def load_results(path):
    with open(path, newline="") as f:
        return {(r["model"], r["condition"], r["confidence_type"]): r for r in csv.DictReader(f)}


def spearman_result(stats_path, model, method):
    """Family C row: mAP vs ECE across conditions, Bonferroni-corrected."""
    with open(stats_path) as f:
        for e in json.load(f):
            if (e.get("family") == "C_map_vs_ece_spearman" and e.get("model") == model
                    and e.get("confidence_type") == method):
                return e["spearman_rho"], e["p_bonferroni"], e["significant_bonferroni_0.05"]
    raise KeyError(f"no Spearman row for {model} {method}")


def status_label(rho, significant):
    if not significant:
        return "Stable (no detectable relationship)"
    return "Coupled" if rho < 0 else "Decoupled"


def plot_degradation(cfg, results, model, method, out_dir):
    rho, p, significant = spearman_result(cfg["stats"], model, method)
    ece = [float(results[(model, c, method)]["ece"]) for c in CONDITIONS]
    map50 = [float(results[(model, c, method)]["map50"]) for c in CONDITIONS]
    x = list(range(len(CONDITIONS)))
    color = METHOD_COLORS[method]

    fig, ax1 = plt.subplots(figsize=(6.0, 4.6))
    l1, = ax1.plot(x, ece, color=color, lw=1.6, marker="o", ms=3.5, label="ECE (left axis)")
    ax1.set_ylabel("ECE", color=color, fontsize=8)
    ax1.tick_params(labelsize=7)
    ax1.set_xticks(x)
    # short tick labels; the corruption name sits under each group of five severities
    ax1.set_xticklabels(["clean"] + [f"S{s}" for _ in CORRUPTIONS for s in range(1, 6)], fontsize=6)
    ax1.set_xlim(-0.6, len(CONDITIONS) - 0.4)

    ax2 = ax1.twinx()
    l2, = ax2.plot(x, map50, color="dimgray", linestyle="--", lw=1.3, marker="s", ms=3, label="mAP@0.50 (right axis)")
    ax2.set_ylabel("mAP@0.50", color="dimgray", fontsize=8)
    ax2.tick_params(labelsize=7)

    for i, c in enumerate(CONDITIONS):
        if c in DEGENERATE:
            ax1.axvspan(i - 0.5, i + 0.5, color="lightgray", alpha=0.5)
    ax1.text(3.5, 0.5, cfg["note"], ha="center", va="center", fontsize=6, transform=ax1.get_xaxis_transform())
    for boundary in (0.5, 5.5, 10.5, 15.5):
        ax1.axvline(boundary, color="gray", lw=0.6, ls=":")
    for k, name in enumerate(CORRUPTIONS.values()):
        ax1.text(3 + 5 * k, -0.11, name, ha="center", va="top", fontsize=7, transform=ax1.get_xaxis_transform())

    ax1.set_title(f"{MODEL_NAMES[model]}: {METHOD_NAMES[method]}\n"
                  f"Spearman rho over {cfg['scope']} = {rho:.3f}\n"
                  f"Bonferroni p = {p:.3f}: {status_label(rho, significant)}", fontsize=8.5)
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper center", bbox_to_anchor=(0.5, -0.2),
               ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout()
    out_path = f"{out_dir}/{model}_{method}_full_degradation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{model} / {method}: rho={rho:.3f}, p_bonferroni={p:.3f} -> {out_path}")


def run_version(version, out_root):
    cfg = VERSIONS[version]
    out_dir = Path(out_root) / f"ood_degradation_plots_{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(cfg["results"])
    for model in MODELS:
        for method in METHODS:
            plot_degradation(cfg, results, model, method, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECE and mAP@0.50 across all conditions, one plot per model and method")
    parser.add_argument("--version", choices=["v1", "v2", "both"], default="both")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="folder that receives ood_degradation_plots_<version>/")
    args = parser.parse_args()
    for v in (["v1", "v2"] if args.version == "both" else [args.version]):
        run_version(v, args.out_root)
