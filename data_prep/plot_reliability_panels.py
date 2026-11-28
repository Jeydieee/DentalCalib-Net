# Five-panel reliability figure (S1-S5) per model and corruption type, raw / TS / DentalCalib-Net in every panel.
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, project_path("data_prep"))
from calibration_metrics import bin_statistics, compute_ece
from plot_reliability_combined import (CORRUPTIONS, DEGENERATE, FIELDS, MODEL_NAMES, N_BINS, STYLE, TOLERANCE,
                                       VERSIONS, load_predictions, load_table_ece)

DEFAULT_OUT_DIR = project_path("stage5_outputs", "reliability_diagrams_5panel")
SEVERITIES = range(1, 6)

# thinner than the single-panel figures so five panels stay readable
PANEL_STYLE = {m: {**s, "lw": s["lw"] * 0.75, "ms": s["ms"] * 0.7} for m, s in STYLE.items()}
SHORT = {"raw": "raw", "ts": "TS", "dcn": "DCN"}


def plot_panels(pred_dir, table_ece, model, corruption, out_path):
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.9), sharey=True)
    for ax, severity in zip(axes, SEVERITIES):
        condition = f"{corruption}_S{severity}"
        preds = load_predictions(pred_dir, model, condition)
        labels = [int(p["label"]) for p in preds]
        ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=1, alpha=0.6, label="Perfect calibration", zorder=1)

        eces = {}
        for method in ("raw", "ts", "dcn"):
            conf = [p[FIELDS[method]] for p in preds]
            stats = bin_statistics(conf, labels, N_BINS, min_bin_count=1)
            eces[method] = compute_ece(conf, labels, N_BINS, min_bin_count=1)
            if abs(eces[method] - table_ece[(model, condition, method)]) > TOLERANCE:
                sys.exit(f"ECE mismatch for {model} {condition} {method}")
            st = PANEL_STYLE[method]
            ax.plot(stats["confidence"], stats["accuracy"], color=st["color"], lw=st["lw"], marker=st["marker"],
                    ms=st["ms"], alpha=st["alpha"], zorder=st["zorder"], label=st["label"])

        note = f"n = {len(preds)}" + (", degenerate (mAP = 0)" if condition in DEGENERATE else "")
        ax.set_title(f"Severity {severity}\n{note}", fontsize=11)
        ax.set_xlabel("Mean predicted confidence\nECE: " + " | ".join(f"{SHORT[m]} {eces[m]:.4f}" for m in eces),
                      fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed accuracy", fontsize=11)

    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.suptitle(f"{MODEL_NAMES[model]}: {CORRUPTIONS[corruption].lower()}", fontsize=14)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_version(version, out_root):
    pred_dir, results_csv = VERSIONS[version]
    out_dir = Path(out_root) / version
    out_dir.mkdir(parents=True, exist_ok=True)
    table_ece = load_table_ece(results_csv)
    count = 0
    for model in MODEL_NAMES:
        for corruption in CORRUPTIONS:
            plot_panels(pred_dir, table_ece, model, corruption, out_dir / f"{model}_{corruption}_5panel.png")
            count += 1
    print(f"{version}: wrote {count} figures -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="five-panel (S1-S5) reliability figures per corruption type")
    parser.add_argument("--version", choices=["v1", "v2", "both"], default="both")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    for v in (["v1", "v2"] if args.version == "both" else [args.version]):
        run_version(v, args.out_dir)
