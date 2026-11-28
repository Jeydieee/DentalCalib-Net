# Five-panel reliability figure (S1-S5) per model and corruption type, sized for a portrait letter page (6 in wide).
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

# thinner lines and smaller markers than the single-panel figures, since each panel is only about 1.6 in wide
PANEL_STYLE = {m: {**s, "lw": s["lw"] * 0.55, "ms": s["ms"] * 0.5} for m, s in STYLE.items()}
SHORT = {"raw": "raw", "ts": "TS", "dcn": "DCN"}


def plot_panels(pred_dir, table_ece, model, corruption, out_path):
    # 2 rows x 3 columns: S1-S3 on top, S4-S5 below, legend in the sixth cell
    fig, axes = plt.subplots(2, 3, figsize=(6.0, 5.6), sharey="row")
    cells = list(axes.flat)
    for ax, severity in zip(cells[:5], SEVERITIES):
        condition = f"{corruption}_S{severity}"
        preds = load_predictions(pred_dir, model, condition)
        labels = [int(p["label"]) for p in preds]
        ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=0.8, alpha=0.6, label="Perfect calibration", zorder=1)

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

        title = f"S{severity} (n = {len(preds)})"
        if condition in DEGENERATE:
            title += "\ndegenerate: mAP = 0"
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(f"Mean predicted confidence\nECE  raw {eces['raw']:.4f}  TS {eces['ts']:.4f}\nDCN {eces['dcn']:.4f}",
                      fontsize=6.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=6.5)
        ax.set_box_aspect(1)
        ax.grid(alpha=0.25)
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed accuracy", fontsize=7)

    handles, names = cells[0].get_legend_handles_labels()
    cells[5].axis("off")
    cells[5].legend(handles, names, loc="center", fontsize=7.5, frameon=False)
    fig.suptitle(f"{MODEL_NAMES[model]}: {CORRUPTIONS[corruption].lower()}", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=1.0, w_pad=0.6)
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
