# same 8-value vectors, pooling clean and corrupted validation predictions; writes training_vectors_v2/
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import json
import os
from pathlib import Path

from build_dentalcalib_vectors import build_vectors

CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'brightness_variation', 'jpeg_compression']
SEVERITIES = ['S1', 'S2', 'S3', 'S4', 'S5']

LABELED_V1 = project_path("stage4_outputs", "labeled_predictions")
LABELED_V2 = project_path("stage4_outputs", "labeled_predictions_v2")
OUT = project_path("stage4_outputs", "training_vectors_v2")


def main():
    Path(OUT).mkdir(parents=True, exist_ok=True)

    with open(project_path("data_prep", "quality_features.json")) as f:
        qf = json.load(f)
    with open(project_path("data_prep", "quality_features_val_ood_v2.json")) as f:
        qo = json.load(f)
    quality = {"val": qf["val"], **qo["val_ood"]}

    sources = {
        "yolov8": (
            f"{LABELED_V1}/yolov8_predictions_val_labeled.json",
            lambda k: f"{LABELED_V2}/yolov8_val_{k}_labeled.json",
        ),
        "rtdetr": (
            f"{LABELED_V1}/rtdetr_predictions_val_filtered_labeled.json",
            lambda k: f"{LABELED_V2}/rtdetr_val_{k}_filtered_labeled.json",
        ),
    }

    tmp = f"{OUT}/_tmp.json"
    for model, (clean_path, ood_path) in sources.items():
        all_vectors = []

        vecs = build_vectors(clean_path, quality, "val", tmp)
        for v in vecs:
            v["condition"] = "clean"
        all_vectors += vecs

        for c in CORRUPTIONS:
            for s in SEVERITIES:
                key = f"{c}_{s}"
                vecs = build_vectors(ood_path(key), quality, key, tmp)
                for v in vecs:
                    v["condition"] = key
                all_vectors += vecs

        out_path = f"{OUT}/{model}_val_all_vectors.json"
        with open(out_path, "w") as f:
            json.dump(all_vectors, f)
        pos = sum(1 for v in all_vectors if v["label"] == 1)
        print(f"\n{model}: {len(all_vectors)} vectors, {pos} positive "
              f"({100 * pos / len(all_vectors):.2f}%) -> {out_path}\n")

    os.remove(tmp)


if __name__ == "__main__":
    main()