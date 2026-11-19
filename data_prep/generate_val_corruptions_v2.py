# same corruptions on the validation images with a different seed; writes dataset_split/ood_val/
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import cv2
import numpy as np
from pathlib import Path
import imgaug as ia

# reuse the exact same parameters and augmenters as the test-set corruptions
from generate_ood_corruptions import (
    get_augmenter, CORRUPTION_NAMES, SEVERITY_LEVELS,
)

VAL_DIR = project_path("dataset_split", "val")
OUTPUT_BASE = project_path("dataset_split", "ood_val")   # new folder, v2 only
SEED = 2024                                              # different from the test set's 42


def generate_val_ood_sets(val_dir=VAL_DIR, output_base=OUTPUT_BASE, seed=SEED):
    ia.seed(seed)            # imgaug has its own random generator
    np.random.seed(seed)

    image_files = sorted(Path(val_dir).glob("*.png"))
    print(f"Found {len(image_files)} validation images.\n")

    for corruption_name in CORRUPTION_NAMES:
        for severity in SEVERITY_LEVELS:
            out_dir = Path(output_base) / corruption_name / f"S{severity}"
            out_dir.mkdir(parents=True, exist_ok=True)

            augmenter = get_augmenter(corruption_name, severity)
            processed = 0
            for img_path in image_files:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                cv2.imwrite(str(out_dir / img_path.name), augmenter(image=img))
                processed += 1
            print(f"{corruption_name} S{severity}: {processed} images -> {out_dir}")

    print(f"\nDone. {len(CORRUPTION_NAMES) * len(SEVERITY_LEVELS)} validation OOD sets generated.")


if __name__ == "__main__":
    generate_val_ood_sets()