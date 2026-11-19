# same quality features for the corrupted validation images; writes quality_features_val_ood_v2.json
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import json
from extract_quality_features_batch import (
    process_folder, CORRUPTION_TYPES, SEVERITIES,
)

OOD_VAL_BASE = project_path("dataset_split", "ood_val")
OUTPUT_PATH = project_path("data_prep", "quality_features_val_ood_v2.json")


def main():
    out = {"val_ood": {}}
    for corruption in CORRUPTION_TYPES:
        for severity in SEVERITIES:
            key = f"{corruption}_{severity}"
            out["val_ood"][key] = process_folder(f"{OOD_VAL_BASE}/{corruption}/{severity}")
            print(f"  {key}: {len(out['val_ood'][key])} images processed.")

    with open(OUTPUT_PATH, "w") as f:
        json.dump(out, f)
    print(f"\nDone. Saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()