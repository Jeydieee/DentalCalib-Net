# filters (RT-DETR top-50) and labels predictions on the corrupted validation images; writes the *_v2 folders
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

from pathlib import Path

from filter_rtdetr_topk import process_and_filter
from label_filtered_rtdetr import load_ground_truth, process_prediction_file

CORRUPTION_TYPES = ['gaussian_noise', 'motion_blur', 'brightness_variation', 'jpeg_compression']
SEVERITIES = ['S1', 'S2', 'S3', 'S4', 'S5']
# same top-K as the test predictions
K = 50

GT_PATH = project_path("data_prep", "repool_output", "dentex_merged_1005_resized.json")
STAGE2_DIR = project_path("stage2_outputs")
FILTERED_DIR = project_path("stage4_outputs", "rtdetr_filtered_v2")
LABELED_DIR = project_path("stage4_outputs", "labeled_predictions_v2")


def main():
    Path(FILTERED_DIR).mkdir(parents=True, exist_ok=True)
    Path(LABELED_DIR).mkdir(parents=True, exist_ok=True)

    gt_by_filename = load_ground_truth(GT_PATH)

    print("Filtering RT-DETR corrupted-validation predictions (top-50)...")
    for c in CORRUPTION_TYPES:
        for s in SEVERITIES:
            process_and_filter(
                f"{STAGE2_DIR}/rtdetr_val_ood_predictions/rtdetr_val_{c}_{s}.json",
                f"{FILTERED_DIR}/rtdetr_val_{c}_{s}_filtered.json",
                k=K,
            )

    print("\nLabeling RT-DETR corrupted-validation predictions...")
    for c in CORRUPTION_TYPES:
        for s in SEVERITIES:
            process_prediction_file(
                f"{FILTERED_DIR}/rtdetr_val_{c}_{s}_filtered.json",
                gt_by_filename,
                f"{LABELED_DIR}/rtdetr_val_{c}_{s}_filtered_labeled.json",
            )

    print("\nLabeling YOLOv8 corrupted-validation predictions...")
    for c in CORRUPTION_TYPES:
        for s in SEVERITIES:
            process_prediction_file(
                f"{STAGE2_DIR}/yolov8_val_ood_predictions/yolov8_val_{c}_{s}.json",
                gt_by_filename,
                f"{LABELED_DIR}/yolov8_val_{c}_{s}_labeled.json",
            )

    print("\nDone.")


if __name__ == "__main__":
    main()