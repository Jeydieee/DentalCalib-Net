# applies clean-fit TS, mixed-fit TS and DentalCalib-Net v2 to the raw predictions; writes recalibrated_predictions_v2*/
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import json
from pathlib import Path

from apply_recalibration_unweighted import (
    load_dentalcalib_model, apply_recalibration_to_condition,
)
from fit_temperature_scaling import fit_temperature

STAGE2_DIR = project_path("stage2_outputs")
FILTERED_DIR = project_path("stage4_outputs", "rtdetr_filtered")
VEC_V2 = project_path("stage4_outputs", "training_vectors_v2")
DCN_DIR = project_path("stage4_outputs", "dentalcalib_net_models_v2_mixed")
QUALITY_PATH = project_path("data_prep", "quality_features.json")
TS_CLEAN_PATH = project_path("stage4_outputs", "temperature_scaling_params.json")
TS_MIXED_PATH = project_path("stage4_outputs", "temperature_scaling_params_v2_mixed.json")

CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'brightness_variation', 'jpeg_compression']
SEVERITIES = ['S1', 'S2', 'S3', 'S4', 'S5']
MODELS = ['yolov8', 'rtdetr']


def run(out_dir, temperatures, dcn_models, quality_features):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for model_key in MODELS:
        print(f"\n=== {model_key} -> {out_dir} (T={temperatures[model_key]:.4f}) ===")
        dcn_model, mean, std = dcn_models[model_key]
        T = temperatures[model_key]

        if model_key == 'yolov8':
            clean_path = f"{STAGE2_DIR}/yolov8_predictions_clean.json"
        else:
            clean_path = f"{FILTERED_DIR}/rtdetr_predictions_clean_filtered.json"
        apply_recalibration_to_condition(
            clean_path, quality_features, 'test_clean',
            dcn_model, mean, std, T,
            f"{out_dir}/{model_key}_clean_recalibrated.json",
        )

        for c in CORRUPTIONS:
            for s in SEVERITIES:
                key = f"{c}_{s}"
                if model_key == 'yolov8':
                    pred_path = f"{STAGE2_DIR}/yolov8_ood_predictions/yolov8_{c}_{s}.json"
                else:
                    pred_path = f"{FILTERED_DIR}/rtdetr_{c}_{s}_filtered.json"
                apply_recalibration_to_condition(
                    pred_path, quality_features, key,
                    dcn_model, mean, std, T,
                    f"{out_dir}/{model_key}_{c}_{s}_recalibrated.json",
                    is_ood=True,
                )


def main():
    with open(QUALITY_PATH) as f:
        quality_features = json.load(f)

    dcn_models = {k: load_dentalcalib_model(f"{DCN_DIR}/dentalcalib_net_{k}.pt")
                  for k in MODELS}

    with open(TS_CLEAN_PATH) as f:
        ts_clean = {k: v['temperature'] for k, v in json.load(f).items()}

    mixed_params = {}
    for k in MODELS:
        T, nll = fit_temperature(f"{VEC_V2}/{k}_val_all_vectors.json")
        mixed_params[k] = {'temperature': T, 'nll': nll}
        print(f"{k}: TS fitted on combined validation data: T={T:.4f}, NLL={nll:.4f}")
    with open(TS_MIXED_PATH, 'w') as f:
        json.dump(mixed_params, f, indent=2)
    ts_mixed = {k: v['temperature'] for k, v in mixed_params.items()}

    run(project_path("stage4_outputs", "recalibrated_predictions_v2"),
        ts_clean, dcn_models, quality_features)
    run(project_path("stage4_outputs", "recalibrated_predictions_v2_tsmixed"),
        ts_mixed, dcn_models, quality_features)

    print("\nDone.")


if __name__ == "__main__":
    main()