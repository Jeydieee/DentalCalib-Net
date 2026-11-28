# DentalCalib-Net

_*Thesis Writing 2 - Group 8*_

Calibration reliability of RT-DETR and YOLOv8 for impacted tooth detection on the DENTEX 2023 panoramic radiographs, with DentalCalib-Net as a quality-aware recalibration method. This repository holds the data-preparation and analysis scripts, the stored results, and the website that displays them.

## Run the website

The website needs Python 3 and one download. Nothing else from the `.gitignore` list is needed to run it.

1. Clone the repository.
2. Open the [Google Drive folder](https://drive.google.com/drive/folders/1KHoEmrtRtIFPXeoI1t-jHSemyPH3gzsK?usp=sharing) and download its `frontend` folder (Drive gives it as one zip). Unzip it in the repository root so it merges with the `frontend/` folder there, then unzip the images zip inside `frontend/` so the folder is `frontend/images/` (about 2.9 GB, 4,221 PNG files). If you end up with `frontend/images/images/`, move the inner folder up one level. Afterwards `frontend/images/clean/test_0.png` must exist. The images folder has 21 sub-folders, each with the same 201 test images:

   ```
   frontend/images/
     clean/                    test_0.png, test_111.png, ...
     gaussian_noise_S1/ ... S5/
     motion_blur_S1/ ... S5/
     brightness_variation_S1/ ... S5/
     jpeg_compression_S1/ ... S5/
   ```

3. From the repository root, start a local server:

   ```powershell
   python -m http.server 8000 --directory frontend
   ```

4. Open `http://localhost:8000`.

Run the command from the repository root. `--directory frontend` is resolved from the folder you start in, so from anywhere else the server serves an empty folder and every page shows 404s. Opening `index.html` as a `file://` URL does not work either, because the browser blocks the JSON files. If the port is taken, use another one (for example 8001). After pulling new changes, reload with Ctrl+Shift+R.

Everything the pages show (tables, charts, averages, per-image metrics) is read from `frontend/data/`, which is committed. The images are only needed by the Live OPG Auditor to draw the radiographs. The auditor does not run the detectors: it shows saved predictions for the 201 DENTEX test images, so a file must keep its original name (for example `test_0.png`).

## What is in the repository

| Path                                                         | Contents                                                                                                                                    |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `frontend/`                                                  | the website: `index.html`, `script.js`, `style.css`, `vendor/` (Chart.js) and `data/` (results as JSON)                                     |
| `data_prep/`                                                 | all scripts, in the order described below                                                                                                   |
| `data_prep/repool_output/`, `label_output/`, `split_output/` | merged annotations (1,005 images), impacted-tooth buckets and the 60/20/20 split IDs                                                        |
| `json_files/`                                                | the original DENTEX annotation files used by the merge                                                                                      |
| `stage2_outputs/`                                            | YOLOv8 and RT-DETR predictions (clean, corrupted test, validation) and their training settings                                              |
| `stage4_outputs/`                                            | only the small final files are committed (DentalCalib-Net models, temperature-scaling parameters, ablation and Gaussian-noise check results); the full folder is an optional download |
| `stage5_outputs/`                                            | calibration metrics, tables, statistical tests and plots                                                                                    |
| `v1_archive/`                                                | the first version of the scripts and results, kept for reference                                                                            |
| `test_codes/`, `lookup.py`                                   | helper scripts for the LabelMe test annotations and for looking up an image                                                                 |

## Files that are not in Git

`.gitignore` leaves out large generated folders. The [Google Drive folder](https://drive.google.com/drive/folders/1KHoEmrtRtIFPXeoI1t-jHSemyPH3gzsK?usp=sharing) has them as zip files:

- **Images** (required to run the website, about 2.9 GB): the images zip in the drive's `frontend` folder. Follow step 2 above so that `frontend/images/` exists.
- **Stage 4 outputs** (optional, about 780 MB): the `stage4_outputs` zip at the top level of the drive folder, next to `frontend`. It holds the whole `stage4_outputs/` folder. Unzip it at the repository root so it sits next to `data_prep/`, and let it overwrite the small files that are already there. Check that you do not end up with `stage4_outputs/stage4_outputs/`. It is needed for the checks in "Check the results" and for `export_frontend_data_v2.py` / `export_reliability_bins_v2.py`, and it lets you rebuild from step 8 below without redoing steps 4 to 7.

The other ignored folders (`dataset_split/`, `yolo_dataset/`) are not on the drive. The scripts below rebuild them, and the raw DENTEX data comes from its original source.

## Rebuild the results (optional)

You only need this to regenerate results, not to run the website.

Setup:

```powershell
pip install -r requirements.txt
```

`requirements.txt` lists the versions the scripts and checks were run with (Python 3.14.6). The original training environment was not recorded, so exact metric values are only guaranteed against these versions.

The original DENTEX 2023 images are external (Hugging Face, `ibrahimhamamci/DENTEX`) and are not in the repository. Scripts that read them use `DENTEX_RAW_DATA_ROOT`: set it to the folder containing `training_data`, `validation_data` and `test_data`. If it is unset they look for a `DENTEX 2023` folder in the repository root.

```powershell
$env:DENTEX_RAW_DATA_ROOT = "D:\datasets\DENTEX 2023"
```

```bash
export DENTEX_RAW_DATA_ROOT="/datasets/DENTEX 2023"
```

Every script resolves its inputs and outputs from the repository root, so run them as `python data_prep/<script>.py` from there. The exceptions are `repool.py`, `split.py`, `resize_and_grayscale.py` and `verify_bbox_alignment.py`: they read or write bare file names such as `strat_labels.json`, so they depend on the folder they are started from. Their outputs are already committed.

The order below comes from each script's inputs and outputs. The full chain has not been re-run from scratch. The random seed is 42 for the split, the test corruptions and the model training, and 2024 for the corrupted validation images.

| Step                  | Scripts                                                                                                                                                                               | Result                                                                                                              |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| 1. Data               | `repool.py`, `label.py`, `split.py`, `resize_and_grayscale.py`                                                                                                                        | merged annotations, impacted-tooth buckets (0, 1, 2+), 60/20/20 split, 640x640 grayscale images in `dataset_split/` |
| 2. YOLO training data | `convert_to_yolo_labels.py`, `copy_yolo_images.py`                                                                                                                                    | `yolo_dataset/`                                                                                                     |
| 3. Detectors          | not in this repository                                                                                                                                                                | YOLOv8 and RT-DETR were trained and run on Kaggle; their predictions are in `stage2_outputs/`                       |
| 4. Corruptions        | `generate_ood_corruptions.py`, `generate_val_corruptions_v2.py`                                                                                                                       | 4 corruption types x 5 severities for the test and validation images                                                |
| 5. Labelling          | `filter_rtdetr_topk.py`, `batch_iou_labeling.py`, `label_filtered_rtdetr.py`, `label_val_ood_v2.py`                                                                                   | predictions labelled correct or not (IoU >= 0.50); RT-DETR keeps its top 50 per image                               |
| 6. Quality features   | `extract_quality_features_batch.py`, `extract_quality_features_val_ood_v2.py`                                                                                                         | sharpness, exposure and JPEG-blockiness features                                                                    |
| 7. Recalibration      | `build_dentalcalib_vectors.py`, `fit_temperature_scaling.py`, `build_dentalcalib_vectors_v2.py`, `train_dentalcalib_net_v2.py`, `apply_recalibration_v2.py`, `assign_quadrants_v2.py` | temperature scaling, DentalCalib-Net and per-quadrant predictions in `stage4_outputs/`                              |
| 8. Metrics            | `run_all_calibration_metrics.py`, `compute_nll.py`, `compile_table_9.py`, `compile_table_10_v2.py`, `compile_table_10_v2_ap.py`                                                       | `stage5_outputs/calibration_results_v2.csv`, NLL values and thesis Tables 9 and 10                                  |
| 9. Tables and tests   | `build_table_11_v2.py` to `build_table_20_v2.py`, `table19_recheck_v2.py`, `table21_nll_cohens_d.py`, `run_statistical_tests_v2.py`, `run_statistical_tests_v2_all21.py`              | thesis Tables 11-21 and the statistical tests                                                                       |
| 10. Website data      | `export_frontend_data_v2.py`, `export_reliability_bins_v2.py`, `copy_auditor_images.py`                                                                                               | `frontend/data/` and `frontend/images/`                                                                             |

Notes on the table:

- The exact options used for `run_all_calibration_metrics.py` in the final run are not recorded yet. Its defaults point at the first-version folders, so pass `--recal-dir` and `--out-csv`/`--out-json` for other versions.
- `compile_table_9.py` reads `stage5_outputs/calibration_results.json`, the default output name of `run_all_calibration_metrics.py`.
- `run_statistical_tests_v2_all21.py` has the same default output names as `run_statistical_tests_v2.py`. Pass `--out-json` and `--out-csv` so one does not overwrite the other.
- Gaussian noise S2-S5 are degenerate (mAP@0.50 = 0), so the 17 usable conditions are used for the statistical tests, and the website marks them.
- `plot_reliability_diagrams.py` draws the single-panel diagrams into `stage5_outputs/reliability_diagrams_v2/`. `plot_ood_degradation.py` draws the ECE and mAP@0.50 plots for both versions into `stage5_outputs/ood_degradation_plots_v1/` and `ood_degradation_plots_v2/`.
- `plot_reliability_combined.py` draws one reliability diagram per model and condition with raw, TS and DentalCalib-Net together, for both versions, into `stage5_outputs/reliability_diagrams_combined/v1/` and `v2/`.
- `plot_reliability_panels.py` draws the same diagrams as one five-panel figure (S1 to S5) per model and corruption type into `stage5_outputs/reliability_diagrams_5panel/v1/` and `v2/`.

## Check the results

From the repository root. The first check reads `stage4_outputs/quadrant_labeled_predictions_v2/`, so download the stage 4 zip first:

```powershell
python data_prep/verify_frontend_v2.py
node data_prep/verify_degradation_stats.js
```

The first compares `frontend/data/` with the stored results and the thesis tables. The second checks that the website's Spearman values match thesis Table 18.
