# DentalCalib-Net

_*Thesis Writing 2 - Group 8*_

## Data paths

Scripts resolve files inside this repository relative to the repository root, so the checkout can live at any path on any operating system. The original DENTEX image folders are external and are not included in the repository. Set `DENTEX_RAW_DATA_ROOT` to the directory containing `training_data`, `validation_data`, and `test_data` before running scripts that read original images. If unset, scripts look for a `DENTEX 2023` directory in the repository root.

PowerShell example:

```powershell
$env:DENTEX_RAW_DATA_ROOT = "D:\datasets\DENTEX 2023"
```

For Bash:

```bash
export DENTEX_RAW_DATA_ROOT="/datasets/DENTEX 2023"
```

## Frontend auditor setup

The auditor displays precomputed predictions; it does not run YOLOv8 or RT-DETR on arbitrary uploads. Only the 201 supported DENTEX test images, using their original filenames, have saved predictions.

`frontend/data/` holds the v2 results as committed JSON and is the artifact the website serves. `frontend/images/` (the 201 test images and their corrupted versions, about 3 GB) is excluded from Git by `.gitignore`; a fresh clone needs a copy from a shared drive or from a teammate. Keep its directory structure. Without the images, the auditor cannot draw the radiographs.

To regenerate `frontend/data/`, run these from the repo root. They need the local, git-ignored `stage4_outputs/quadrant_labeled_predictions_v2/` and the tracked `stage5_outputs/` v2 files; they only reformat existing results and do not change any metric:

```powershell
python data_prep/export_frontend_data_v2.py
python data_prep/export_reliability_bins_v2.py
python data_prep/verify_frontend_v2.py
```

Serve the frontend over HTTP so browsers can fetch its JSON data files:

```powershell
python -m http.server 8000 --directory frontend
```

Then open `http://localhost:8000`. Opening `index.html` directly as a `file://` URL may prevent the browser from loading the JSON files.
