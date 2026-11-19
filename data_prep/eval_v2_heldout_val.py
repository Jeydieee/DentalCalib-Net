# DentalCalib-Net v2 vs TS on the validation images left out of training, per condition
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import json
import numpy as np
import torch
from scipy.optimize import minimize_scalar

from calibration_metrics import compute_ece
from fit_temperature_scaling import (
    confidence_to_logit, apply_temperature, negative_log_likelihood,
)
from train_dentalcalib_net_v2 import DentalCalibNet

VEC = project_path("stage4_outputs", "training_vectors_v2")
MODELS_DIR = project_path("stage4_outputs", "dentalcalib_net_models_v2_mixed")
SEED = 42


def fit_T(conf, labels):
    logits = confidence_to_logit(conf)
    res = minimize_scalar(negative_log_likelihood, args=(logits, labels),
                          bounds=(0.01, 10.0), method="bounded")
    return float(res.x)


def ts(conf, T):
    return apply_temperature(confidence_to_logit(conf), T)


def evaluate(name):
    with open(f"{VEC}/{name}_val_all_vectors.json") as f:
        data = json.load(f)
    X = np.array([d["input_vector"] for d in data], dtype=np.float32)
    y = np.array([d["label"] for d in data], dtype=np.float64)
    groups = np.array([d["image_filename"] for d in data])
    cond = np.array([d["condition"] for d in data])

    # identical split to train_dentalcalib_net_v2.py
    imgs = np.unique(groups)
    rng = np.random.RandomState(SEED)
    rng.shuffle(imgs)
    # same seed and shuffle as train_dentalcalib_net_v2.py, so these are the images it held out
    val_imgs = set(imgs[: int(len(imgs) * 0.2)])
    is_val = np.array([g in val_imgs for g in groups])
    tr, va = ~is_val, is_val

    conf = X[:, 0].astype(np.float64)
    T_clean = fit_T(conf[tr & (cond == "clean")], y[tr & (cond == "clean")])
    T_mixed = fit_T(conf[tr], y[tr])
    print(f"\n=== {name}: T(clean-train)={T_clean:.3f}  T(mixed-train)={T_mixed:.3f}  "
          f"held-out images={len(val_imgs)} ===")

    ckpt = torch.load(f"{MODELS_DIR}/dentalcalib_net_{name}.pt", weights_only=False)
    model = DentalCalibNet()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    Xn = X.copy()
    Xn[:, 5:8] = (Xn[:, 5:8] - ckpt["feature_mean"]) / ckpt["feature_std"]
    with torch.no_grad():
        dcn = torch.sigmoid(model(torch.tensor(Xn))).numpy().ravel().astype(np.float64)

    scores = {
        "raw": conf,
        "TS(clean)": ts(conf, T_clean),
        "TS(mixed)": ts(conf, T_mixed),
        "DCN v2": dcn,
    }

    order = list(dict.fromkeys(cond.tolist()))
    print(f"{'condition':26s}{'n':>7s}{'pos':>6s}" + "".join(f"{k:>11s}" for k in scores))

    def row(label, mask):
        n = int(mask.sum())
        if n == 0:
            print(f"{label:26s}{0:7d}   (no held-out predictions)")
            return None
        vals = {k: compute_ece(v[mask], y[mask]) for k, v in scores.items()}
        print(f"{label:26s}{n:7d}{int(y[mask].sum()):6d}" +
              "".join(f"{vals[k]:11.4f}" for k in scores))
        return vals

    wins, total = 0, 0
    for c in order:
        vals = row(c, va & (cond == c))
        if vals and c != "clean":
            total += 1
            wins += vals["DCN v2"] < vals["TS(mixed)"]

    print("-" * 70)
    row("ALL corrupted (pooled)", va & (cond != "clean"))
    row("ALL incl. clean (pooled)", va)
    print(f"\nDCN v2 beats TS(mixed) in {wins} of {total} corrupted conditions.")


if __name__ == "__main__":
    for m in ("yolov8", "rtdetr"):
        evaluate(m)