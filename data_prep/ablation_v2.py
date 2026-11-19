# ablation of DentalCalib-Net v2 on held-out validation images: feature groups, clean-only, weighting, split, weight decay
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import argparse
import copy
import json
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar

from calibration_metrics import compute_ece
from compute_map import load_gt_boxes_by_filename
from fit_temperature_scaling import (
    confidence_to_logit, apply_temperature, negative_log_likelihood,
)
from train_dentalcalib_net_v2 import DentalCalibNet
from eval_v2_map_heldout import auroc, ap_of, VEC, GT_JSON

EVAL_SEED = 42   # same 40 evaluation images as before

# vector columns: 0 raw confidence, 1-4 box geometry, 5-7 quality features; drop= lists columns to remove
DEFAULTS = dict(drop=[], clean_only=False, weighted=False, box_split=False, wd=1e-4)
VARIANTS = {
    "full":       dict(),
    "no_quality": dict(drop=[5, 6, 7]),
    "no_bbox":    dict(drop=[1, 2, 3, 4]),
    "conf_only":  dict(drop=[1, 2, 3, 4, 5, 6, 7]),
    "clean_only": dict(clean_only=True),
    "weighted":   dict(weighted=True),
    "box_split":  dict(box_split=True),
    "no_wd":      dict(wd=0.0),
}


def load(name):
    with open(f"{VEC}/{name}_val_all_vectors.json") as f:
        data = json.load(f)
    X = np.array([d["input_vector"] for d in data], dtype=np.float64)
    y = np.array([d["label"] for d in data], dtype=np.int64)
    groups = np.array([d["image_filename"] for d in data])
    cond = np.array([d["condition"] for d in data])
    imgs = np.unique(groups)
    rng = np.random.RandomState(EVAL_SEED)
    rng.shuffle(imgs)
    eval_imgs = set(imgs[: int(len(imgs) * 0.2)])
    is_eval = np.array([g in eval_imgs for g in groups])
    return X, y, groups, cond, is_eval, eval_imgs


def train_one(X, y, groups, cond, is_eval, cfg, seed, epochs, patience):
    keep = [i for i in range(8) if i not in cfg["drop"]]
    pool = ~is_eval
    if cfg["clean_only"]:
        pool = pool & (cond == "clean")
    idx_pool = np.nonzero(pool)[0]

    rng = np.random.RandomState(1000 + seed)
    if cfg["box_split"]:
        perm = rng.permutation(idx_pool)
        k = int(len(perm) * 0.2)
        es_idx, tr_idx = perm[:k], perm[k:]
    else:
        imgs = np.unique(groups[idx_pool])
        rng.shuffle(imgs)
        es = set(imgs[: int(len(imgs) * 0.2)])
        m = np.array([groups[i] in es for i in idx_pool])
        es_idx, tr_idx = idx_pool[m], idx_pool[~m]

    mean = X[tr_idx][:, 5:8].mean(axis=0)
    std = X[tr_idx][:, 5:8].std(axis=0)
    std[std == 0] = 1.0
    Xn = X.astype(np.float32).copy()
    Xn[:, 5:8] = (Xn[:, 5:8] - mean) / std
    Xn = Xn[:, keep]

    torch.manual_seed(seed)
    Xt = torch.tensor(Xn[tr_idx])
    yt = torch.tensor(y[tr_idx], dtype=torch.float32).unsqueeze(1)
    Xe = torch.tensor(Xn[es_idx])
    ye = torch.tensor(y[es_idx], dtype=torch.float32).unsqueeze(1)

    model = DentalCalibNet(input_dim=len(keep))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    if cfg["weighted"]:
        n_pos = float(yt.sum())
        crit = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([(len(yt) - n_pos) / max(n_pos, 1.0)]))
    else:
        crit = nn.BCEWithLogitsLoss()

    best, wait, best_state = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            crit(model(Xt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = crit(model(Xe), ye).item()
        if vl < best:
            best, wait, best_state = vl, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(Xn[is_eval]))).numpy().ravel()
    return p.astype(np.float64)


def score(conf, y_e, cond_e, X_e, g_e, gt_sub, n_gt):
    cor = cond_e != "clean"
    non_noise = [c for c in dict.fromkeys(cond_e.tolist())
                 if not c.startswith("gaussian_noise")]
    aps = [ap_of(cond_e == c, conf, X_e, g_e, gt_sub, n_gt) for c in non_noise]
    return {
        "ece_corr": compute_ece(conf[cor], y_e[cor]),
        "ece_clean": compute_ece(conf[~cor], y_e[~cor]),
        "auroc": auroc(conf, y_e),
        "ap": float(np.mean(aps)),
    }


def fit_T(conf, labels):
    res = minimize_scalar(negative_log_likelihood,
                          args=(confidence_to_logit(conf), labels),
                          bounds=(0.01, 10.0), method="bounded")
    return float(res.x)


def show(label, runs):
    arr = {k: np.array([r[k] for r in runs]) for k in runs[0]}
    cells = "".join(
        f"{arr[k].mean():>9.4f}" + (f" ±{arr[k].std():.4f}" if len(runs) > 1 else "        ")
        for k in ("ece_corr", "ece_clean", "auroc", "ap"))
    print(f"{label:14s}{cells}")


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--models", nargs="+", default=["yolov8", "rtdetr"])
    ap_.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap_.add_argument("--seeds", type=int, default=3)
    ap_.add_argument("--epochs", type=int, default=150)
    ap_.add_argument("--patience", type=int, default=10)
    args = ap_.parse_args()

    gt_all = load_gt_boxes_by_filename(GT_JSON)

    for name in args.models:
        X, y, groups, cond, is_eval, eval_imgs = load(name)
        gt_sub = {k: v for k, v in gt_all.items() if k in eval_imgs}
        n_gt = sum(len(v) for v in gt_sub.values())
        X_e, y_e, g_e, c_e = X[is_eval], y[is_eval], groups[is_eval], cond[is_eval]

        print(f"\n=== {name}: {len(eval_imgs)} eval images, {n_gt} GT boxes ===")
        print(f"{'variant':14s}{'ECE corrupted':>18s}{'ECE clean':>18s}"
              f"{'AUROC':>18s}{'AP (no noise)':>18s}")

        raw = X_e[:, 0]
        T = fit_T(X[~is_eval][:, 0], y[~is_eval].astype(np.float64))
        ts = apply_temperature(confidence_to_logit(raw), T)
        show("raw", [score(raw, y_e, c_e, X_e, g_e, gt_sub, n_gt)])
        show("TS(mixed)", [score(ts, y_e, c_e, X_e, g_e, gt_sub, n_gt)])

        out = {}
        for vname in args.variants:
            cfg = {**DEFAULTS, **VARIANTS[vname]}
            runs = []
            for seed in range(args.seeds):
                p = train_one(X, y, groups, cond, is_eval, cfg, seed,
                              args.epochs, args.patience)
                runs.append(score(p, y_e, c_e, X_e, g_e, gt_sub, n_gt))
                print(f"   ({vname} seed {seed} done)", flush=True)
            out[vname] = runs
            show(vname, runs)

        with open(project_path("stage4_outputs", f"ablation_v2_{name}.json"), "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()