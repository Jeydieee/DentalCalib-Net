# AUROC and AP of raw vs DentalCalib-Net v2 confidences on the validation images left out of training
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import json
import numpy as np
import torch
from scipy.stats import rankdata

from compute_map import greedy_ap, load_gt_boxes_by_filename
from train_dentalcalib_net_v2 import DentalCalibNet

VEC = project_path("stage4_outputs", "training_vectors_v2")
MODELS_DIR = project_path("stage4_outputs", "dentalcalib_net_models_v2_mixed")
GT_JSON = project_path("data_prep", "repool_output", "dentex_merged_1005_resized.json")
SEED = 42


def auroc(scores, labels):
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def to_xyxy(x):
    w, h, cx, cy = x[1], x[2], x[3], x[4]
    return [(cx - w / 2) * 640, (cy - h / 2) * 640,
            (cx + w / 2) * 640, (cy + h / 2) * 640]


def ap_of(mask, conf, X, groups, gt_sub, n_gt):
    dets = [{"filename": g, "bbox": to_xyxy(x), "confidence": float(c)}
            for g, x, c in zip(groups[mask], X[mask], conf[mask])]
    return greedy_ap(dets, gt_sub, n_gt)["ap"]


def evaluate(name, gt_all):
    with open(f"{VEC}/{name}_val_all_vectors.json") as f:
        data = json.load(f)
    X = np.array([d["input_vector"] for d in data], dtype=np.float64)
    y = np.array([d["label"] for d in data], dtype=np.int64)
    groups = np.array([d["image_filename"] for d in data])
    cond = np.array([d["condition"] for d in data])

    # identical split to training
    imgs = np.unique(groups)
    rng = np.random.RandomState(SEED)
    rng.shuffle(imgs)
    # same seed and shuffle as train_dentalcalib_net_v2.py, so these are the images it held out
    val_imgs = set(imgs[: int(len(imgs) * 0.2)])
    va = np.array([g in val_imgs for g in groups])

    gt_sub = {k: v for k, v in gt_all.items() if k in val_imgs}
    n_gt = sum(len(v) for v in gt_sub.values())

    ckpt = torch.load(f"{MODELS_DIR}/dentalcalib_net_{name}.pt", weights_only=False)
    model = DentalCalibNet()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    Xn = X.astype(np.float32).copy()
    Xn[:, 5:8] = (Xn[:, 5:8] - ckpt["feature_mean"]) / ckpt["feature_std"]
    with torch.no_grad():
        dcn = torch.sigmoid(model(torch.tensor(Xn))).numpy().ravel().astype(np.float64)
    raw = X[:, 0]

    print(f"\n=== {name}: {len(val_imgs)} held-out images, {n_gt} ground-truth boxes ===")
    print(f"{'condition':26s}{'AP raw':>9s}{'AP DCN':>9s}{'AUC raw':>10s}{'AUC DCN':>10s}")

    ap_r, ap_d = [], []
    for c in list(dict.fromkeys(cond.tolist())):
        m = va & (cond == c)
        if m.sum() == 0:
            continue
        a_r = ap_of(m, raw, X, groups, gt_sub, n_gt)
        a_d = ap_of(m, dcn, X, groups, gt_sub, n_gt)
        u_r, u_d = auroc(raw[m], y[m]), auroc(dcn[m], y[m])
        ap_r.append((c, a_r)); ap_d.append((c, a_d))
        print(f"{c:26s}{a_r:9.4f}{a_d:9.4f}{u_r:10.4f}{u_d:10.4f}")

    def mean(lst, skip_noise):
        v = [a for c, a in lst if not (skip_noise and c.startswith("gaussian_noise"))]
        return float(np.mean(v))

    print("-" * 64)
    print(f"mean AP, all conditions        raw {mean(ap_r, False):.4f}   DCN {mean(ap_d, False):.4f}")
    print(f"mean AP, excluding noise       raw {mean(ap_r, True):.4f}   DCN {mean(ap_d, True):.4f}")
    m = va
    print(f"AUROC pooled (held-out)        raw {auroc(raw[m], y[m]):.4f}   DCN {auroc(dcn[m], y[m]):.4f}")


if __name__ == "__main__":
    gt_all = load_gt_boxes_by_filename(GT_JSON)
    for m in ("yolov8", "rtdetr"):
        evaluate(m, gt_all)