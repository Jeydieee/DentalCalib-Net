# trains DentalCalib-Net v2 on clean + corrupted validation vectors, image-level split; writes dentalcalib_net_models_v2_mixed/
try:
    from .paths import project_path
except ImportError:
    from paths import project_path

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class DentalCalibNet(nn.Module):
    def __init__(self, input_dim=8):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.dropout = nn.Dropout(p=0.2)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def load_vectors(path):
    with open(path) as f:
        data = json.load(f)
    X = np.array([d["input_vector"] for d in data], dtype=np.float32)
    y = np.array([d["label"] for d in data], dtype=np.float32)
    groups = np.array([d["image_filename"] for d in data])
    return X, y, groups


def train_v2(X, y, groups, name, epochs=300, patience=15,
             batch_size=512, lr=1e-3, weight_decay=1e-4, seed=42):
    torch.manual_seed(seed)

    # v2 change 1: split by IMAGE, so no image appears in both parts
    imgs = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(imgs)
    # 20% of the images are held out for early stopping
    val_imgs = set(imgs[: int(len(imgs) * 0.2)])
    is_val = np.array([g in val_imgs for g in groups])
    tr, va = ~is_val, is_val

    # normalize quality features (cols 5-7) using TRAIN statistics only
    mean = X[tr][:, 5:8].mean(axis=0)
    std = X[tr][:, 5:8].std(axis=0)
    std[std == 0] = 1.0
    Xn = X.copy()
    Xn[:, 5:8] = (Xn[:, 5:8] - mean) / std

    Xt, yt = torch.tensor(Xn[tr]), torch.tensor(y[tr]).unsqueeze(1)
    Xv, yv = torch.tensor(Xn[va]), torch.tensor(y[va]).unsqueeze(1)

    model = DentalCalibNet(input_dim=X.shape[1])
    # v2 change 3: weight decay
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # v2 change 2: UNWEIGHTED loss
    crit = nn.BCEWithLogitsLoss()

    best, wait, best_state = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = crit(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vl = crit(model(Xv), yv).item()

        if vl < best:
            best, wait = vl, 0
            best_state = copy.deepcopy(model.state_dict())  # real copy
        else:
            wait += 1

        if epoch % 10 == 0 or wait >= patience:
            print(f"  [{name}] epoch {epoch}: val_loss={vl:.4f} (best={best:.4f})")
        if wait >= patience:
            print(f"  [{name}] early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    n_tr, n_va = len(set(groups[tr])), len(set(groups[va]))
    print(f"  [{name}] train images={n_tr}, val images={n_va}")
    return model, mean, std, best


if __name__ == "__main__":
    VEC = project_path("stage4_outputs", "training_vectors_v2")
    OUT = project_path("stage4_outputs", "dentalcalib_net_models_v2_mixed")
    Path(OUT).mkdir(parents=True, exist_ok=True)

    for name in ("yolov8", "rtdetr"):
        print(f"\n=== Training DentalCalib-Net v2 (mixed) for {name} ===")
        X, y, g = load_vectors(f"{VEC}/{name}_val_all_vectors.json")
        print(f"  {len(X)} vectors, {y.sum():.0f} positive ({100*y.mean():.1f}%)")
        model, mean, std, best = train_v2(X, y, g, name)
        torch.save({
            "model_state_dict": model.state_dict(),
            "feature_mean": mean,
            "feature_std": std,
            "best_val_loss": best,
        }, f"{OUT}/dentalcalib_net_{name}.pt")
        print(f"  Saved -> {OUT}/dentalcalib_net_{name}.pt")
    print("\nDone.")