#!/usr/bin/env python3
"""
Train a 1D CNN on windowed CSI data to predict person position (cx, cy, conf).

Inputs:
    data/processed/X_walking.npy, y_walking.npy
    data/processed/X_mixed.npy,   y_mixed.npy

Outputs:
    data/models/csi_detector.pt   (best model from honest split)

Splits evaluated:
  1. Random 80/20 on combined         — leaky baseline only
  2. Time-block 80/20 on walking      — honest within-session estimate
  3. All mixed + 80% walking → test last 20% walking  — cross-time honest (saved)

Usage:
    python3 scripts/train_detector.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROC_DIR = os.path.join(ROOT, "data", "processed")
MODEL_DIR = os.path.join(ROOT, "data", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "csi_detector.pt")

LR = 1e-3
BATCH = 64
EPOCHS = 50
PATIENCE = 10
WINDOW = 30


class CsiDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(WINDOW, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.conv(x)           # (batch, 128, L)
        x = x.permute(0, 2, 1)    # (batch, L, 128)
        _, (h, _) = self.lstm(x)  # h: (1, batch, 128)
        return self.head(h.squeeze(0))


def loss_fn(pred, target):
    pred_conf = pred[:, 2]
    true_conf = target[:, 2]
    conf_loss = nn.functional.binary_cross_entropy(pred_conf, true_conf)
    mask = true_conf > 0.5
    if mask.sum() > 0:
        pos_loss = (
            2.0 * nn.functional.mse_loss(pred[mask, 0], target[mask, 0]) +
            1.0 * nn.functional.mse_loss(pred[mask, 1], target[mask, 1])
        )
    else:
        pos_loss = torch.tensor(0.0, device=pred.device)
    return conf_loss + 5.0 * pos_loss


def make_loaders(X, y, train_idx, test_idx):
    X_t = torch.tensor(X, dtype=torch.float16)  # keep float16 in RAM
    y_t = torch.tensor(y, dtype=torch.float32)
    tr = TensorDataset(X_t[train_idx], y_t[train_idx])
    te = TensorDataset(X_t[test_idx], y_t[test_idx])
    return (DataLoader(tr, batch_size=BATCH, shuffle=True),
            DataLoader(te, batch_size=BATCH))


def train_eval(X, y, train_idx, test_idx, device, save_path=None):
    model = CsiDetector().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    tr_loader, te_loader = make_loaders(X, y, train_idx, test_idx)

    best_val = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device).float(), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in te_loader:
                xb, yb = xb.to(device).float(), yb.to(device)
                val_loss += loss_fn(model(xb), yb).item() * len(xb)
        val_loss /= len(test_idx)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  Early stop at epoch {epoch}")
                break

        if epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  val_loss={val_loss:.4f}")

    model.load_state_dict(best_state)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"  Saved model to {save_path}")

    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            all_pred.append(model(xb.to(device).float()).cpu())
            all_true.append(yb)
    pred = torch.cat(all_pred).numpy()
    true = torch.cat(all_true).numpy()

    mask = true[:, 2] > 0.5
    mae_cx = float(np.mean(np.abs(pred[mask, 0] - true[mask, 0]))) if mask.sum() > 0 else float("nan")
    mae_cy = float(np.mean(np.abs(pred[mask, 1] - true[mask, 1]))) if mask.sum() > 0 else float("nan")
    det_acc = float(np.mean((pred[:, 2] > 0.5) == (true[:, 2] > 0.5)))
    return mae_cx, mae_cy, det_acc


def run_split(label, X, y, train_idx, test_idx, device, save_path=None):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Train: {len(train_idx)}  Test: {len(test_idx)}")
    return train_eval(X, y, train_idx, test_idx, device, save_path=save_path)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    X_w = np.load(os.path.join(PROC_DIR, "X_walking.npy"))
    y_w = np.load(os.path.join(PROC_DIR, "y_walking.npy"))
    X_m = np.load(os.path.join(PROC_DIR, "X_mixed.npy"))
    y_m = np.load(os.path.join(PROC_DIR, "y_mixed.npy"))

    n_w = len(X_w)
    n_m = len(X_m)
    cut_w = int(0.8 * n_w)

    # Combined array used for split 1 and 2
    X_c = np.concatenate([X_w, X_m], axis=0)
    y_c = np.concatenate([y_w, y_m], axis=0)
    n_c = len(X_c)
    rng = np.random.default_rng(42)

    # Split 1: random 80/20 on combined (leaky)
    idx = rng.permutation(n_c)
    cut_c = int(0.8 * n_c)
    r_mae_cx, r_mae_cy, r_acc = run_split(
        "Random 80/20 on combined (LEAKY baseline)",
        X_c, y_c, idx[:cut_c], idx[cut_c:], device,
    )

    # Split 2: time-block 80/20 on walking only
    tb_mae_cx, tb_mae_cy, tb_acc = run_split(
        "Time-block 80/20 on walking (honest within-session)",
        X_w, y_w, np.arange(cut_w), np.arange(cut_w, n_w), device,
    )

    # Split 3: all mixed + first 80% walking → test last 20% walking (saved)
    X_train3 = np.concatenate([X_m, X_w[:cut_w]], axis=0)
    y_train3 = np.concatenate([y_m, y_w[:cut_w]], axis=0)
    X_all3 = np.concatenate([X_train3, X_w[cut_w:]], axis=0)
    y_all3 = np.concatenate([y_train3, y_w[cut_w:]], axis=0)
    tr_idx3 = np.arange(len(X_train3))
    te_idx3 = np.arange(len(X_train3), len(X_all3))
    cs_mae_cx, cs_mae_cy, cs_acc = run_split(
        "All mixed + 80% walking → test last 20% walking (saved)",
        X_all3, y_all3, tr_idx3, te_idx3, device,
        save_path=MODEL_PATH,
    )

    w = 62
    print(f"\n{'─'*w}")
    print(f"  SUMMARY")
    print(f"{'─'*w}")
    print(f"  {'Split':<30} {'MAE cx':>8} {'MAE cy':>8} {'Det acc':>9}")
    print(f"  {'Random (leaky)':<30} {r_mae_cx:>8.3f} {r_mae_cy:>8.3f} {r_acc*100:>8.1f}%"
          f"   ← inflated, not trustworthy")
    print(f"  {'Time-block walking':<30} {tb_mae_cx:>8.3f} {tb_mae_cy:>8.3f} {tb_acc*100:>8.1f}%"
          f"   ← honest estimate")
    print(f"  {'Mixed+Walk → Walk test':<30} {cs_mae_cx:>8.3f} {cs_mae_cy:>8.3f} {cs_acc*100:>8.1f}%"
          f"   ← best split, model saved")
    print(f"\n  Honest performance = Mixed+Walk→Walk split")
    print(f"\n  How to read MAE (values are fraction of frame width/height):")
    print(f"    < 0.10  excellent — box is very close to true position")
    print(f"    0.10–0.15  good — acceptable for a 1-antenna system")
    print(f"    0.15–0.25  moderate — tracks direction but not precise")
    print(f"    > 0.25  poor — model is struggling, check data quality")
    print(f"\n  Known limitation: 1 TX/RX antenna pair gives less spatial")
    print(f"  information than multi-antenna setups. cx tracking is")
    print(f"  typically more reliable than cy on this hardware.")
    print(f"{'─'*w}")


if __name__ == "__main__":
    main()
