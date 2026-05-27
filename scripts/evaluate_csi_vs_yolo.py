#!/usr/bin/env python3
"""
Evaluate how well CSI tracks YOLO person position (center_x, center_y).

Metrics: MAE, RMSE, Pearson r (per axis and 2D error).
Splits: random (leaky), time-block, session (walk↔mixed).

Outputs plots to data/test_data_15/
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT_DIR = os.path.join(ROOT, "data", "test_data_15")
WALKING = os.path.join(OUT_DIR, "merged_test_15min_walking.csv")
MIXED = os.path.join(OUT_DIR, "merged_test_15min_mixed_movement.csv")
FS = 88.0


def hampel_filter(data, window_size=5, threshold=3):
    filtered = data.copy()
    n = len(data)
    for i in range(window_size, n - window_size):
        window = data[i - window_size:i + window_size + 1]
        median = np.median(window)
        mad = np.median(np.abs(window - median))
        if mad == 0:
            continue
        if np.abs(data[i] - median) > threshold * mad:
            filtered[i] = median
    return filtered


def butter_lowpass(data, cutoff=2.0, fs=FS, order=4):
    nyq = 0.5 * fs
    norm = cutoff / nyq
    if norm >= 1.0 or len(data) <= 3 * order:
        return data
    b, a = butter(order, norm, btype="low")
    return filtfilt(b, a, data)


def remove_static(data, window_size=None):
    if window_size is None:
        window_size = int(5.5 * FS)
    window_size = min(window_size, max(3, len(data) // 4))
    if len(data) < window_size:
        return data - np.mean(data)
    kernel = np.ones(window_size) / window_size
    return data - np.convolve(data, kernel, mode="same")


def filter_csi_matrix(csi):
    out = np.zeros_like(csi)
    ws = min(int(5.5 * FS), max(50, len(csi) // 20))
    for j in range(csi.shape[1]):
        x = csi[:, j].copy()
        x = hampel_filter(x)
        x = butter_lowpass(x)
        x = remove_static(x, window_size=ws)
        out[:, j] = x
    return out


def load_merged(path):
    with open(path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    sub_cols = [i for i, h in enumerate(header) if h.startswith("sub_")]
    ts_col = header.index("timestamp")
    cx_col = header.index("center_x")
    cy_col = header.index("center_y")
    present_col = header.index("person_present")
    n = len(rows)
    ts = np.zeros(n)
    cx = np.zeros(n)
    cy = np.zeros(n)
    present = np.zeros(n, dtype=int)
    csi = np.zeros((n, len(sub_cols)))
    for i, row in enumerate(rows):
        ts[i] = float(row[ts_col])
        cx[i] = float(row[cx_col])
        cy[i] = float(row[cy_col])
        present[i] = int(row[present_col])
        for j, ci in enumerate(sub_cols):
            csi[i, j] = float(row[ci])
    return ts, cx, cy, present, csi


def prepare(path):
    ts, cx, cy, present, csi = load_merged(path)
    mask = present == 1
    ts, cx, cy, csi = ts[mask], cx[mask], cy[mask], csi[mask]
    csi = filter_csi_matrix(csi)
    order = np.argsort(ts)
    t_rel = ts[order] - ts[order][0]
    return t_rel, cx[order], cy[order], csi[order]


def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(y_true, y_pred, multioutput="raw_values"))
    err2d = np.sqrt((y_true[:, 0] - y_pred[:, 0]) ** 2 + (y_true[:, 1] - y_pred[:, 1]) ** 2)
    r_x = np.corrcoef(y_true[:, 0], y_pred[:, 0])[0, 1]
    r_y = np.corrcoef(y_true[:, 1], y_pred[:, 1])[0, 1]
    return {
        "mae_x": mae[0], "mae_y": mae[1],
        "rmse_x": rmse[0], "rmse_y": rmse[1],
        "mae_2d": np.mean(err2d), "rmse_2d": np.sqrt(np.mean(err2d ** 2)),
        "r_x": r_x, "r_y": r_y,
        "err2d": err2d,
    }


def eval_regression(name, X_train, y_train, X_test, y_test, t_test, tag):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Train: {len(y_train)}  Test: {len(y_test)}")

    reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    m = metrics(y_test, pred)

    print(f"  MAE  center_x: {m['mae_x']:.4f}  center_y: {m['mae_y']:.4f}  (0–1 scale)")
    print(f"  RMSE center_x: {m['rmse_x']:.4f}  center_y: {m['rmse_y']:.4f}")
    print(f"  2D position error: MAE={m['mae_2d']:.4f}  RMSE={m['rmse_2d']:.4f}")
    print(f"  Pearson r: center_x={m['r_x']:.3f}  center_y={m['r_y']:.3f}")

    # Trajectory plot (subset if huge)
    n_plot = min(3000, len(t_test))
    idx = np.linspace(0, len(t_test) - 1, n_plot, dtype=int)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"CSI → YOLO tracking — {name}", fontsize=13)

    axes[0].plot(t_test[idx], y_test[idx, 0], "b-", linewidth=0.6, alpha=0.8, label="YOLO center_x")
    axes[0].plot(t_test[idx], pred[idx, 0], "r-", linewidth=0.6, alpha=0.8, label="CSI pred center_x")
    axes[0].set_ylabel("center_x")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_test[idx], y_test[idx, 1], "b-", linewidth=0.6, alpha=0.8, label="YOLO center_y")
    axes[1].plot(t_test[idx], pred[idx, 1], "r-", linewidth=0.6, alpha=0.8, label="CSI pred center_y")
    axes[1].set_ylabel("center_y")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_test[idx], m["err2d"][idx], "k-", linewidth=0.4, alpha=0.7)
    axes[2].axhline(m["mae_2d"], color="r", linestyle="--", label=f"mean 2D err={m['mae_2d']:.3f}")
    axes[2].set_ylabel("2D error")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    p1 = os.path.join(OUT_DIR, f"track_timeseries_{tag}.png")
    plt.savefig(p1, dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test[:, 0], pred[:, 0], s=2, alpha=0.15)
    axes[0].plot([0, 1], [0, 1], "r--", linewidth=1)
    axes[0].set_xlabel("YOLO center_x")
    axes[0].set_ylabel("CSI pred center_x")
    axes[0].set_title(f"center_x  r={m['r_x']:.3f}  MAE={m['mae_x']:.3f}")
    axes[0].set_xlim(-0.05, 1.05)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_test[:, 1], pred[:, 1], s=2, alpha=0.15)
    axes[1].plot([0, 1], [0, 1], "r--", linewidth=1)
    axes[1].set_xlabel("YOLO center_y")
    axes[1].set_ylabel("CSI pred center_y")
    axes[1].set_title(f"center_y  r={m['r_y']:.3f}  MAE={m['mae_y']:.3f}")
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    p2 = os.path.join(OUT_DIR, f"track_scatter_{tag}.png")
    plt.savefig(p2, dpi=150)
    plt.close()

    # 2D path in image coordinates
    fig, ax = plt.subplots(figsize=(7, 7))
    step = max(1, len(y_test) // 2000)
    ax.plot(y_test[::step, 0], y_test[::step, 1], "b-", linewidth=0.5, alpha=0.5, label="YOLO path")
    ax.plot(pred[::step, 0], pred[::step, 1], "r-", linewidth=0.5, alpha=0.5, label="CSI pred path")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("center_x (normalized)")
    ax.set_ylabel("center_y (normalized)")
    ax.set_title(f"2D path — MAE={m['mae_2d']:.3f}")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p3 = os.path.join(OUT_DIR, f"track_path2d_{tag}.png")
    plt.savefig(p3, dpi=150)
    plt.close()

    print(f"  Saved track_timeseries_{tag}.png")
    print(f"  Saved track_scatter_{tag}.png")
    print(f"  Saved track_path2d_{tag}.png")
    return m


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_w, cx_w, cy_w, X_w = prepare(WALKING)
    t_m, cx_m, cy_m, X_m = prepare(MIXED)
    y_w = np.column_stack([cx_w, cy_w])
    y_m = np.column_stack([cx_m, cy_m])

    summary = []

    X_tr, X_te, y_tr, y_te, t_tr, t_te = train_test_split(
        X_w, y_w, t_w, test_size=0.2, random_state=42
    )
    m = eval_regression("Random 80/20 (walking, LEAKY)", X_tr, y_tr, X_te, y_te, t_te, "random_leaky")
    summary.append(("Random leaky", m))

    cut = int(0.8 * len(y_w))
    m = eval_regression(
        "Time-block 80/20 (walking)",
        X_w[:cut], y_w[:cut], X_w[cut:], y_w[cut:], t_w[cut:],
        "timeblock_walking",
    )
    summary.append(("Time-block", m))

    m = eval_regression(
        "Train WALKING → test MIXED",
        X_w, y_w, X_m, y_m, t_m,
        "walk_to_mixed",
    )
    summary.append(("Walk→Mixed", m))

    m = eval_regression(
        "Train MIXED → test WALKING",
        X_m, y_m, X_w, y_w, t_w,
        "mixed_to_walk",
    )
    summary.append(("Mixed→Walk", m))

    print(f"\n{'='*60}")
    print("  SUMMARY — CSI tracking vs YOLO (lower error = follows box better)")
    print(f"{'='*60}")
    print(f"  {'Split':<22} {'MAE x':>8} {'MAE y':>8} {'MAE 2D':>8} {'r_x':>7} {'r_y':>7}")
    for name, m in summary:
        print(f"  {name:<22} {m['mae_x']:>8.4f} {m['mae_y']:>8.4f} {m['mae_2d']:>8.4f} {m['r_x']:>7.3f} {m['r_y']:>7.3f}")
    print(f"\n  Note: center_x/y are 0–1 (fraction of frame). MAE 0.10 ≈ 10% of frame width.")
    print(f"  Plots: {OUT_DIR}/track_*.png")


if __name__ == "__main__":
    main()
