#!/usr/bin/env python3
"""
Build windowed dataset from merged CSI CSVs for CNN training.

Inputs:
    data/processed/merged_test_15min_walking.csv
    data/processed/merged_test_15min_mixed_movement.csv

Outputs:
    data/processed/X_walking.npy    shape (N, 30, 185)
    data/processed/y_walking.npy    shape (N, 3)  [cx, cy, conf]
    data/processed/ts_walking.npy   shape (N,)    unix timestamp of middle packet
    data/processed/X_mixed.npy
    data/processed/y_mixed.npy
    data/processed/ts_mixed.npy
    data/processed/X_combined.npy
    data/processed/y_combined.npy
    data/processed/ts_combined.npy

Usage:
    python3 scripts/build_dataset.py
"""

import os
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import butter, filtfilt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROC_DIR = os.path.join(ROOT, "data", "processed")
WALKING_CSV = os.path.join(PROC_DIR, "merged_test_15min_walking.csv")
MIXED_CSV = os.path.join(PROC_DIR, "merged_test_15min_mixed_movement.csv")
N_SUB = 185
FS = 88.0
MAX_GAP_S = 0.1
WINDOW = 30
STRIDE = 1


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
    try:
        return filtfilt(b, a, data)
    except Exception:
        return data


def remove_static(data, window_size=None):
    if window_size is None:
        window_size = min(int(5.5 * FS), max(50, len(data) // 20))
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
    valid = []
    for i, row in enumerate(rows):
        if row[cx_col] == '' or row[cy_col] == '':
            continue
        ts[i] = float(row[ts_col])
        cx[i] = float(row[cx_col])
        cy[i] = float(row[cy_col])
        present[i] = int(row[present_col])
        for j, ci in enumerate(sub_cols):
            csi[i, j] = float(row[ci])
        valid.append(i)
    valid = np.array(valid)
    ts, cx, cy, present, csi = ts[valid], cx[valid], cy[valid], present[valid], csi[valid]
    order = np.argsort(ts)
    return ts[order], cx[order], cy[order], present[order], csi[order]


def build_windows(ts, cx, cy, present, csi_filtered):
    X, y, t_mid = [], [], []
    n = len(ts)
    mid = WINDOW // 2
    i = 0
    while i + WINDOW <= n:
        gaps = np.diff(ts[i:i + WINDOW])
        if np.max(gaps) > MAX_GAP_S:
            i += STRIDE
            continue
        w = csi_filtered[i:i + WINDOW].copy()
        w = (w - w.mean(axis=0)) / (w.std(axis=0) + 1e-8)
        X.append(w)
        y.append([cx[i + mid], cy[i + mid], float(present[i + mid])])
        t_mid.append(ts[i + mid])
        i += STRIDE
    return (np.array(X, dtype=np.float16),
            np.array(y, dtype=np.float32),
            np.array(t_mid, dtype=np.float64))


def process_session(path, name):
    print(f"\nLoading {name}...")
    ts, cx, cy, present, csi = load_merged(path)
    print(f"  {len(ts)} packets loaded")
    print(f"  Filtering CSI matrix {csi.shape}...")
    csi_filt = filter_csi_matrix(csi)
    print(f"  Building windows (size={WINDOW}, stride={STRIDE})...")
    X, y, t_mid = build_windows(ts, cx, cy, present, csi_filt)
    ratio = float(np.mean(y[:, 2])) if len(y) > 0 else 0.0
    print(f"  Windows: {len(X)}  X={X.shape}  y={y.shape}  person_present ratio: {ratio:.3f}")
    return X, y, t_mid


def main():
    os.makedirs(PROC_DIR, exist_ok=True)

    for path, name in [(WALKING_CSV, "walking"), (MIXED_CSV, "mixed")]:
        if not os.path.exists(path):
            print(f"Error: {path} not found — run sync_data.py first")
            return

    X_w, y_w, t_w = process_session(WALKING_CSV, "walking")
    X_m, y_m, t_m = process_session(MIXED_CSV, "mixed")

    np.save(os.path.join(PROC_DIR, "X_walking.npy"), X_w)
    np.save(os.path.join(PROC_DIR, "y_walking.npy"), y_w)
    np.save(os.path.join(PROC_DIR, "ts_walking.npy"), t_w)
    np.save(os.path.join(PROC_DIR, "X_mixed.npy"), X_m)
    np.save(os.path.join(PROC_DIR, "y_mixed.npy"), y_m)
    np.save(os.path.join(PROC_DIR, "ts_mixed.npy"), t_m)
    print(f"\n  Saved X_walking {X_w.shape}, y_walking {y_w.shape}")
    print(f"  Saved X_mixed   {X_m.shape}, y_mixed   {y_m.shape}")

    X_comb = np.concatenate([X_w, X_m], axis=0)
    y_comb = np.concatenate([y_w, y_m], axis=0)
    t_comb = np.concatenate([t_w, t_m], axis=0)
    np.save(os.path.join(PROC_DIR, "X_combined.npy"), X_comb)
    np.save(os.path.join(PROC_DIR, "y_combined.npy"), y_comb)
    np.save(os.path.join(PROC_DIR, "ts_combined.npy"), t_comb)
    print(f"  Saved X_combined {X_comb.shape}, y_combined {y_comb.shape}")
    print(f"  Combined person_present ratio: {np.mean(y_comb[:, 2]):.3f}")
    print(f"\nDone. Files in {PROC_DIR}/")


if __name__ == "__main__":
    main()
