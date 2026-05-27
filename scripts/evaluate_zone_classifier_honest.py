#!/usr/bin/env python3
"""
Honest zone-classifier evaluation (left/center/right from center_x).

Splits:
  1. Random 80/20 stratified (leaky baseline — for comparison)
  2. Time-block: first 80% of session timeline train, last 20% test
  3. Session: train walking → test mixed

Outputs confusion-matrix PNGs to data/test_data_15/
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT_DIR = os.path.join(ROOT, "data", "test_data_15")
WALKING = os.path.join(OUT_DIR, "merged_test_15min_walking.csv")
MIXED = os.path.join(OUT_DIR, "merged_test_15min_mixed_movement.csv")
FS = 88.0
ZONE_EDGES = [0.33, 0.66]
LABELS = ["left", "center", "right"]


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
    present_col = header.index("person_present")
    n = len(rows)
    ts = np.zeros(n)
    cx = np.zeros(n)
    present = np.zeros(n, dtype=int)
    csi = np.zeros((n, len(sub_cols)))
    for i, row in enumerate(rows):
        ts[i] = float(row[ts_col])
        cx[i] = float(row[cx_col])
        present[i] = int(row[present_col])
        for j, ci in enumerate(sub_cols):
            csi[i, j] = float(row[ci])
    return ts, cx, present, csi


def prepare_session(path):
    ts, cx, present, csi = load_merged(path)
    mask = present == 1
    ts = ts[mask]
    cx = cx[mask]
    csi = filter_csi_matrix(csi[mask])
    zones = np.digitize(cx, ZONE_EDGES)
    order = np.argsort(ts)
    return ts[order], cx[order], csi[order], zones[order]


def majority_baseline(y_train, y_test):
    counts = np.bincount(y_train, minlength=3)
    maj = int(np.argmax(counts))
    return accuracy_score(y_test, np.full_like(y_test, maj))


def plot_cm(cm, title, out_name):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, out_name)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {out_name}")


def eval_split(name, X_train, y_train, X_test, y_test, out_name):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Train: {len(y_train)}  Test: {len(y_test)}")
    print(f"  Train zones: left={np.sum(y_train==0)} center={np.sum(y_train==1)} right={np.sum(y_train==2)}")
    print(f"  Test zones:  left={np.sum(y_test==0)} center={np.sum(y_test==1)} right={np.sum(y_test==2)}")

    base = majority_baseline(y_train, y_test)
    print(f"  Majority-class baseline: {base*100:.1f}%")

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    print(f"  Accuracy: {acc*100:.1f}%")
    print(classification_report(y_test, y_pred, target_names=LABELS, zero_division=0))
    plot_cm(cm, f"{name} — acc={acc*100:.1f}%", out_name)
    return acc, base


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(WALKING) or not os.path.exists(MIXED):
        print("Error: run analyze_15min_data.py first (merged CSVs missing)")
        return

    ts_w, cx_w, X_w, y_w = prepare_session(WALKING)
    ts_m, cx_m, X_m, y_m = prepare_session(MIXED)

    results = []

    # 1) Random stratified (leaky)
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_w, y_w, test_size=0.2, random_state=42, stratify=y_w
    )
    acc, base = eval_split(
        "Random 80/20 stratified (walking, LEAKY)",
        X_tr, y_tr, X_te, y_te,
        "zone_cm_random_leaky.png",
    )
    results.append(("Random (leaky)", acc, base))

    # 2) Time-block on walking
    n = len(y_w)
    cut = int(0.8 * n)
    acc, base = eval_split(
        "Time-block 80/20 (walking: first 80% train, last 20% test)",
        X_w[:cut], y_w[:cut], X_w[cut:], y_w[cut:],
        "zone_cm_timeblock_walking.png",
    )
    results.append(("Time-block walking", acc, base))

    # 3) Session: train walking → test mixed
    acc, base = eval_split(
        "Session split: train WALKING → test MIXED",
        X_w, y_w, X_m, y_m,
        "zone_cm_session_walk_to_mixed.png",
    )
    results.append(("Walk → Mixed", acc, base))

    # 4) Session: train mixed → test walking (extra)
    acc, base = eval_split(
        "Session split: train MIXED → test WALKING",
        X_m, y_m, X_w, y_w,
        "zone_cm_session_mixed_to_walk.png",
    )
    results.append(("Mixed → Walk", acc, base))

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Split':<28} {'Model acc':>10} {'Majority':>10}")
    for name, acc, base in results:
        print(f"  {name:<28} {acc*100:>9.1f}% {base*100:>9.1f}%")
    print(f"\n  Plots in: {OUT_DIR}/")


if __name__ == "__main__":
    main()
