#!/usr/bin/env python3
"""
Test data analysis — 5 questions answered in plots + console output.
Run: python3 scripts/analyze_test_data.py
Outputs PNGs to data/plots/
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

SESSIONS = {
    "empty":   "test_5min_empty_room",
    "walking": "test_5min_walking",
    "mixed":   "test_5min_mixed_movement",
}

TARGET_SUB = 50


def load_csi(session_id):
    path = os.path.join(DATA_DIR, f"csi_raw_{session_id}.csv")
    with open(path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    sub_cols = [i for i, h in enumerate(header) if h.startswith("sub_")]
    n = len(rows)
    ts = np.array([float(r[0]) for r in rows])
    rssi = np.array([int(r[3]) for r in rows])
    data = np.zeros((n, len(sub_cols)))
    for i, row in enumerate(rows):
        for j, ci in enumerate(sub_cols):
            data[i, j] = float(row[ci])
    return ts, rssi, data


def load_cam_timestamps(session_id):
    path = os.path.join(DATA_DIR, f"video_timestamps_{session_id}.txt")
    ts = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            ts.append(float(parts[1]))
    return np.array(ts)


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


def butter_lowpass(data, cutoff=2.0, fs=9.0, order=4):
    nyq = 0.5 * fs
    norm = cutoff / nyq
    if norm >= 1.0 or len(data) <= 3 * order:
        return data
    b, a = butter(order, norm, btype="low")
    return filtfilt(b, a, data)


def remove_static(data, window_size=50):
    if len(data) < window_size:
        return data - np.mean(data)
    kernel = np.ones(window_size) / window_size
    static = np.convolve(data, kernel, mode="same")
    return data - static


# ── Q1: Raw subcarrier 50 across all sessions ────────────────────────

print("Q1 — Raw CSI subcarrier 50 comparison...")

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False)
for ax, (label, sid) in zip(axes, SESSIONS.items()):
    ts, _, data = load_csi(sid)
    t_rel = ts - ts[0]
    sub = data[:, TARGET_SUB - 1]
    ax.plot(t_rel, sub, linewidth=0.4, alpha=0.8)
    ax.set_ylabel("Amplitude")
    ax.set_title(f"{label} — subcarrier {TARGET_SUB}  (mean={np.mean(sub):.1f}, std={np.std(sub):.1f})")
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "q1_raw_subcarrier50.png"), dpi=150)
plt.close()
print(f"  Saved q1_raw_subcarrier50.png")


# ── Q2: Packet rate consistency ───────────────────────────────────────

print("Q2 — Packet rate consistency...")

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False)
for ax, (label, sid) in zip(axes, SESSIONS.items()):
    ts, _, _ = load_csi(sid)
    t_rel = ts - ts[0]
    gaps = np.diff(ts)

    window = 10
    rate = []
    rate_t = []
    for i in range(0, len(ts) - window):
        dt = ts[i + window] - ts[i]
        if dt > 0:
            rate.append(window / dt)
            rate_t.append(t_rel[i])

    ax.plot(rate_t, rate, linewidth=0.5, alpha=0.8)
    ax.axhline(y=np.mean(rate), color="r", linestyle="--", linewidth=1, label=f"mean={np.mean(rate):.1f} Hz")
    ax.set_ylabel("Packets/sec")
    ax.set_title(f"{label} — gap stats: mean={np.mean(gaps)*1000:.0f}ms, max={np.max(gaps)*1000:.0f}ms, std={np.std(gaps)*1000:.0f}ms")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "q2_packet_rate.png"), dpi=150)
plt.close()
print(f"  Saved q2_packet_rate.png")

for label, sid in SESSIONS.items():
    ts, _, _ = load_csi(sid)
    gaps = np.diff(ts)
    big_gaps = np.sum(gaps > 0.5)
    print(f"  {label}: mean gap={np.mean(gaps)*1000:.0f}ms, max gap={np.max(gaps)*1000:.0f}ms, gaps>500ms={big_gaps}")


# ── Q3: Filtering pipeline before/after ──────────────────────────────

print("Q3 — Filtering pipeline (walking session)...")

ts_w, _, data_w = load_csi(SESSIONS["walking"])
t_rel_w = ts_w - ts_w[0]

raw_sub = data_w[:, TARGET_SUB - 1].copy()
step1 = hampel_filter(raw_sub)
step2 = butter_lowpass(step1, cutoff=2.0, fs=9.0)
step3 = remove_static(step2, window_size=50)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
axes[0].plot(t_rel_w, raw_sub, linewidth=0.4)
axes[0].set_title(f"Raw — subcarrier {TARGET_SUB}")
axes[0].set_ylabel("Amplitude")

axes[1].plot(t_rel_w, step1, linewidth=0.4, color="orange")
axes[1].set_title("After Hampel filter (outlier removal)")
axes[1].set_ylabel("Amplitude")

axes[2].plot(t_rel_w, step2, linewidth=0.5, color="green")
axes[2].set_title("After Butterworth LP 2Hz (smoothing)")
axes[2].set_ylabel("Amplitude")

axes[3].plot(t_rel_w, step3, linewidth=0.5, color="red")
axes[3].set_title("After static removal (dynamic component only)")
axes[3].set_ylabel("Δ Amplitude")

for ax in axes:
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "q3_filtering_pipeline.png"), dpi=150)
plt.close()
print(f"  Saved q3_filtering_pipeline.png")


# ── Q4: Camera sync check ────────────────────────────────────────────

print("Q4 — Camera sync (walking session)...")

cam_ts = load_cam_timestamps(SESSIONS["walking"])
csi_ts = ts_w

TOLERANCE = 0.100
matched = 0
unmatched = 0
match_deltas = []

for ct in csi_ts:
    idx = np.argmin(np.abs(cam_ts - ct))
    delta = abs(cam_ts[idx] - ct)
    if delta <= TOLERANCE:
        matched += 1
        match_deltas.append(delta * 1000)
    else:
        unmatched += 1

total = matched + unmatched
pct = 100 * matched / total if total > 0 else 0
match_deltas = np.array(match_deltas)

print(f"  CSI packets:   {total}")
print(f"  Camera frames: {len(cam_ts)}")
print(f"  Matched:       {matched} ({pct:.1f}%)")
print(f"  Unmatched:     {unmatched}")
if len(match_deltas) > 0:
    print(f"  Match Δt:      mean={np.mean(match_deltas):.1f}ms, max={np.max(match_deltas):.1f}ms, median={np.median(match_deltas):.1f}ms")

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(match_deltas, bins=50, edgecolor="black", alpha=0.7)
ax.set_xlabel("Time delta CSI↔Camera (ms)")
ax.set_ylabel("Count")
ax.set_title(f"Camera sync — {matched}/{total} matched ({pct:.1f}%) within {TOLERANCE*1000:.0f}ms tolerance")
ax.axvline(x=np.mean(match_deltas), color="r", linestyle="--", label=f"mean={np.mean(match_deltas):.1f}ms")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "q4_camera_sync.png"), dpi=150)
plt.close()
print(f"  Saved q4_camera_sync.png")


# ── Q5: Per-subcarrier variance ──────────────────────────────────────

print("Q5 — Subcarrier variance (walking session)...")

var_per_sub = np.var(data_w, axis=0)
THRESHOLD = 0.1
useful = np.sum(var_per_sub > THRESHOLD)

fig, ax = plt.subplots(figsize=(14, 5))
colors = ["green" if v > THRESHOLD else "gray" for v in var_per_sub]
ax.bar(range(1, len(var_per_sub) + 1), var_per_sub, color=colors, width=1.0, edgecolor="none")
ax.axhline(y=THRESHOLD, color="red", linestyle="--", linewidth=1, label=f"threshold={THRESHOLD}")
ax.set_xlabel("Subcarrier index")
ax.set_ylabel("Variance")
ax.set_title(f"Walking session — {useful}/{len(var_per_sub)} subcarriers above threshold ({100*useful/len(var_per_sub):.0f}%)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "q5_subcarrier_variance.png"), dpi=150)
plt.close()
print(f"  Saved q5_subcarrier_variance.png")
print(f"  Useful subcarriers: {useful}/{len(var_per_sub)} (variance > {THRESHOLD})")

top10 = np.argsort(var_per_sub)[-10:][::-1]
print(f"  Top 10 by variance: {['SC'+str(i+1)+f'({var_per_sub[i]:.1f})' for i in top10]}")

print(f"\nAll plots saved to: {PLOT_DIR}/")
