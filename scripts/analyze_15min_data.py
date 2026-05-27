#!/usr/bin/env python3
"""
Full analysis for 15-min CSI sessions — same plots as 5-min test day.
Run after detect_video.py on walking + mixed sessions.

Outputs to data/test_data_15/:
  q1_raw_subcarrier50.png
  q2_packet_rate.png
  q3_filtering_pipeline.png
  q4_camera_sync.png
  q5_subcarrier_variance.png
  merge_quality_<session>.png  (walking + mixed)
  pca_csi_vs_position.png
  zone_classifier_confusion_matrix.png
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW_DIR = os.path.join(ROOT, "data", "raw")
OUT_DIR = os.path.join(ROOT, "data", "test_data_15")
os.makedirs(OUT_DIR, exist_ok=True)

SESSIONS = {
    "empty": "test_15min_empty_room",
    "walking": "test_15min_walking",
    "mixed": "test_15min_mixed_movement",
}
MERGE_SESSIONS = [SESSIONS["walking"], SESSIONS["mixed"]]
TARGET_SUB = 50
FS = 88.0
MAX_TOLERANCE_MS = 50
VAR_THRESHOLD = 0.1


def load_csi(session_id):
    path = os.path.join(RAW_DIR, f"csi_raw_{session_id}.csv")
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
    return ts, rssi, data, [header[c] for c in sub_cols]


def load_cam_timestamps(session_id):
    path = os.path.join(RAW_DIR, f"video_timestamps_{session_id}.txt")
    ts = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ts.append(float(line.split(",")[1]))
    return np.array(ts)


def load_camera_csv(session_id):
    path = os.path.join(RAW_DIR, f"camera_raw_{session_id}.csv")
    with open(path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    ts = np.array([float(r[0]) for r in rows])
    cx = np.array([float(r[7]) for r in rows])
    cy = np.array([float(r[8]) for r in rows])
    conf = np.array([float(r[9]) for r in rows])
    present = np.array([int(r[10]) for r in rows])
    return ts, cx, cy, conf, present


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
    static = np.convolve(data, kernel, mode="same")
    return data - static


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


# ── Q1 ───────────────────────────────────────────────────────────────

print("Q1 — Raw CSI subcarrier 50 comparison...")
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False)
for ax, (label, sid) in zip(axes, SESSIONS.items()):
    ts, _, data, _ = load_csi(sid)
    t_rel = ts - ts[0]
    sub = data[:, TARGET_SUB - 1]
    ax.plot(t_rel, sub, linewidth=0.3, alpha=0.8)
    ax.set_ylabel("Amplitude")
    ax.set_title(f"{label} — subcarrier {TARGET_SUB}  (mean={np.mean(sub):.1f}, std={np.std(sub):.1f})")
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "q1_raw_subcarrier50.png"), dpi=150)
plt.close()
print("  Saved q1_raw_subcarrier50.png")


# ── Q2 ───────────────────────────────────────────────────────────────

print("Q2 — Packet rate consistency...")
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False)
for ax, (label, sid) in zip(axes, SESSIONS.items()):
    ts, _, _, _ = load_csi(sid)
    t_rel = ts - ts[0]
    gaps = np.diff(ts)
    window = 50
    rate, rate_t = [], []
    for i in range(0, len(ts) - window):
        dt = ts[i + window] - ts[i]
        if dt > 0:
            rate.append(window / dt)
            rate_t.append(t_rel[i])
    ax.plot(rate_t, rate, linewidth=0.5, alpha=0.8)
    ax.axhline(y=np.mean(rate), color="r", linestyle="--", linewidth=1, label=f"mean={np.mean(rate):.1f} Hz")
    ax.set_ylabel("Packets/sec")
    ax.set_title(
        f"{label} — gap stats: mean={np.mean(gaps)*1000:.0f}ms, max={np.max(gaps)*1000:.0f}ms, std={np.std(gaps)*1000:.0f}ms"
    )
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    big_gaps = np.sum(gaps > 0.5)
    print(f"  {label}: mean gap={np.mean(gaps)*1000:.0f}ms, max={np.max(gaps)*1000:.0f}ms, gaps>500ms={big_gaps}")
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "q2_packet_rate.png"), dpi=150)
plt.close()
print("  Saved q2_packet_rate.png")


# ── Q3 ───────────────────────────────────────────────────────────────

print("Q3 — Filtering pipeline (walking session)...")
ts_w, _, data_w, _ = load_csi(SESSIONS["walking"])
t_rel_w = ts_w - ts_w[0]
raw_sub = data_w[:, TARGET_SUB - 1].copy()
step1 = hampel_filter(raw_sub)
step2 = butter_lowpass(step1)
step3 = remove_static(step2)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
axes[0].plot(t_rel_w, raw_sub, linewidth=0.3)
axes[0].set_title(f"Raw — subcarrier {TARGET_SUB}")
axes[1].plot(t_rel_w, step1, linewidth=0.3, color="orange")
axes[1].set_title("After Hampel filter")
axes[2].plot(t_rel_w, step2, linewidth=0.4, color="green")
axes[2].set_title(f"After Butterworth LP 2Hz (fs={FS:.0f} Hz)")
axes[3].plot(t_rel_w, step3, linewidth=0.4, color="red")
axes[3].set_title("After static removal (dynamic component)")
for ax in axes:
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "q3_filtering_pipeline.png"), dpi=150)
plt.close()
print("  Saved q3_filtering_pipeline.png")


# ── Q4 ───────────────────────────────────────────────────────────────

print("Q4 — Camera sync (walking session)...")
cam_ts = load_cam_timestamps(SESSIONS["walking"])
TOLERANCE = 0.100
matched = unmatched = 0
match_deltas = []
for ct in ts_w:
    idx = np.argmin(np.abs(cam_ts - ct))
    delta = abs(cam_ts[idx] - ct)
    if delta <= TOLERANCE:
        matched += 1
        match_deltas.append(delta * 1000)
    else:
        unmatched += 1
total = matched + unmatched
pct = 100 * matched / total if total else 0
match_deltas = np.array(match_deltas)
print(f"  CSI packets:   {total}")
print(f"  Camera frames: {len(cam_ts)}")
print(f"  Matched:       {matched} ({pct:.1f}%)")
if len(match_deltas):
    print(f"  Match Δt:      mean={np.mean(match_deltas):.1f}ms, max={np.max(match_deltas):.1f}ms")

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(match_deltas, bins=50, edgecolor="black", alpha=0.7)
ax.set_xlabel("Time delta CSI↔Camera (ms)")
ax.set_ylabel("Count")
ax.set_title(f"Camera sync — {matched}/{total} matched ({pct:.1f}%) within {TOLERANCE*1000:.0f}ms")
if len(match_deltas):
    ax.axvline(x=np.mean(match_deltas), color="r", linestyle="--", label=f"mean={np.mean(match_deltas):.1f}ms")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "q4_camera_sync.png"), dpi=150)
plt.close()
print("  Saved q4_camera_sync.png")


# ── Q5 ───────────────────────────────────────────────────────────────

print("Q5 — Subcarrier variance (walking session)...")
var_per_sub = np.var(data_w, axis=0)
useful = np.sum(var_per_sub > VAR_THRESHOLD)
fig, ax = plt.subplots(figsize=(14, 5))
colors = ["green" if v > VAR_THRESHOLD else "gray" for v in var_per_sub]
ax.bar(range(1, len(var_per_sub) + 1), var_per_sub, color=colors, width=1.0, edgecolor="none")
ax.axhline(y=VAR_THRESHOLD, color="red", linestyle="--", linewidth=1, label=f"threshold={VAR_THRESHOLD}")
ax.set_xlabel("Subcarrier index")
ax.set_ylabel("Variance")
ax.set_title(f"Walking — {useful}/{len(var_per_sub)} subcarriers above threshold ({100*useful/len(var_per_sub):.0f}%)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "q5_subcarrier_variance.png"), dpi=150)
plt.close()
print(f"  Saved q5_subcarrier_variance.png — useful: {useful}/{len(var_per_sub)}")


# ── Merge + merge quality plots ──────────────────────────────────────

def merge_session(session):
    print(f"\nMerge — {session}...")
    csi_ts, rssi, csi_data, sub_names = load_csi(session)
    cam_ts, cx, cy, conf, present = load_camera_csv(session)
    n_csi, n_cam = len(csi_ts), len(cam_ts)

    matched_idx, matched_deltas, unmatched = [], [], 0
    for i, ct in enumerate(csi_ts):
        idx = np.searchsorted(cam_ts, ct)
        best_idx, best_dt = None, float("inf")
        for candidate in [idx - 1, idx]:
            if 0 <= candidate < n_cam:
                dt = abs(cam_ts[candidate] - ct)
                if dt < best_dt:
                    best_dt, best_idx = dt, candidate
        if best_idx is not None and best_dt * 1000 <= MAX_TOLERANCE_MS:
            matched_idx.append((i, best_idx, best_dt))
            matched_deltas.append(best_dt * 1000)
        else:
            unmatched += 1

    n_matched = len(matched_idx)
    deltas = np.array(matched_deltas)
    pct = 100 * n_matched / n_csi
    print(f"  Matched: {n_matched}/{n_csi} ({pct:.1f}%), mean Δt={np.mean(deltas):.2f}ms")

    out_path = os.path.join(OUT_DIR, f"merged_{session}.csv")
    header = ["timestamp", "session_id", "packet_id", "rssi"] + sub_names
    header += ["center_x", "center_y", "confidence", "person_present", "sync_delta_ms"]
    pkt_ids = []
    sess_ids = []
    with open(os.path.join(RAW_DIR, f"csi_raw_{session}.csv"), "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            sess_ids.append(row[1])
            pkt_ids.append(row[2])

    with open(out_path, "w") as f:
        f.write(",".join(header) + "\n")
        for csi_i, cam_i, dt in matched_idx:
            row = [f"{csi_ts[csi_i]:.3f}", sess_ids[csi_i], pkt_ids[csi_i], str(rssi[csi_i])]
            row += [f"{v:.2f}" for v in csi_data[csi_i]]
            row += [f"{cx[cam_i]:.4f}", f"{cy[cam_i]:.4f}", f"{conf[cam_i]:.3f}",
                    str(present[cam_i]), f"{dt*1000:.2f}"]
            f.write(",".join(row) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Merge quality — {session}", fontsize=14)
    axes[0, 0].hist(deltas, bins=50, edgecolor="black", alpha=0.7)
    axes[0, 0].axvline(x=np.mean(deltas), color="r", linestyle="--", label=f"mean={np.mean(deltas):.1f}ms")
    axes[0, 0].set_xlabel("Sync Δt (ms)")
    axes[0, 0].set_title(f"Timestamp sync: {n_matched}/{n_csi} ({pct:.1f}%)")
    axes[0, 0].legend()

    t_rel = csi_ts - csi_ts[0]
    matched_t = np.array([t_rel[mi[0]] for mi in matched_idx])
    matched_cx = np.array([cx[mi[1]] for mi in matched_idx])
    matched_cy = np.array([cy[mi[1]] for mi in matched_idx])
    matched_present = np.array([present[mi[1]] for mi in matched_idx])

    axes[0, 1].plot(matched_t, matched_cx, linewidth=0.4, alpha=0.7, label="center_x")
    axes[0, 1].plot(matched_t, matched_cy, linewidth=0.4, alpha=0.7, label="center_y")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Normalized position")
    axes[0, 1].set_title("Person position over time")
    axes[0, 1].legend()
    axes[0, 1].set_ylim(-0.1, 1.1)

    csi_mean = np.array([np.mean(csi_data[mi[0], 60:120]) for mi in matched_idx])
    axes[1, 0].scatter(matched_cx, csi_mean, s=1, alpha=0.2)
    axes[1, 0].set_xlabel("Person X position")
    axes[1, 0].set_ylabel("Mean CSI amplitude (SC 60-120)")
    axes[1, 0].set_title("CSI vs person X position")

    axes[1, 1].fill_between(matched_t, matched_present, alpha=0.5, step="mid", color="green")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_title(f"YOLO timeline ({100*np.mean(matched_present):.0f}% visible)")
    axes[1, 1].set_ylim(-0.1, 1.5)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, f"merge_quality_{session}.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  Saved {os.path.basename(plot_path)}")
    return out_path


merged_walking = None
for session in MERGE_SESSIONS:
    cam_path = os.path.join(RAW_DIR, f"camera_raw_{session}.csv")
    if not os.path.exists(cam_path):
        print(f"ERROR: missing {cam_path} — run detect_video.py first")
        continue
    p = merge_session(session)
    if session == SESSIONS["walking"]:
        merged_walking = p


# ── PCA ──────────────────────────────────────────────────────────────

if merged_walking:
    print("\nPCA — CSI vs position (walking)...")
    with open(merged_walking, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    sub_cols = [i for i, h in enumerate(header) if h.startswith("sub_")]
    cx_col = header.index("center_x")
    present_col = header.index("person_present")
    n = len(rows)
    csi = np.zeros((n, len(sub_cols)))
    cx = np.zeros(n)
    present = np.zeros(n)
    for i, row in enumerate(rows):
        for j, ci in enumerate(sub_cols):
            csi[i, j] = float(row[ci])
        cx[i] = float(row[cx_col])
        present[i] = int(row[present_col])

    mask = present == 1
    csi_p = filter_csi_matrix(csi[mask])
    cx_p = cx[mask]

    pca = PCA(n_components=2)
    pcs = pca.fit_transform(csi_p)

    r = np.corrcoef(pcs[:, 0], cx_p)[0, 1]
    print(f"  PC1 variance: {pca.explained_variance_ratio_[0]*100:.1f}%")
    print(f"  PC2 variance: {pca.explained_variance_ratio_[1]*100:.1f}%")
    print(f"  corr(PC1, center_x): r={r:.3f}")

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=cx_p, cmap="viridis", s=8, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="center_x")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title(f"Filtered CSI PCA — walking (r={r:.3f})")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "pca_csi_vs_position.png"), dpi=150)
    plt.close()
    print("  Saved pca_csi_vs_position.png")

    # ── Zone classifier ────────────────────────────────────────────────
    print("\nZone classifier — 3-class (walking)...")
    zones = np.digitize(cx_p, [0.33, 0.66])
    X_train, X_test, y_train, y_test = train_test_split(
        csi_p, zones, test_size=0.2, random_state=42, stratify=zones
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    print(f"  Accuracy: {acc*100:.1f}%")
    print(classification_report(y_test, y_pred, target_names=["left", "center", "right"]))

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["left", "center", "right"])
    ax.set_yticklabels(["left", "center", "right"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Zone classifier — acc={acc*100:.1f}%")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "zone_classifier_confusion_matrix.png"), dpi=150)
    plt.close()
    print("  Saved zone_classifier_confusion_matrix.png")

print(f"\nAll outputs in: {OUT_DIR}/")
