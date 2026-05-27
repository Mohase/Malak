#!/usr/bin/env python3
"""
Merge CSI + YOLO camera data using nearest-timestamp matching.
Analyzes sync quality and saves merged CSVs.

Run: python3 scripts/merge_test_data.py
Outputs to data/test_data/
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "test_data")
RAW_DIR = os.path.join(TEST_DIR, "raw")

SESSIONS = ["test_5min_walking", "test_5min_mixed_movement"]
MAX_TOLERANCE_MS = 50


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
    pkt_ids = [r[2] for r in rows]
    session_ids = [r[1] for r in rows]
    data = np.zeros((n, len(sub_cols)))
    for i, row in enumerate(rows):
        for j, ci in enumerate(sub_cols):
            data[i, j] = float(row[ci])
    sub_names = [header[c] for c in sub_cols]
    return ts, rssi, pkt_ids, session_ids, data, sub_names


def load_camera(session_id):
    path = os.path.join(RAW_DIR, f"camera_raw_{session_id}.csv")
    with open(path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    ts = np.array([float(r[0]) for r in rows])
    center_x = np.array([float(r[7]) for r in rows])
    center_y = np.array([float(r[8]) for r in rows])
    confidence = np.array([float(r[9]) for r in rows])
    person_present = np.array([int(r[10]) for r in rows])
    return ts, center_x, center_y, confidence, person_present


for session in SESSIONS:
    print(f"\n{'='*60}")
    print(f"  Session: {session}")
    print(f"{'='*60}")

    csi_ts, rssi, pkt_ids, sess_ids, csi_data, sub_names = load_csi(session)
    cam_ts, cx, cy, conf, present = load_camera(session)

    n_csi = len(csi_ts)
    n_cam = len(cam_ts)
    n_sub = csi_data.shape[1]

    print(f"  CSI packets:    {n_csi}")
    print(f"  Camera frames:  {n_cam}")
    print(f"  CSI time range: {csi_ts[0]:.3f} → {csi_ts[-1]:.3f} ({csi_ts[-1]-csi_ts[0]:.1f}s)")
    print(f"  Cam time range: {cam_ts[0]:.3f} → {cam_ts[-1]:.3f} ({cam_ts[-1]-cam_ts[0]:.1f}s)")

    # For each CSI packet, find nearest camera frame
    matched_idx = []
    matched_deltas = []
    unmatched = 0

    for i, ct in enumerate(csi_ts):
        idx = np.searchsorted(cam_ts, ct)
        best_idx = None
        best_dt = float("inf")
        for candidate in [idx - 1, idx]:
            if 0 <= candidate < n_cam:
                dt = abs(cam_ts[candidate] - ct)
                if dt < best_dt:
                    best_dt = dt
                    best_idx = candidate
        if best_idx is not None and best_dt * 1000 <= MAX_TOLERANCE_MS:
            matched_idx.append((i, best_idx, best_dt))
            matched_deltas.append(best_dt * 1000)
        else:
            unmatched += 1

    n_matched = len(matched_idx)
    pct = 100 * n_matched / n_csi
    deltas = np.array(matched_deltas)

    print(f"\n  Sync results (tolerance={MAX_TOLERANCE_MS}ms):")
    print(f"    Matched:   {n_matched}/{n_csi} ({pct:.1f}%)")
    print(f"    Unmatched: {unmatched}")
    if len(deltas) > 0:
        print(f"    Δt mean:   {np.mean(deltas):.2f}ms")
        print(f"    Δt median: {np.median(deltas):.2f}ms")
        print(f"    Δt max:    {np.max(deltas):.2f}ms")
        print(f"    Δt <10ms:  {np.sum(deltas < 10)}/{n_matched} ({100*np.sum(deltas<10)/n_matched:.0f}%)")
        print(f"    Δt <20ms:  {np.sum(deltas < 20)}/{n_matched} ({100*np.sum(deltas<20)/n_matched:.0f}%)")

    # Person detection stats
    matched_present = np.array([present[mi[1]] for mi in matched_idx])
    print(f"\n  Person detection:")
    print(f"    Person visible: {np.sum(matched_present == 1)}/{n_matched} ({100*np.sum(matched_present==1)/n_matched:.1f}%)")
    print(f"    No person:      {np.sum(matched_present == 0)}/{n_matched}")

    # Write merged CSV
    out_path = os.path.join(TEST_DIR, f"merged_{session}.csv")
    header = ["timestamp", "session_id", "packet_id", "rssi"]
    header += sub_names
    header += ["center_x", "center_y", "confidence", "person_present", "sync_delta_ms"]

    with open(out_path, "w") as f:
        f.write(",".join(header) + "\n")
        for csi_i, cam_i, dt in matched_idx:
            row = [f"{csi_ts[csi_i]:.3f}", sess_ids[csi_i], pkt_ids[csi_i], str(rssi[csi_i])]
            row += [f"{v:.2f}" for v in csi_data[csi_i]]
            row += [f"{cx[cam_i]:.4f}", f"{cy[cam_i]:.4f}", f"{conf[cam_i]:.3f}",
                    str(present[cam_i]), f"{dt*1000:.2f}"]
            f.write(",".join(row) + "\n")

    print(f"\n  Merged CSV: {out_path}")
    print(f"  Rows: {n_matched} | Columns: {len(header)}")

    # Plot sync quality
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Merge quality — {session}", fontsize=14)

    axes[0, 0].hist(deltas, bins=50, edgecolor="black", alpha=0.7)
    axes[0, 0].axvline(x=np.mean(deltas), color="r", linestyle="--", label=f"mean={np.mean(deltas):.1f}ms")
    axes[0, 0].set_xlabel("Sync Δt (ms)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title(f"Timestamp sync: {n_matched}/{n_csi} matched ({pct:.1f}%)")
    axes[0, 0].legend()

    t_rel = csi_ts - csi_ts[0]
    matched_t = np.array([t_rel[mi[0]] for mi in matched_idx])
    matched_cx = np.array([cx[mi[1]] for mi in matched_idx])
    matched_cy = np.array([cy[mi[1]] for mi in matched_idx])

    axes[0, 1].plot(matched_t, matched_cx, linewidth=0.5, alpha=0.7, label="center_x")
    axes[0, 1].plot(matched_t, matched_cy, linewidth=0.5, alpha=0.7, label="center_y")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Normalized position")
    axes[0, 1].set_title("Person position over time")
    axes[0, 1].legend()
    axes[0, 1].set_ylim(-0.1, 1.1)

    # CSI mean amplitude vs person position
    csi_mean = np.array([np.mean(csi_data[mi[0], 60:120]) for mi in matched_idx])
    axes[1, 0].scatter(matched_cx, csi_mean, s=1, alpha=0.3)
    axes[1, 0].set_xlabel("Person X position")
    axes[1, 0].set_ylabel("Mean CSI amplitude (SC 60-120)")
    axes[1, 0].set_title("CSI vs person X position")

    # Person present/absent timeline
    axes[1, 1].fill_between(matched_t, matched_present, alpha=0.5, step="mid", color="green")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Person present")
    axes[1, 1].set_title(f"YOLO detection timeline ({100*np.mean(matched_present):.0f}% visible)")
    axes[1, 1].set_ylim(-0.1, 1.5)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_DIR, f"merge_quality_{session}.png"), dpi=150)
    plt.close()
    print(f"  Plot: merge_quality_{session}.png")

# Copy camera CSVs up from raw/ symlinks
for session in SESSIONS:
    src = os.path.join(RAW_DIR, f"camera_raw_{session}.csv")
    dst = os.path.join(TEST_DIR, f"camera_raw_{session}.csv")
    if os.path.exists(src) and not os.path.exists(dst):
        import shutil
        shutil.copy2(src, dst)

print(f"\nDone. All merged files in: {TEST_DIR}/")
