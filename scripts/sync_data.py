#!/usr/bin/env python3
"""
Sync CSI + Camera data by nearest-timestamp matching.
Follows the wifiperson approach: both streams use the same system clock,
sync is done post-hoc by matching each CSI packet to the nearest video frame.

Reads:  data/raw/csi_raw_{session}.csv        (from collect_csi.py)
        data/raw/camera_raw_{session}.csv      (from detect_video.py)
Writes: data/processed/merged_{session}.csv

Merged CSV schema:
    timestamp, session_id, packet_id, rssi, sub_1, ..., sub_N,
    center_x, center_y, person_present

Usage:
    python3 sync_data.py --session living_room_01
    python3 sync_data.py --session living_room_01 --max-delta 0.05
"""

import os
import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Sync CSI + Camera by timestamp")
    parser.add_argument("--session", required=True, help="Session ID")
    parser.add_argument("--data-dir", default=None, help="Data root directory")
    parser.add_argument("--max-delta", type=float, default=0.05,
                        help="Max time difference in seconds for matching (default: 50ms)")
    args = parser.parse_args()

    base = args.data_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data")

    csi_path = os.path.join(base, "raw", f"csi_raw_{args.session}.csv")
    cam_path = os.path.join(base, "raw", f"camera_raw_{args.session}.csv")
    out_path = os.path.join(base, "processed", f"merged_{args.session}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if not os.path.exists(csi_path):
        print(f"Error: CSI file not found: {csi_path}")
        return
    if not os.path.exists(cam_path):
        print(f"Error: Camera file not found: {cam_path}")
        return

    csi = pd.read_csv(csi_path)
    cam = pd.read_csv(cam_path)

    print(f"Sync Data")
    print(f"  Session:   {args.session}")
    print(f"  CSI:       {len(csi)} packets")
    print(f"  Camera:    {len(cam)} detections")
    print(f"  Max delta: {args.max_delta*1000:.0f}ms")

    sub_cols = [c for c in csi.columns if c.startswith("sub_")]
    meta_cols = [c for c in ["session_id", "packet_id", "rssi"] if c in csi.columns]

    if len(cam) == 0:
        print("  Warning: Camera file is empty — marking all rows as no person")
        merged = csi[["timestamp"] + meta_cols + sub_cols].copy()
        merged["center_x"] = np.nan
        merged["center_y"] = np.nan
        merged["person_present"] = 0
        merged.to_csv(out_path, index=False)
        print(f"  Output: {out_path} ({len(merged)} rows)")
        return

    cam_ts = cam["timestamp"].values
    matched_count = 0
    rows = []

    for _, csi_row in csi.iterrows():
        deltas = np.abs(cam_ts - csi_row["timestamp"])
        best_idx = np.argmin(deltas)
        best_delta = deltas[best_idx]

        row = {"timestamp": csi_row["timestamp"]}
        for col in meta_cols:
            row[col] = csi_row[col]
        for col in sub_cols:
            row[col] = csi_row[col]

        if best_delta <= args.max_delta:
            cam_row = cam.iloc[best_idx]
            row["center_x"] = cam_row["center_x"]
            row["center_y"] = cam_row["center_y"]
            row["person_present"] = int(cam_row.get("person_present", 1))
            matched_count += 1
        else:
            row["center_x"] = np.nan
            row["center_y"] = np.nan
            row["person_present"] = 0

        rows.append(row)

    merged = pd.DataFrame(rows)
    merged.to_csv(out_path, index=False)

    # Time overlap stats
    csi_start, csi_end = csi["timestamp"].min(), csi["timestamp"].max()
    cam_start, cam_end = cam["timestamp"].min(), cam["timestamp"].max()
    overlap_start = max(csi_start, cam_start)
    overlap_end = min(csi_end, cam_end)
    overlap = max(0, overlap_end - overlap_start)

    print(f"\n  CSI range:     {csi_start:.3f} → {csi_end:.3f} ({csi_end-csi_start:.1f}s)")
    print(f"  Camera range:  {cam_start:.3f} → {cam_end:.3f} ({cam_end-cam_start:.1f}s)")
    print(f"  Overlap:       {overlap:.1f}s")
    print(f"  Matched:       {matched_count}/{len(csi)} ({100*matched_count/max(1,len(csi)):.1f}%)")
    print(f"  With person:   {merged['person_present'].sum()}")
    print(f"\n  Output: {out_path}")


if __name__ == "__main__":
    main()
