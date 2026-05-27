#!/usr/bin/env python3
"""
Apply filtering pipeline to merged CSI data.
Keeps raw columns AND adds filtered versions side-by-side.

Reads:  data/processed/merged_{session}.csv
Writes: data/processed/filtered_{session}.csv

Filtered CSV keeps both:
    timestamp, sub_1_raw, ..., sub_N_raw, sub_1_filt, ..., sub_N_filt,
    center_x, center_y, person_present

Usage:
    python3 filter_data.py --session living_room_01
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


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


def butter_lowpass(data, cutoff=2.0, fs=100.0, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    if normal_cutoff >= 1.0 or len(data) <= 3 * order:
        return data
    b, a = butter(order, normal_cutoff, btype='low')
    try:
        return filtfilt(b, a, data)
    except Exception:
        return data


def remove_static(data, window_size=100):
    if window_size <= 1:
        return data - np.mean(data)
    kernel = np.ones(window_size) / window_size
    static = np.convolve(data, kernel, mode='same')
    return data - static


def normalize_column(data):
    std = np.std(data)
    if std == 0:
        return data - np.mean(data)
    return (data - np.mean(data)) / std


def main():
    parser = argparse.ArgumentParser(description="Filter merged CSI data")
    parser.add_argument("--session", required=True, help="Session ID")
    parser.add_argument("--data-dir", default=None, help="Data root directory")
    parser.add_argument("--fs", type=float, default=100.0, help="Sampling freq (Hz)")
    parser.add_argument("--cutoff", type=float, default=2.0, help="LP cutoff (Hz)")
    args = parser.parse_args()

    base = args.data_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data")

    in_path = os.path.join(base, "processed", f"merged_{args.session}.csv")
    out_path = os.path.join(base, "processed", f"filtered_{args.session}.csv")

    if not os.path.exists(in_path):
        print(f"Error: {in_path} not found")
        return

    df = pd.read_csv(in_path)
    sub_cols = [c for c in df.columns if c.startswith("sub_")]
    n_sub = len(sub_cols)
    n_packets = len(df)

    print(f"Input:  {in_path}")
    print(f"  {n_packets} packets, {n_sub} subcarriers")

    ws = min(100, max(3, n_packets // 10))

    for col in sub_cols:
        raw = df[col].values.astype(float)

        filt = hampel_filter(raw)
        filt = butter_lowpass(filt, cutoff=args.cutoff, fs=args.fs)
        filt = remove_static(filt, window_size=ws)
        filt = normalize_column(filt)

        df.rename(columns={col: col + "_raw"}, inplace=True)
        df[col + "_filt"] = filt

    # Reorder: timestamp, raw cols, filtered cols, position cols
    raw_cols = [c + "_raw" for c in sub_cols]
    filt_cols = [c + "_filt" for c in sub_cols]
    pos_cols = [c for c in ["center_x", "center_y", "person_present"] if c in df.columns]
    other = [c for c in df.columns if c not in raw_cols + filt_cols + pos_cols and c != "timestamp"]

    ordered = ["timestamp"] + other + raw_cols + filt_cols + pos_cols
    ordered = [c for c in ordered if c in df.columns]
    df = df[ordered]

    df.to_csv(out_path, index=False)
    print(f"Output: {out_path}")
    print(f"  Columns: {len(df.columns)} ({n_sub} raw + {n_sub} filtered + position)")


if __name__ == "__main__":
    main()
