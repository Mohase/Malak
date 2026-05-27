#!/usr/bin/env python3
"""
Live CSI Amplitude Viewer with Signal Processing Filters
Applies: Hampel outlier removal → Butterworth lowpass → Static removal → Normalization
Saves raw data to CSV for later processing.

Usage: python3 live_csi_viewer.py -p /dev/cu.usbserial-XXXX
       python3 live_csi_viewer.py -p /dev/cu.usbserial-XXXX --save  (also saves raw CSV)
"""

import sys
import os
import math
import time
import argparse
import serial
import numpy as np
from collections import deque

try:
    from scipy.signal import butter, filtfilt
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

BAR_CHARS = " ▁▂▃▄▅▆▇█"
BUFFER_SIZE = 200
MIN_FILTER_LEN = 200


def parse_csi_line(line):
    """Extract amplitude values from a CSI_DATA line."""
    if not line.startswith("CSI_DATA"):
        return None, None, None

    try:
        data_start = line.index('"[') + 2
        data_end = line.index(']"')
        raw = list(map(int, line[data_start:data_end].split(",")))
    except (ValueError, IndexError):
        return None, None, None

    fields = line[:line.index('"[')].split(",")
    rssi = int(fields[3]) if len(fields) > 3 else 0
    packet_id = int(fields[1]) if len(fields) > 1 else 0

    amplitudes = []
    for i in range(0, len(raw) - 1, 2):
        imag, real = raw[i], raw[i + 1]
        amp = math.sqrt(real * real + imag * imag)
        amplitudes.append(amp)

    return amplitudes, rssi, packet_id


# ── Filters ──────────────────────────────────────────────────────────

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
    if not HAS_SCIPY or len(data) <= 3 * order:
        return data
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    if normal_cutoff >= 1.0:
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


def apply_filters(buffer_2d, fs=100.0):
    """Apply full pipeline to buffered data. Returns filtered last row."""
    n_packets, n_sub = buffer_2d.shape
    if n_packets < MIN_FILTER_LEN:
        return buffer_2d[-1]

    filtered = np.zeros_like(buffer_2d, dtype=float)
    ws = min(150, max(20, n_packets // 5))

    for i in range(n_sub):
        sub = buffer_2d[:, i].astype(float)
        sub = hampel_filter(sub)
        if len(sub) > 3 * 4:
            sub = butter_lowpass(sub, cutoff=1.0, fs=fs)
        sub = remove_static(sub, window_size=ws)
        std = np.std(sub)
        if std > 0:
            sub = (sub - np.mean(sub)) / std
        else:
            sub = sub - np.mean(sub)
        filtered[:, i] = sub

    return filtered[-1]


# ── Display helpers ──────────────────────────────────────────────────

def amp_to_bar(val, max_val):
    if max_val == 0:
        return BAR_CHARS[0]
    idx = int((val / max_val) * (len(BAR_CHARS) - 1))
    return BAR_CHARS[max(0, min(idx, len(BAR_CHARS) - 1))]


def signed_bar(val, max_val):
    """Bar for signed values (filtered). Bigger absolute = taller bar."""
    return amp_to_bar(abs(val), max_val)


def clear_screen():
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()


def move_cursor_home():
    sys.stdout.write("\033[H")
    sys.stdout.flush()


# ── CSV output ───────────────────────────────────────────────────────

def init_csv(filepath, n_sub):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        cols = ["timestamp", "packet_id"] + [f"sub_{i+1}" for i in range(n_sub)]
        f.write(",".join(cols) + "\n")
    return open(filepath, "a")


def write_csv_row(f, timestamp, packet_id, amplitudes):
    vals = [f"{timestamp:.3f}", str(packet_id)]
    vals += [f"{a:.2f}" for a in amplitudes]
    f.write(",".join(vals) + "\n")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Live CSI Viewer with Filters")
    parser.add_argument("-p", "--port", required=True, help="Serial port")
    parser.add_argument("-b", "--baud", type=int, default=921600, help="Baud rate")
    parser.add_argument("--save", action="store_true", help="Save raw CSI to CSV")
    parser.add_argument("--session", default=None, help="Session ID for saved files")
    parser.add_argument("--fs", type=float, default=100.0, help="Sampling freq (Hz)")
    args = parser.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.1)

    session_id = args.session or time.strftime("%Y%m%d_%H%M%S")
    csv_file = None
    n_sub_detected = None

    amp_buffer = deque(maxlen=BUFFER_SIZE)
    packet_count = 0
    filters_active = True
    prev_filtered = None
    delta_rms_history = deque(maxlen=50)

    clear_screen()
    sys.stdout.write(f"  Connected to {args.port} @ {args.baud}\n")
    sys.stdout.write(f"  Session: {session_id}\n")
    sys.stdout.write(f"  Filters: Hampel → Butterworth LP (2Hz) → Static removal → Normalize\n")
    sys.stdout.write(f"  Buffering packets...\n\n")
    sys.stdout.flush()

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if not line:
                continue

            amplitudes, rssi, pkt_id = parse_csi_line(line)
            if amplitudes is None:
                continue

            # Skip null-only packets
            if all(a == 0 for a in amplitudes):
                continue

            # Strip leading/trailing null subcarriers on first packet to detect valid range
            if n_sub_detected is None:
                start = 0
                while start < len(amplitudes) and amplitudes[start] == 0:
                    start += 1
                end = len(amplitudes) - 1
                while end > 0 and amplitudes[end] == 0:
                    end -= 1
                valid_range = (start, end + 1)
                n_sub_detected = valid_range[1] - valid_range[0]

                if args.save:
                    raw_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "..", "..", "..", "data", "raw")
                    csv_path = os.path.join(raw_dir, f"csi_raw_{session_id}.csv")
                    csv_file = init_csv(csv_path, n_sub_detected)
                    save_msg = f"  Saving to: {csv_path}"
                else:
                    save_msg = "  (use --save to record CSV)"
            else:
                start, end_idx = valid_range[0], valid_range[1]

            valid_amps = amplitudes[start:start + n_sub_detected]
            if len(valid_amps) < n_sub_detected:
                valid_amps += [0.0] * (n_sub_detected - len(valid_amps))

            ts = time.time()
            packet_count += 1
            amp_buffer.append(valid_amps)

            if csv_file:
                write_csv_row(csv_file, ts, pkt_id, valid_amps)

            # Apply filters once buffer has enough data
            if len(amp_buffer) >= MIN_FILTER_LEN and filters_active:
                buf_array = np.array(list(amp_buffer))
                filtered_row = apply_filters(buf_array, fs=args.fs)
            else:
                filtered_row = None

            # ── Render ───────────────────────────────────────────
            if packet_count % 3 != 0:
                continue

            move_cursor_home()

            # Header
            filt_status = "\033[1;32mON\033[0m" if filters_active else "\033[1;31mOFF\033[0m"
            buf_fill = f"{len(amp_buffer)}/{BUFFER_SIZE}"

            sys.stdout.write(f"\033[1m{'═' * 72}\033[0m\n")
            sys.stdout.write(
                f"\033[1m  ESP-CSI Live Viewer\033[0m │ "
                f"RSSI: {rssi} dBm │ Pkts: {packet_count} │ "
                f"Buf: {buf_fill} │ Filters: {filt_status}\n")
            sys.stdout.write(f"\033[1m{'═' * 72}\033[0m\n")

            # Raw amplitude bar
            max_raw = max(valid_amps) if valid_amps else 1
            cols = min(64, n_sub_detected)
            step = max(1, n_sub_detected / cols)

            def group(arr, cols, step):
                grouped = []
                for i in range(cols):
                    s = int(i * step)
                    e = int((i + 1) * step)
                    chunk = arr[s:e]
                    grouped.append(np.mean(chunk) if len(chunk) > 0 else 0)
                return grouped

            raw_grouped = group(valid_amps, cols, step)
            sys.stdout.write("\n  \033[1mRaw amplitude:\033[0m\n  ")
            for a in raw_grouped:
                sys.stdout.write(amp_to_bar(a, max_raw))
            sys.stdout.write(f"  max:{max_raw:.0f}\n")

            # Filtered row
            if filtered_row is not None:
                filt_grouped = group(filtered_row.tolist(), cols, step)
                max_filt = max(abs(v) for v in filt_grouped) if filt_grouped else 1

                sys.stdout.write("\n  \033[1mFiltered (Hampel→LP→Static→Norm):\033[0m\n  ")
                for v in filt_grouped:
                    sys.stdout.write(signed_bar(v, max_filt))
                sys.stdout.write(f"  peak:{max_filt:.2f}\n")

                # Motion metric: frame-to-frame delta
                if prev_filtered is not None:
                    delta = filtered_row - prev_filtered
                    delta_rms = np.sqrt(np.mean(delta ** 2))
                    delta_rms_history.append(delta_rms)
                    baseline = np.median(delta_rms_history) if len(delta_rms_history) > 10 else delta_rms
                    ratio = delta_rms / (baseline + 1e-6)

                    if ratio > 3.0:
                        status = "\033[1;31m ██ MOTION DETECTED ██ \033[0m"
                    elif ratio > 1.8:
                        status = "\033[1;33m ░░ movement ░░       \033[0m"
                    else:
                        status = "\033[1;32m    quiet             \033[0m"

                    sys.stdout.write(f"\n  Motion: ΔRMS={delta_rms:.3f}  base={baseline:.3f}  ratio={ratio:.1f}x  {status}\n")
                else:
                    sys.stdout.write(f"\n  Motion: calibrating...\n")
                prev_filtered = filtered_row.copy()

                # Per-subcarrier change heatmap (top changers)
                top_idx = np.argsort(np.abs(filtered_row))[-5:][::-1]
                sys.stdout.write("  Hot subcarriers: ")
                for idx in top_idx:
                    sys.stdout.write(f"SC{idx}:{filtered_row[idx]:+.1f}  ")
                sys.stdout.write("\n")
            else:
                sys.stdout.write(f"\n  \033[2mBuffering... {len(amp_buffer)}/{MIN_FILTER_LEN} packets needed for filters\033[0m\n")

            sys.stdout.write(f"\n  Subcarriers: {n_sub_detected} active")
            if csv_file:
                sys.stdout.write(f" │ \033[32mRecording\033[0m")
            sys.stdout.write(f"\n  \033[2mWave your hand between boards! Ctrl+C to stop.\033[0m\n")
            # Pad remaining lines to prevent old text from showing
            sys.stdout.write("                                                                        \n" * 3)
            sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n  Stopped.")
    finally:
        ser.close()
        if csv_file:
            csv_file.close()
            print(f"  Raw CSV saved.")


if __name__ == "__main__":
    main()
