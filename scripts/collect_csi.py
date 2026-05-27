#!/usr/bin/env python3
"""
CSI Data Collector — Headless serial recorder.
Reads CSI from ESP32 receiver and saves raw amplitudes to CSV.

CSV schema:
    timestamp, session_id, packet_id, rssi, sub_1, sub_2, ..., sub_N

Usage:
    python3 collect_csi.py -p /dev/cu.usbserial-XXXX
    python3 collect_csi.py -p /dev/cu.usbserial-XXXX --session living_room_01 --duration 300
"""

import os
import sys
import math
import time
import argparse
import signal
import serial

running = True


def handle_sigint(sig, frame):
    global running
    running = False


signal.signal(signal.SIGINT, handle_sigint)


def parse_csi_line(line):
    if not line.startswith("CSI_DATA"):
        return None

    try:
        data_start = line.index('"[') + 2
        data_end = line.index(']"')
        raw = list(map(int, line[data_start:data_end].split(",")))
    except (ValueError, IndexError):
        return None

    fields = line[:line.index('"[')].split(",")
    rssi = int(fields[3]) if len(fields) > 3 else 0
    packet_id = int(fields[1]) if len(fields) > 1 else 0

    amplitudes = []
    for i in range(0, len(raw) - 1, 2):
        imag, real = raw[i], raw[i + 1]
        amplitudes.append(math.sqrt(real * real + imag * imag))

    return {"packet_id": packet_id, "rssi": rssi, "amplitudes": amplitudes}


def strip_null_subcarriers(amplitudes):
    start = 0
    while start < len(amplitudes) and amplitudes[start] == 0:
        start += 1
    end = len(amplitudes) - 1
    while end > 0 and amplitudes[end] == 0:
        end -= 1
    return amplitudes[start:end + 1], start, end + 1


def main():
    parser = argparse.ArgumentParser(description="CSI Data Collector")
    parser.add_argument("-p", "--port", required=True, help="Serial port")
    parser.add_argument("-b", "--baud", type=int, default=921600, help="Baud rate")
    parser.add_argument("--session", default=None, help="Session ID (default: timestamp)")
    parser.add_argument("--duration", type=int, default=0, help="Recording duration in seconds (0=unlimited)")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args = parser.parse_args()

    session_id = args.session or time.strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, f"csi_raw_{session_id}.csv")
    ser = serial.Serial(args.port, args.baud, timeout=0.5)

    print(f"CSI Collector")
    print(f"  Port:    {args.port} @ {args.baud}")
    print(f"  Session: {session_id}")
    print(f"  Output:  {csv_path}")
    if args.duration > 0:
        print(f"  Duration: {args.duration}s")
    print(f"  Press Ctrl+C to stop\n")

    n_sub = None
    valid_range = None
    csv_file = None
    count = 0
    start_time = time.time()

    try:
        while running:
            if args.duration > 0 and (time.time() - start_time) > args.duration:
                break

            line = ser.readline().decode("utf-8", errors="replace").strip()
            if not line:
                continue

            parsed = parse_csi_line(line)
            if parsed is None:
                continue

            amps = parsed["amplitudes"]
            if all(a == 0 for a in amps):
                continue

            if n_sub is None:
                stripped, s, e = strip_null_subcarriers(amps)
                valid_range = (s, e)
                n_sub = len(stripped)
                header = ["timestamp", "session_id", "packet_id", "rssi"]
                header += [f"sub_{i+1}" for i in range(n_sub)]
                csv_file = open(csv_path, "w")
                csv_file.write(",".join(header) + "\n")
                print(f"  Detected {n_sub} active subcarriers")

            valid_amps = amps[valid_range[0]:valid_range[0] + n_sub]
            if len(valid_amps) < n_sub:
                valid_amps += [0.0] * (n_sub - len(valid_amps))

            ts = time.time()
            row = [f"{ts:.3f}", session_id, str(parsed["packet_id"]), str(parsed["rssi"])]
            row += [f"{a:.2f}" for a in valid_amps]
            csv_file.write(",".join(row) + "\n")

            count += 1
            if count % 100 == 0:
                elapsed = time.time() - start_time
                rate = count / elapsed if elapsed > 0 else 0
                csv_file.flush()
                print(f"  {count} packets | {elapsed:.0f}s | {rate:.0f} pkt/s | RSSI: {parsed['rssi']} dBm")

    finally:
        ser.close()
        if csv_file:
            csv_file.close()
        elapsed = time.time() - start_time
        print(f"\n  Done. {count} packets in {elapsed:.1f}s → {csv_path}")


if __name__ == "__main__":
    main()
