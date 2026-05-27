#!/usr/bin/env python3
"""
Binary CSI collector — reads CSI1 frames from ESP32 and writes CSV compatible
with collect_csi.py / collect_both.py pipeline.

CSV schema:
    timestamp, session_id, packet_id, rssi, sub_1, sub_2, ..., sub_N
"""

import os
import sys
import math
import time
import struct
import argparse
import signal
import serial

MAGIC = b"CSI1"
VERSION = 5
N_SUB = 185
IQ_SAMPLES = N_SUB * 2
EXPECTED_CSI_LEN_BYTES = N_SUB * 2  # uint16 amplitudes
EXPECTED_FRAME_LEN = 1 + 1 + 4 + 4 + 4 + 1 + 6 + 2 + EXPECTED_CSI_LEN_BYTES

running = True


def handle_sigint(sig, frame):
    global running
    running = False


signal.signal(signal.SIGINT, handle_sigint)


def read_exact(ser, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError("serial timeout")
        buf.extend(chunk)
    return bytes(buf)


def resync_to_magic(ser):
    window = bytearray(4)
    while True:
        b = ser.read(1)
        if not b:
            raise TimeoutError("serial timeout while syncing")
        window.append(b[0])
        if len(window) > 4:
            del window[0]
        if len(window) == 4 and bytes(window) == MAGIC:
            return


def parse_one_frame(ser):
    resync_to_magic(ser)
    frame_len = struct.unpack("<H", read_exact(ser, 2))[0]
    payload = read_exact(ser, frame_len)

    if len(payload) < 19:
        raise ValueError("frame too short")

    ver = payload[0]
    if ver != VERSION:
        raise ValueError(f"unsupported version {ver}")

    # v4 layout (no CRC):
    # ver u8, flags u8,
    # device_ts_us u32,
    # seq u32,
    # packet_id u32,
    # rssi i8,
    # mac[6],
    # csi_len u16,
    # csi_bytes[csi_len]
    if len(payload) < 23:
        raise ValueError("frame too short for v4 header")

    device_ts_us = struct.unpack_from("<I", payload, 2)[0]
    seq = struct.unpack_from("<I", payload, 6)[0]
    packet_id = struct.unpack_from("<I", payload, 10)[0]
    rssi = struct.unpack_from("<b", payload, 14)[0]
    csi_len = struct.unpack_from("<H", payload, 21)[0]
    if csi_len != EXPECTED_CSI_LEN_BYTES or frame_len != EXPECTED_FRAME_LEN:
        raise ValueError("unexpected frame shape")
    csi_start = 23
    csi_end = csi_start + csi_len
    csi = payload[csi_start:csi_end]

    if len(csi) != csi_len:
        raise ValueError("csi_len mismatch")

    if csi_len != EXPECTED_CSI_LEN_BYTES:
        raise ValueError("unexpected amplitude payload length")
    # v5 sends uint16 amplitudes directly (little-endian)
    amps_u16 = struct.unpack(f"<{N_SUB}H", csi)
    amplitudes = [float(a) for a in amps_u16]

    return {
        "device_ts_us": device_ts_us,
        "seq": seq,
        "packet_id": packet_id,
        "rssi": rssi,
        "amplitudes": amplitudes,
    }


def main():
    parser = argparse.ArgumentParser(description="Binary CSI Data Collector")
    parser.add_argument("-p", "--port", required=True, help="Serial port")
    parser.add_argument("-b", "--baud", type=int, default=115200, help="Baud rate")
    parser.add_argument("--session", default=None, help="Session ID")
    parser.add_argument("--duration", type=int, default=60, help="Recording duration in seconds")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args = parser.parse_args()

    session_id = args.session or time.strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, f"csi_raw_{session_id}.csv")
    ser = serial.Serial(args.port, args.baud, timeout=1.0)

    print("Binary CSI Collector")
    print(f"  Port:     {args.port} @ {args.baud}")
    print(f"  Session:  {session_id}")
    print(f"  Output:   {csv_path}")
    print(f"  Duration: {args.duration}s")
    print("  Press Ctrl+C to stop\n")

    csv_file = None
    count = 0
    bad_frames = 0
    drops = 0
    expected_seq = None
    start_time = time.time()
    last_report = start_time

    try:
        while running:
            if args.duration > 0 and (time.time() - start_time) > args.duration:
                break

            try:
                parsed = parse_one_frame(ser)
            except TimeoutError:
                continue
            except (ValueError, struct.error):
                bad_frames += 1
                continue

            amps = parsed["amplitudes"]
            if csv_file is None:
                header = ["timestamp", "session_id", "packet_id", "rssi"]
                header += [f"sub_{i + 1}" for i in range(N_SUB)]
                csv_file = open(csv_path, "w")
                csv_file.write(",".join(header) + "\n")
                print(f"  Using fixed {N_SUB} subcarriers (no trimming)")

            seq = parsed.get("seq")
            if seq is not None:
                if expected_seq is None:
                    expected_seq = seq
                else:
                    if seq != expected_seq:
                        if seq > expected_seq:
                            jump = seq - expected_seq
                            # If the jump is absurdly large, treat as resync (not real drops)
                            if jump < 5000:
                                drops += jump
                            else:
                                expected_seq = seq
                        else:
                            # seq went backwards (reset/wrap/resync); don't count as drops
                            expected_seq = seq
                expected_seq = seq + 1

            ts = time.time()
            row = [f"{ts:.3f}", session_id, str(parsed["packet_id"]), str(parsed["rssi"])]
            row += [f"{a:.2f}" for a in amps]
            csv_file.write(",".join(row) + "\n")
            count += 1

            now = time.time()
            if now - last_report >= 5:
                elapsed = now - start_time
                rate = count / elapsed if elapsed > 0 else 0
                csv_file.flush()
                print(f"  {count} packets | {elapsed:.0f}s | {rate:.1f} pkt/s | drops={drops} | bad_frames={bad_frames} | RSSI: {parsed['rssi']} dBm")
                last_report = now

    finally:
        ser.close()
        if csv_file:
            csv_file.close()
        elapsed = time.time() - start_time
        rate = count / elapsed if elapsed > 0 else 0
        print(f"\n  Done. {count} packets in {elapsed:.1f}s ({rate:.1f} pkt/s) drops={drops} bad_frames={bad_frames} -> {csv_path}")


if __name__ == "__main__":
    main()
