#!/usr/bin/env python3
"""
Simultaneous CSI + Camera Collector — single terminal, one command.
Runs binary CSI serial reader and camera recorder in parallel threads,
both using the same system clock for timestamp sync.

Usage:
    python3 scripts/collect_both.py -p /dev/cu.usbmodem11301 -b 921600 --session test_15min_walking --duration 900
    python3 scripts/collect_both.py -p /dev/cu.usbmodem11301 --no-camera --session test_15min_empty_room --duration 900
"""

import os
import time
import datetime
import argparse
import signal
import threading
import struct
import serial

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

MAGIC = b"CSI1"
VERSION = 5
N_SUB = 185
EXPECTED_CSI_LEN_BYTES = N_SUB * 2  # uint16 amplitudes
EXPECTED_FRAME_LEN = 1 + 1 + 4 + 4 + 4 + 1 + 6 + 2 + EXPECTED_CSI_LEN_BYTES

running = True


def handle_sigint(sig, frame):
    global running
    running = False


signal.signal(signal.SIGINT, handle_sigint)


def parse_binary_payload(payload):
    if len(payload) < 23:
        raise ValueError("frame too short")
    if payload[0] != VERSION:
        raise ValueError(f"unsupported version {payload[0]}")
    if struct.unpack_from("<H", payload, 21)[0] != EXPECTED_CSI_LEN_BYTES:
        raise ValueError("unexpected csi_len")

    device_ts_us = struct.unpack_from("<I", payload, 2)[0]
    seq = struct.unpack_from("<I", payload, 6)[0]
    packet_id = struct.unpack_from("<I", payload, 10)[0]
    rssi = struct.unpack_from("<b", payload, 14)[0]
    amps_u16 = struct.unpack_from(f"<{N_SUB}H", payload, 23)
    amplitudes = [float(a) for a in amps_u16]

    return {
        "device_ts_us": device_ts_us,
        "seq": seq,
        "packet_id": packet_id,
        "rssi": rssi,
        "amplitudes": amplitudes,
    }


class BinaryCsiReader:
    """Buffered binary CSI1 frame reader."""

    def __init__(self, ser):
        self.ser = ser
        self.buf = bytearray()

    def _fill(self):
        chunk = self.ser.read(8192)
        if chunk:
            self.buf.extend(chunk)

    def _sync(self):
        idx = self.buf.find(MAGIC)
        if idx == -1:
            if len(self.buf) > 3:
                del self.buf[:-3]
            return False
        if idx > 0:
            del self.buf[:idx]
        return True

    def read_frame(self):
        while running:
            if len(self.buf) < 6:
                self._fill()
                if len(self.buf) < 6:
                    return None

            if not self._sync():
                continue

            frame_len = struct.unpack_from("<H", self.buf, 4)[0]
            if frame_len != EXPECTED_FRAME_LEN:
                del self.buf[0:1]
                raise ValueError("bad frame_len")

            total = 6 + frame_len
            if len(self.buf) < total:
                self._fill()
                if len(self.buf) < total:
                    return None

            payload = bytes(self.buf[6:total])
            del self.buf[:total]
            return parse_binary_payload(payload)


def csi_thread(port, baud, session_id, out_dir, stats):
    global running

    ser = serial.Serial(port, baud, timeout=0.05)
    reader = BinaryCsiReader(ser)
    csv_file = None
    count = 0
    drops = 0
    bad_frames = 0
    expected_seq = None

    try:
        while running:
            try:
                parsed = reader.read_frame()
            except (ValueError, struct.error):
                bad_frames += 1
                stats["csi_bad"] = bad_frames
                continue

            if parsed is None:
                continue

            if csv_file is None:
                csv_path = os.path.join(out_dir, f"csi_raw_{session_id}.csv")
                header = ["timestamp", "session_id", "packet_id", "rssi"]
                header += [f"sub_{i + 1}" for i in range(N_SUB)]
                csv_file = open(csv_path, "w")
                csv_file.write(",".join(header) + "\n")
                stats["csi_file"] = csv_path
                stats["n_sub"] = N_SUB

            seq = parsed["seq"]
            if expected_seq is None:
                expected_seq = seq
            else:
                if seq != expected_seq:
                    if seq > expected_seq:
                        jump = seq - expected_seq
                        if jump < 5000:
                            drops += jump
                        else:
                            expected_seq = seq
                    else:
                        expected_seq = seq
                expected_seq = seq + 1

            ts = time.time()
            row = [f"{ts:.3f}", session_id, str(parsed["packet_id"]), str(parsed["rssi"])]
            row += [f"{a:.2f}" for a in parsed["amplitudes"]]
            csv_file.write(",".join(row) + "\n")

            count += 1
            stats["csi_count"] = count
            stats["csi_rssi"] = parsed["rssi"]
            stats["csi_drops"] = drops
            stats["csi_bad"] = bad_frames

            if count % 200 == 0:
                csv_file.flush()

    finally:
        ser.close()
        if csv_file:
            csv_file.close()


def camera_thread(camera_idx, fps, width, height, session_id, out_dir, stats):
    global running

    if not HAS_CV2:
        stats["cam_error"] = "opencv not installed"
        return

    cap = cv2.VideoCapture(camera_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    stats["cam_res"] = f"{actual_w}x{actual_h}@{actual_fps:.0f}"

    video_path = os.path.join(out_dir, f"video_{session_id}.avi")
    ts_path = os.path.join(out_dir, f"video_timestamps_{session_id}.txt")

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    writer = cv2.VideoWriter(video_path, fourcc, int(actual_fps), (actual_w, actual_h))

    stats["cam_video"] = video_path
    frame_count = 0

    try:
        with open(ts_path, "w") as ts_file:
            ts_file.write("# frame_id,unix_timestamp,datetime\n")

            while running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                t_unix = time.time()
                t_human = datetime.datetime.now().strftime("%H:%M:%S.%f")

                writer.write(frame)
                ts_file.write(f"{frame_count},{t_unix:.6f},{t_human}\n")

                frame_count += 1
                stats["cam_count"] = frame_count

    finally:
        cap.release()
        writer.release()


def main():
    parser = argparse.ArgumentParser(description="Simultaneous Binary CSI + Camera Collector")
    parser.add_argument("-p", "--port", required=True, help="CSI receiver serial port")
    parser.add_argument("-b", "--baud", type=int, default=921600, help="Baud rate")
    parser.add_argument("--session", default=None, help="Session ID")
    parser.add_argument("--duration", type=int, default=0, help="Duration in seconds (0=unlimited)")
    parser.add_argument("--no-camera", action="store_true", help="CSI only, no camera")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--fps", type=int, default=20, help="Camera FPS")
    parser.add_argument("--width", type=int, default=1280, help="Camera width")
    parser.add_argument("--height", type=int, default=720, help="Camera height")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args = parser.parse_args()

    global running

    session_id = args.session or time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
    os.makedirs(out_dir, exist_ok=True)

    stats = {
        "csi_count": 0,
        "csi_rssi": 0,
        "csi_drops": 0,
        "csi_bad": 0,
        "cam_count": 0,
        "csi_file": "",
        "cam_video": "",
        "cam_res": "",
        "cam_error": None,
        "n_sub": N_SUB,
    }

    print(f"╔{'═'*58}╗")
    print(f"║  Binary CSI + Camera Collector                           ║")
    print(f"╠{'═'*58}╣")
    print(f"║  Session:  {session_id:<46}║")
    print(f"║  CSI port: {args.port} @ {args.baud:<33}║")
    if not args.no_camera:
        print(f"║  Camera:   index {args.camera} @ {args.fps} fps{' '*(26 - len(str(args.fps)))}║")
    else:
        print(f"║  Camera:   disabled                                      ║")
    print(f"║  Subcarriers: {N_SUB} (fixed, amplitude-only)               ║")
    print(f"║  Output:   {out_dir[:46]:<46}║")
    print(f"╠{'═'*58}╣")
    print(f"║  Press Ctrl+C to stop recording                          ║")
    print(f"╚{'═'*58}╝\n")

    threads = []

    csi_t = threading.Thread(
        target=csi_thread,
        args=(args.port, args.baud, session_id, out_dir, stats),
        daemon=True,
    )
    csi_t.start()
    threads.append(("CSI", csi_t))

    if not args.no_camera:
        cam_t = threading.Thread(
            target=camera_thread,
            args=(args.camera, args.fps, args.width, args.height, session_id, out_dir, stats),
            daemon=True,
        )
        cam_t.start()
        threads.append(("Camera", cam_t))

    start_time = time.time()
    try:
        while running:
            if args.duration > 0 and (time.time() - start_time) > args.duration:
                running = False
                break

            time.sleep(1)
            elapsed = time.time() - start_time
            csi_rate = stats["csi_count"] / elapsed if elapsed > 0 else 0

            cam_info = ""
            if not args.no_camera:
                if stats["cam_error"]:
                    cam_info = f" │ Camera: {stats['cam_error']}"
                else:
                    cam_info = f" │ Cam: {stats['cam_count']} frames"
                    if stats["cam_res"]:
                        cam_info += f" ({stats['cam_res']})"

            print(
                f"  [{elapsed:6.0f}s] CSI: {stats['csi_count']} pkts "
                f"({csi_rate:.1f}/s, RSSI:{stats['csi_rssi']}, "
                f"drops:{stats['csi_drops']}, bad:{stats['csi_bad']}){cam_info}"
            )

    except KeyboardInterrupt:
        running = False
        print("\n  Stopping...")

    for name, t in threads:
        t.join(timeout=3)

    elapsed = time.time() - start_time
    csi_rate = stats["csi_count"] / elapsed if elapsed > 0 else 0
    print(f"\n  ── Results ──")
    print(f"  Duration:    {elapsed:.1f}s")
    print(f"  CSI packets: {stats['csi_count']} ({stats['n_sub']} subcarriers, {csi_rate:.1f} Hz)")
    print(f"  CSI drops:   {stats['csi_drops']}  bad_frames: {stats['csi_bad']}")
    if stats["csi_file"]:
        print(f"  CSI file:    {stats['csi_file']}")
    if not args.no_camera and stats["cam_video"]:
        print(f"  Video:       {stats['cam_video']}")
        print(f"  Frames:      {stats['cam_count']}")
    print(f"\n  Next steps:")
    print(f"    python3 scripts/detect_video.py --session {session_id}")
    print(f"    python3 scripts/sync_data.py --session {session_id}")
    print(f"    python3 scripts/filter_data.py --session {session_id}")


if __name__ == "__main__":
    main()
