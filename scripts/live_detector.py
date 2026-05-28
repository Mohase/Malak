#!/usr/bin/env python3
"""
Real-time CSI person position inference from ESP32 serial port.

Reads binary CSI frames, buffers 3 packets, runs the trained CNN,
smooths predictions through a Kalman filter, and displays an OpenCV window.

Inputs:
    data/models/csi_detector.pt
    ESP32 on serial port (binary CSI1 protocol, same as collect_both.py)

Usage:
    python3 scripts/live_detector.py -p /dev/ttyUSB0 -b 921600
"""

import os
import sys
import argparse
import struct
import signal
import numpy as np
import torch
import torch.nn as nn

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from kalman import kalman_init, kalman_update

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL_PATH = os.path.join(ROOT, "data", "models", "csi_detector.pt")

MAGIC = b"CSI1"
VERSION = 5
N_SUB = 185
EXPECTED_CSI_LEN_BYTES = N_SUB * 2
EXPECTED_FRAME_LEN = 1 + 1 + 4 + 4 + 4 + 1 + 6 + 2 + EXPECTED_CSI_LEN_BYTES

WIN_W, WIN_H = 640, 480
TRAIL_LEN = 30

running = True


def handle_sigint(sig, frame):
    global running
    running = False


signal.signal(signal.SIGINT, handle_sigint)


class CsiDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(30, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(self.net(x))


def parse_binary_payload(payload):
    if len(payload) < 23:
        raise ValueError("frame too short")
    if payload[0] != VERSION:
        raise ValueError(f"unsupported version {payload[0]}")
    if struct.unpack_from("<H", payload, 21)[0] != EXPECTED_CSI_LEN_BYTES:
        raise ValueError("unexpected csi_len")
    amps_u16 = struct.unpack_from(f"<{N_SUB}H", payload, 23)
    return [float(a) for a in amps_u16]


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


def render_frame(trail, sm_cx, sm_cy, conf):
    frame = np.full((WIN_H, WIN_W, 3), 40, dtype=np.uint8)

    for i, (px, py) in enumerate(trail):
        alpha = int(60 + 195 * (i / max(1, len(trail) - 1)))
        cv2.circle(frame, (px, py), 4, (0, alpha, alpha), -1)

    cx_px = int(sm_cx * WIN_W)
    cy_px = int(sm_cy * WIN_H)
    cv2.circle(frame, (cx_px, cy_px), 14, (0, 255, 0), -1)

    bar_x = WIN_W - 24
    bar_top = 20
    bar_bot = WIN_H - 20
    bar_h = bar_bot - bar_top
    filled = int(conf * bar_h)
    cv2.rectangle(frame, (bar_x, bar_top), (bar_x + 16, bar_bot), (80, 80, 80), -1)
    cv2.rectangle(frame, (bar_x, bar_bot - filled), (bar_x + 16, bar_bot), (0, 200, 100), -1)
    cv2.putText(frame, f"{conf:.2f}", (bar_x - 4, bar_bot + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    cv2.putText(frame, f"cx={sm_cx:.3f}  cy={sm_cy:.3f}",
                (10, WIN_H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "Press Q to quit", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1)
    return frame


def load_model(path, device):
    model = CsiDetector().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Real-time CSI person detector")
    parser.add_argument("-p", "--port", required=True, help="Serial port")
    parser.add_argument("-b", "--baud", type=int, default=921600, help="Baud rate")
    args = parser.parse_args()

    if not HAS_SERIAL:
        print("Error: pyserial not installed")
        sys.exit(1)
    if not HAS_CV2:
        print("Error: opencv-python not installed")
        sys.exit(1)
    if not os.path.exists(MODEL_PATH):
        print(f"Error: model not found at {MODEL_PATH}")
        sys.exit(1)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = load_model(MODEL_PATH, device)
    print(f"Loaded model ({device})")

    ks = kalman_init()
    buffer = []
    trail = []

    ser = serial.Serial(args.port, args.baud, timeout=0.05)
    reader = BinaryCsiReader(ser)
    print(f"Listening on {args.port} @ {args.baud}...")

    cv2.namedWindow("CSI Live", cv2.WINDOW_NORMAL)

    try:
        while running:
            try:
                amps = reader.read_frame()
            except (ValueError, struct.error):
                continue
            if amps is None:
                continue

            buffer.append(amps)
            if len(buffer) < 3:
                continue

            window = np.array(buffer[-3:], dtype=np.float32)  # (3, 185)
            buffer.clear()

            Xt = torch.tensor(window[None], dtype=torch.float32).to(device)
            with torch.no_grad():
                out = model(Xt).cpu().numpy()[0]
            raw_cx, raw_cy, conf = float(out[0]), float(out[1]), float(out[2])
            sm_cx, sm_cy = kalman_update(ks, raw_cx, raw_cy, conf)

            print(f"  cx={sm_cx:.3f}  cy={sm_cy:.3f}  conf={conf:.2f}")

            trail.append((int(sm_cx * WIN_W), int(sm_cy * WIN_H)))
            if len(trail) > TRAIL_LEN:
                trail.pop(0)

            frame = render_frame(trail, sm_cx, sm_cy, conf)
            cv2.imshow("CSI Live", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        ser.close()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
