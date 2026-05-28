#!/usr/bin/env python3
"""
Evaluate saved CSI detector and generate overlay video.

Inputs:
    data/models/csi_detector.pt
    data/processed/X_combined.npy, y_combined.npy, ts_combined.npy
    data/raw/video_test_15min_walking.avi  (or mixed, auto-selected by timestamp)

Outputs:
    data/plots/prediction_overlay.mp4

Usage:
    python3 scripts/evaluate_detector.py
"""

import os
import numpy as np
import torch
import torch.nn as nn

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from kalman import kalman_init, kalman_update

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROC_DIR = os.path.join(ROOT, "data", "processed")
RAW_DIR = os.path.join(ROOT, "data", "raw")
MODEL_PATH = os.path.join(ROOT, "data", "models", "csi_detector.pt")
VIDEO_OUT = os.path.join(ROOT, "data", "plots", "prediction_overlay.mp4")
CONF_THRESH = 0.5
W, H = 640, 480

VIDEO_MAP = {
    "walking": os.path.join(RAW_DIR, "video_test_15min_walking.avi"),
    "mixed":   os.path.join(RAW_DIR, "video_test_15min_mixed_movement.avi"),
}
TS_MAP = {
    "walking": os.path.join(RAW_DIR, "video_timestamps_test_15min_walking.txt"),
    "mixed":   os.path.join(RAW_DIR, "video_timestamps_test_15min_mixed_movement.txt"),
}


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


def load_model(path, device):
    model = CsiDetector().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def load_video_timestamps(path):
    ts = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            ts.append(float(parts[1]))
    return np.array(ts)


def load_combined_test():
    X = np.load(os.path.join(PROC_DIR, "X_combined.npy"))
    y = np.load(os.path.join(PROC_DIR, "y_combined.npy"))
    ts = np.load(os.path.join(PROC_DIR, "ts_combined.npy"))
    n = len(X)
    cut = int(0.8 * n)
    return X[cut:], y[cut:], ts[cut:]


def detect_session(ts_test):
    ts_w = np.load(os.path.join(PROC_DIR, "ts_walking.npy"))
    ts_m = np.load(os.path.join(PROC_DIR, "ts_mixed.npy"))
    overlap_w = np.sum((ts_test >= ts_w[0]) & (ts_test <= ts_w[-1]))
    overlap_m = np.sum((ts_test >= ts_m[0]) & (ts_test <= ts_m[-1]))
    session = "mixed" if overlap_m >= overlap_w else "walking"
    print(f"  Test timestamps overlap: walking={overlap_w}, mixed={overlap_m} → using {session} video")
    return session


def draw_frame(frame, gt_cx, gt_cy, raw_cx, raw_cy, sm_cx, sm_cy, conf, mae):
    h, w = frame.shape[:2]
    def to_px(cx, cy):
        return int(cx * w), int(cy * h)

    cv2.circle(frame, to_px(gt_cx, gt_cy), 12, (255, 0, 0), -1)   # blue  = ground truth
    cv2.circle(frame, to_px(raw_cx, raw_cy), 10, (0, 0, 255), -1) # red   = raw prediction
    cv2.circle(frame, to_px(sm_cx, sm_cy), 10, (0, 255, 0), -1)   # green = kalman smoothed

    cv2.putText(frame, f"conf: {conf:.2f}  MAE: {mae:.3f}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, "blue=GT  red=raw  green=kalman",
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return frame


def evaluate_metrics(model, X, y, device):
    Xt = torch.tensor(X, dtype=torch.float16).to(device).float()
    with torch.no_grad():
        pred = model(Xt).cpu().numpy()
    mask = y[:, 2] > CONF_THRESH
    mae_cx = float(np.mean(np.abs(pred[mask, 0] - y[mask, 0]))) if mask.sum() > 0 else float("nan")
    mae_cy = float(np.mean(np.abs(pred[mask, 1] - y[mask, 1]))) if mask.sum() > 0 else float("nan")
    det_acc = float(np.mean((pred[:, 2] > CONF_THRESH) == (y[:, 2] > CONF_THRESH)))
    return pred, mae_cx, mae_cy, det_acc


def main():
    if not HAS_CV2:
        print("Error: opencv-python required for video generation")
        return

    os.makedirs(os.path.join(ROOT, "data", "plots"), exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = load_model(MODEL_PATH, device)
    print(f"Loaded model from {MODEL_PATH}")

    X_test, y_test, ts_test = load_combined_test()
    print(f"Test set: {len(X_test)} windows  ts=[{ts_test[0]:.1f}, {ts_test[-1]:.1f}]")

    pred, mae_cx, mae_cy, det_acc = evaluate_metrics(model, X_test, y_test, device)
    print(f"MAE cx={mae_cx:.4f}  MAE cy={mae_cy:.4f}  Det acc={det_acc*100:.1f}%")

    # Detect which session the test set belongs to and load matching video
    session = detect_session(ts_test)
    video_path = VIDEO_MAP[session]
    ts_path = TS_MAP[session]

    use_real_video = os.path.exists(video_path) and os.path.exists(ts_path)
    if use_real_video:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.0
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or W
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or H
        vid_ts = load_video_timestamps(ts_path)
        print(f"Video: {os.path.basename(video_path)} ({vid_w}x{vid_h} @ {fps:.1f} fps, {len(vid_ts)} frames)")
    else:
        fps, vid_w, vid_h = 29.0, W, H
        vid_ts = None
        print(f"Video/timestamps not found — using blank frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (vid_w, vid_h))

    ks = kalman_init()
    mae_running = 0.0
    count = 0

    for i in range(len(X_test)):
        if use_real_video and vid_ts is not None:
            # Seek to the video frame whose timestamp is closest to this CSI window
            frame_idx = int(np.argmin(np.abs(vid_ts - ts_test[i])))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                frame = np.full((vid_h, vid_w, 3), 128, dtype=np.uint8)
        else:
            frame = np.full((vid_h, vid_w, 3), 128, dtype=np.uint8)

        raw_cx = float(pred[i, 0])
        raw_cy = float(pred[i, 1])
        conf   = float(pred[i, 2])
        sm_cx, sm_cy = kalman_update(ks, raw_cx, raw_cy, conf)
        gt_cx  = float(y_test[i, 0])
        gt_cy  = float(y_test[i, 1])

        if y_test[i, 2] > CONF_THRESH:
            mae_running += abs(raw_cx - gt_cx) + abs(raw_cy - gt_cy)
            count += 1

        mae_now = (mae_running / count / 2) if count > 0 else 0.0
        frame = draw_frame(frame, gt_cx, gt_cy, raw_cx, raw_cy, sm_cx, sm_cy, conf, mae_now)
        writer.write(frame)

        if i % 1000 == 0:
            print(f"  {i}/{len(X_test)} frames written")

    writer.release()
    if use_real_video:
        cap.release()

    print(f"Overlay video saved to {VIDEO_OUT}")


if __name__ == "__main__":
    main()
