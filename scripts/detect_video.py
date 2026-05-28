#!/usr/bin/env python3
"""
Phase 2: Run YOLO person detection on saved video.
Reads the video + timestamp files from collect_camera.py and produces camera_raw CSV.

Follows wifiperson approach: collect raw video first, detect offline.

CSV schema:
    timestamp, session_id, frame_id, box_x1, box_y1, box_x2, box_y2,
    center_x, center_y, confidence, person_present

center_x, center_y are normalized 0-1 (resolution-independent).

Usage:
    python3 detect_video.py --session living_room_01
    python3 detect_video.py --session living_room_01 --model yolov8n.pt --conf 0.7
"""

import os
import argparse
import time

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


def load_timestamps(ts_path):
    """Load frame_id → unix_timestamp mapping from VideoTimestamp file."""
    timestamps = {}
    with open(ts_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            frame_id = int(parts[0])
            unix_ts = float(parts[1])
            timestamps[frame_id] = unix_ts
    return timestamps


def main():
    parser = argparse.ArgumentParser(description="YOLO Person Detection on Saved Video")
    parser.add_argument("--session", required=True, help="Session ID")
    parser.add_argument("--data-dir", default=None, help="Data root directory")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.5, help="Min confidence threshold")
    args = parser.parse_args()

    if not HAS_CV2:
        print("Error: pip install opencv-python")
        return
    if not HAS_YOLO:
        print("Error: pip install ultralytics")
        return

    base = args.data_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data")
    raw_dir = os.path.join(base, "raw")

    video_path = os.path.join(raw_dir, f"video_{args.session}.avi")
    ts_path = os.path.join(raw_dir, f"video_timestamps_{args.session}.txt")
    out_path = os.path.join(raw_dir, f"camera_raw_{args.session}.csv")

    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        return
    if not os.path.exists(ts_path):
        print(f"Error: Timestamps not found: {ts_path}")
        return

    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"  Device: {device}")

    timestamps = load_timestamps(ts_path)
    model = YOLO(args.model)

    cap = cv2.VideoCapture(video_path)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"YOLO Person Detector")
    print(f"  Session: {args.session}")
    print(f"  Video:   {video_path} ({frame_w}x{frame_h}, {total_frames} frames)")
    print(f"  Model:   {args.model}")
    print(f"  Output:  {out_path}\n")

    header = [
        "timestamp", "session_id", "frame_id",
        "box_x1", "box_y1", "box_x2", "box_y2",
        "center_x", "center_y", "confidence", "person_present"
    ]

    frame_id = 0
    detections = 0
    start = time.time()

    with open(out_path, "w") as f:
        f.write(",".join(header) + "\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            ts = timestamps.get(frame_id, 0.0)
            results = model(frame, verbose=False, conf=args.conf, device=device)

            person_found = False
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    if cls != 0:  # 0 = person in COCO
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])

                    # Normalize center to 0-1
                    cx = ((x1 + x2) / 2) / frame_w
                    cy = ((y1 + y2) / 2) / frame_h

                    row = [
                        f"{ts:.6f}", args.session, str(frame_id),
                        f"{x1:.0f}", f"{y1:.0f}", f"{x2:.0f}", f"{y2:.0f}",
                        f"{cx:.4f}", f"{cy:.4f}", f"{conf:.3f}", "1"
                    ]
                    f.write(",".join(row) + "\n")
                    person_found = True
                    detections += 1

            if not person_found:
                row = [
                    f"{ts:.6f}", args.session, str(frame_id),
                    "0", "0", "0", "0", "0", "0", "0", "0"
                ]
                f.write(",".join(row) + "\n")

            frame_id += 1
            if frame_id % 100 == 0:
                elapsed = time.time() - start
                print(f"  {frame_id}/{total_frames} frames | {detections} persons | {frame_id/elapsed:.0f} fps")

    cap.release()
    elapsed = time.time() - start
    print(f"\n  Done. {frame_id} frames, {detections} person detections in {elapsed:.1f}s")
    print(f"  Output: {out_path}")


if __name__ == "__main__":
    main()
