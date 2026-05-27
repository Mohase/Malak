#!/usr/bin/env python3
"""
Camera Data Collector — Records video + per-frame timestamps.
Follows the wifiperson approach: record raw video first, run detection offline.
Both this script and collect_csi.py use the same system clock for sync.

Phase 1 (this script): Record video.avi + VideoTimestamp.txt
Phase 2 (detect_video.py): Run YOLO on saved video → camera_raw_{session}.csv

Usage:
    python3 collect_camera.py --session living_room_01
    python3 collect_camera.py --session living_room_01 --camera 0 --fps 20 --duration 300
"""

import os
import sys
import time
import datetime
import argparse

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def main():
    parser = argparse.ArgumentParser(description="Camera Recorder with Timestamps")
    parser.add_argument("--session", default=None, help="Session ID")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--fps", type=int, default=20, help="Target FPS")
    parser.add_argument("--width", type=int, default=1280, help="Frame width")
    parser.add_argument("--height", type=int, default=720, help="Frame height")
    parser.add_argument("--duration", type=int, default=0, help="Duration in seconds (0=unlimited)")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args = parser.parse_args()

    if not HAS_CV2:
        print("Error: OpenCV not installed. Run: pip install opencv-python")
        return

    session_id = args.session or time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
    os.makedirs(out_dir, exist_ok=True)

    video_path = os.path.join(out_dir, f"video_{session_id}.avi")
    timestamp_path = os.path.join(out_dir, f"video_timestamps_{session_id}.txt")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    writer = cv2.VideoWriter(video_path, fourcc, int(actual_fps), (actual_w, actual_h))

    print(f"Camera Recorder")
    print(f"  Session:    {session_id}")
    print(f"  Camera:     {args.camera} ({actual_w}x{actual_h} @ {actual_fps} FPS)")
    print(f"  Video:      {video_path}")
    print(f"  Timestamps: {timestamp_path}")
    if args.duration > 0:
        print(f"  Duration:   {args.duration}s")
    print(f"  Press Ctrl+C to stop\n")

    frame_count = 0
    start_time = time.time()

    try:
        with open(timestamp_path, "w") as ts_file:
            # Write header: unix_timestamp and human-readable datetime per frame
            ts_file.write("# frame_id, unix_timestamp, datetime\n")

            while cap.isOpened():
                if args.duration > 0 and (time.time() - start_time) > args.duration:
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                # Timestamp using system clock — same clock as collect_csi.py
                t_unix = time.time()
                t_human = datetime.datetime.now().strftime("%H:%M:%S.%f")

                writer.write(frame)
                ts_file.write(f"{frame_count},{t_unix:.6f},{t_human}\n")

                frame_count += 1
                if frame_count % 100 == 0:
                    elapsed = time.time() - start_time
                    print(f"  {frame_count} frames | {elapsed:.0f}s | {frame_count/elapsed:.1f} fps")

    except KeyboardInterrupt:
        print("\n  Stopping...")
    finally:
        cap.release()
        writer.release()
        elapsed = time.time() - start_time
        print(f"\n  Done. {frame_count} frames in {elapsed:.1f}s → {video_path}")


if __name__ == "__main__":
    main()
