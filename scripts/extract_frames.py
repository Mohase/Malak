"""
Extract frames from a video file, with optional FPS downsampling.

Usage:
    python scripts/extract_frames.py --video videos/input.mp4
    python scripts/extract_frames.py --video videos/input.mp4 --target-fps 10
"""

import argparse
import csv
import json
import os
import sys

import cv2
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description="Extract frames from a video")
    p.add_argument("--video", default="videos/input.mp4", help="Input video path")
    p.add_argument("--output-dir", default="frames", help="Output directory for frames")
    p.add_argument(
        "--target-fps",
        type=float,
        default=None,
        help="Target FPS (default: use video native FPS)",
    )
    p.add_argument(
        "--format", default="jpg", choices=["jpg", "png"], help="Output image format"
    )
    return p.parse_args()


def extract_frames(video_path, output_dir, target_fps=None, fmt="jpg"):
    if not os.path.isfile(video_path):
        sys.exit(f"[ERROR] Video not found: {video_path}")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("metadata", exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Determine how many native frames to skip between each saved frame
    if target_fps and target_fps < native_fps:
        frame_interval = native_fps / target_fps
    else:
        frame_interval = 1.0  # save every frame

    print(f"Video     : {video_path}")
    print(f"Native FPS: {native_fps:.2f}  |  Total frames: {total_frames}")
    print(f"Target FPS: {target_fps or native_fps:.2f}  |  Interval: {frame_interval:.2f}")
    print(f"Resolution: {width}x{height}")

    records = []
    saved_count = 0
    native_idx = 0
    next_save_at = 0.0  # next native frame index we should save

    with tqdm(total=total_frames, unit="frame", desc="Extracting") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if native_idx >= next_save_at:
                saved_count += 1
                timestamp_sec = native_idx / native_fps if native_fps > 0 else 0.0
                filename = f"frame_{saved_count:06d}.{fmt}"
                out_path = os.path.join(output_dir, filename)
                cv2.imwrite(out_path, frame)

                records.append(
                    {
                        "frame_id": saved_count,
                        "native_frame_idx": native_idx,
                        "timestamp_sec": round(timestamp_sec, 4),
                        "frame_path": out_path.replace("\\", "/"),
                        "width": width,
                        "height": height,
                    }
                )
                next_save_at += frame_interval

            native_idx += 1
            pbar.update(1)

    cap.release()

    # Save frame timestamps to metadata
    csv_path = os.path.join("metadata", "frames.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    # Save video info JSON for use by other scripts
    info = {
        "video_path": video_path,
        "native_fps": native_fps,
        "target_fps": target_fps or native_fps,
        "total_native_frames": total_frames,
        "saved_frames": saved_count,
        "width": width,
        "height": height,
        "frame_format": fmt,
    }
    with open(os.path.join("metadata", "video_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nSaved {saved_count} frames -> {output_dir}/")
    print(f"Metadata   -> {csv_path}")


def main():
    args = parse_args()
    extract_frames(
        video_path=args.video,
        output_dir=args.output_dir,
        target_fps=args.target_fps,
        fmt=args.format,
    )


if __name__ == "__main__":
    main()
