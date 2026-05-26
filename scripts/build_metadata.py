"""
Merge frame timestamps with mask results into a single labels.csv.

Must be run after extract_frames.py and generate_person_masks.py.

Usage:
    python scripts/build_metadata.py
    python scripts/build_metadata.py --metadata metadata --video videos/input.mp4
"""

import argparse
import csv
import json
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Build metadata CSV from frame + mask results")
    p.add_argument("--metadata", default="metadata", help="Metadata directory")
    p.add_argument("--video", default="videos/input.mp4", help="Source video path")
    p.add_argument("--output", default="metadata/labels.csv", help="Output CSV path")
    return p.parse_args()


def load_json(path, label):
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] Missing {label}: {path}\n  Run the required script first.")
    with open(path) as f:
        return json.load(f)


def load_csv(path, label):
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] Missing {label}: {path}\n  Run extract_frames.py first.")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build_metadata(metadata_dir, video_path, output_path):
    frames_csv = os.path.join(metadata_dir, "frames.csv")
    mask_json = os.path.join(metadata_dir, "mask_results.json")

    frame_rows = load_csv(frames_csv, "frames.csv")
    mask_rows = load_json(mask_json, "mask_results.json")

    # Index mask results by frame_path for fast lookup
    mask_by_frame = {r["frame_path"]: r for r in mask_rows}

    # Determine which video was used
    video_info_path = os.path.join(metadata_dir, "video_info.json")
    if os.path.isfile(video_info_path):
        with open(video_info_path) as f:
            video_info = json.load(f)
        src_video = video_info.get("video_path", video_path)
    else:
        src_video = video_path

    output_rows = []
    unmatched = 0

    for fr in frame_rows:
        fp = fr["frame_path"]
        mr = mask_by_frame.get(fp)

        if mr is None:
            # Frame was extracted but mask was not generated
            unmatched += 1
            output_rows.append(
                {
                    "frame_id": fr["frame_id"],
                    "timestamp_sec": fr["timestamp_sec"],
                    "frame_path": fp,
                    "mask_path": "",
                    "mask_64_path": "",
                    "overlay_path": "",
                    "person_detected": False,
                    "num_persons": 0,
                    "video_path": src_video,
                }
            )
        else:
            output_rows.append(
                {
                    "frame_id": fr["frame_id"],
                    "timestamp_sec": fr["timestamp_sec"],
                    "frame_path": fp,
                    "mask_path": mr["mask_path"],
                    "mask_64_path": mr["mask_64_path"],
                    "overlay_path": mr["overlay_path"],
                    "person_detected": mr["person_detected"],
                    "num_persons": mr["num_persons"],
                    "video_path": src_video,
                }
            )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fieldnames = [
        "frame_id",
        "timestamp_sec",
        "frame_path",
        "mask_path",
        "mask_64_path",
        "overlay_path",
        "person_detected",
        "num_persons",
        "video_path",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    total = len(output_rows)
    detected = sum(1 for r in output_rows if r["person_detected"])
    print(f"Labels CSV : {output_path}")
    print(f"Total rows : {total}")
    print(f"Person detected: {detected} / {total} frames ({100*detected//total if total else 0}%)")
    if unmatched:
        print(f"[WARN] {unmatched} frames had no matching mask (run generate_person_masks.py)")


def main():
    args = parse_args()
    build_metadata(
        metadata_dir=args.metadata,
        video_path=args.video,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
