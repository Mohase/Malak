"""
Generate binary person masks for each extracted frame using YOLO segmentation.

Usage:
    python scripts/generate_person_masks.py
    python scripts/generate_person_masks.py --frames frames --model yolov8n-seg.pt
    python scripts/generate_person_masks.py --frames frames --model yolo11n-seg.pt --conf 0.4
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# YOLO class ID for "person"
PERSON_CLASS_ID = 0
MASK_64_SIZE = (64, 64)


def parse_args():
    p = argparse.ArgumentParser(description="Generate person segmentation masks")
    p.add_argument("--frames", default="frames", help="Input frames directory")
    p.add_argument("--masks", default="masks", help="Output masks directory")
    p.add_argument("--masks-64", default="masks_64", help="Output 64x64 masks directory")
    p.add_argument("--overlays", default="overlays", help="Output overlay directory")
    p.add_argument(
        "--model",
        default="yolov8n-seg.pt",
        help="YOLO segmentation model (auto-downloaded if missing)",
    )
    p.add_argument(
        "--conf", type=float, default=0.35, help="Detection confidence threshold"
    )
    p.add_argument(
        "--device", default="", help="Device: '' for auto, 'cpu', '0' for GPU 0"
    )
    return p.parse_args()


def load_frame_list(frames_dir):
    """Return sorted list of image paths in the frames directory."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted(
        f for f in os.listdir(frames_dir) if os.path.splitext(f)[1].lower() in exts
    )
    if not files:
        sys.exit(f"[ERROR] No image files found in: {frames_dir}")
    return [os.path.join(frames_dir, f) for f in files]


def build_person_mask(result, frame_h, frame_w):
    """
    Extract all person detections from a YOLO result and merge into one binary mask.
    Returns (mask_binary, num_persons) where mask_binary is uint8 0/255.
    """
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    num_persons = 0

    if result.masks is None:
        return mask, 0

    classes = result.boxes.cls.cpu().numpy().astype(int)

    for idx, cls_id in enumerate(classes):
        if cls_id != PERSON_CLASS_ID:
            continue
        num_persons += 1

        # YOLO mask is float32 [0,1] at the model's internal resolution
        seg_mask = result.masks.data[idx].cpu().numpy()  # H x W, float [0,1]

        # Resize to frame resolution
        seg_resized = cv2.resize(
            seg_mask, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR
        )
        mask = np.logical_or(mask, seg_resized > 0.5).astype(np.uint8) * 255

    return mask, num_persons


def make_overlay(frame_bgr, mask):
    """Blend the binary mask (green tint) over the original frame."""
    overlay = frame_bgr.copy()
    green = np.zeros_like(frame_bgr)
    green[:, :, 1] = mask  # green channel = mask
    overlay = cv2.addWeighted(overlay, 0.7, green, 0.3, 0)
    # Draw contours for clarity
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    return overlay


def generate_masks(frames_dir, masks_dir, masks_64_dir, overlays_dir, model_name, conf, device):
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(masks_64_dir, exist_ok=True)
    os.makedirs(overlays_dir, exist_ok=True)
    os.makedirs("metadata", exist_ok=True)

    frame_paths = load_frame_list(frames_dir)
    print(f"Found {len(frame_paths)} frames in '{frames_dir}'")

    # Load YOLO model (downloads automatically on first run)
    print(f"Loading model: {model_name}")
    model = YOLO(model_name)
    if device:
        model.to(device)

    results_log = []

    for frame_path in tqdm(frame_paths, desc="Generating masks", unit="frame"):
        frame_name = os.path.splitext(os.path.basename(frame_path))[0]
        # e.g. frame_000001 → mask_000001.png
        mask_name = frame_name.replace("frame_", "mask_") + ".png"
        overlay_name = frame_name.replace("frame_", "overlay_") + ".jpg"

        mask_path = os.path.join(masks_dir, mask_name)
        mask_64_path = os.path.join(masks_64_dir, mask_name)
        overlay_path = os.path.join(overlays_dir, overlay_name)

        frame_bgr = cv2.imread(frame_path)
        if frame_bgr is None:
            print(f"[WARN] Could not read: {frame_path}")
            continue
        h, w = frame_bgr.shape[:2]

        # Run inference (verbose=False to suppress per-frame logs)
        results = model(frame_path, conf=conf, verbose=False)
        result = results[0]

        mask, num_persons = build_person_mask(result, h, w)

        # Save full-resolution binary mask
        cv2.imwrite(mask_path, mask)

        # Save 64x64 mask
        mask_64 = cv2.resize(mask, MASK_64_SIZE, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(mask_64_path, mask_64)

        # Save overlay preview
        overlay = make_overlay(frame_bgr, mask)
        cv2.imwrite(overlay_path, overlay)

        results_log.append(
            {
                "frame_path": frame_path.replace("\\", "/"),
                "mask_path": mask_path.replace("\\", "/"),
                "mask_64_path": mask_64_path.replace("\\", "/"),
                "overlay_path": overlay_path.replace("\\", "/"),
                "person_detected": num_persons > 0,
                "num_persons": num_persons,
            }
        )

    # Save intermediate results for build_metadata.py to merge
    out_json = os.path.join("metadata", "mask_results.json")
    with open(out_json, "w") as f:
        json.dump(results_log, f, indent=2)

    detected = sum(1 for r in results_log if r["person_detected"])
    print(f"\nDone. {detected}/{len(results_log)} frames contain a person.")
    print(f"Results -> {out_json}")


def main():
    args = parse_args()
    generate_masks(
        frames_dir=args.frames,
        masks_dir=args.masks,
        masks_64_dir=args.masks_64,
        overlays_dir=args.overlays,
        model_name=args.model,
        conf=args.conf,
        device=args.device,
    )


if __name__ == "__main__":
    main()
