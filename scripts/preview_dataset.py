"""
Preview random samples from the labeled dataset (frame + mask + overlay).

Usage:
    python scripts/preview_dataset.py
    python scripts/preview_dataset.py --csv metadata/labels.csv --n 6
    python scripts/preview_dataset.py --csv metadata/labels.csv --n 6 --only-persons
"""

import argparse
import csv
import os
import random
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Preview dataset samples")
    p.add_argument("--csv", default="metadata/labels.csv", help="Labels CSV path")
    p.add_argument("--n", type=int, default=6, help="Number of samples to show")
    p.add_argument(
        "--only-persons",
        action="store_true",
        help="Only show frames where a person was detected",
    )
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    return p.parse_args()


def load_labels(csv_path, only_persons=False):
    if not os.path.isfile(csv_path):
        sys.exit(f"[ERROR] Labels CSV not found: {csv_path}\n  Run build_metadata.py first.")
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if only_persons:
        rows = [r for r in rows if r["person_detected"] == "True"]
    return rows


def read_bgr(path):
    """Read an image and convert BGR→RGB for matplotlib."""
    if not path or not os.path.isfile(path):
        return None
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preview(csv_path, n, only_persons, seed):
    rows = load_labels(csv_path, only_persons)
    if not rows:
        sys.exit("[ERROR] No matching rows in CSV.")

    if seed is not None:
        random.seed(seed)

    samples = random.sample(rows, min(n, len(rows)))
    cols = 3  # frame | mask | overlay
    fig, axes = plt.subplots(len(samples), cols, figsize=(14, 4 * len(samples)))

    # Handle single-row edge case
    if len(samples) == 1:
        axes = [axes]

    col_titles = ["Frame", "Mask", "Overlay"]

    for row_idx, row in enumerate(samples):
        frame_img = read_bgr(row["frame_path"])
        mask_img = read_bgr(row["mask_path"])
        overlay_img = read_bgr(row["overlay_path"])

        images = [frame_img, mask_img, overlay_img]
        label = (
            f"#{row['frame_id']}  t={row['timestamp_sec']}s  "
            f"persons={row['num_persons']}"
        )

        for col_idx, (img, title) in enumerate(zip(images, col_titles)):
            ax = axes[row_idx][col_idx]
            if img is not None:
                ax.imshow(img, cmap="gray" if col_idx == 1 else None)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
                ax.set_facecolor("#222")

            if row_idx == 0:
                ax.set_title(title, fontsize=12, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=8, rotation=0, labelpad=120, va="center")
            ax.axis("off")

    plt.suptitle(
        f"Dataset Preview  —  {len(samples)} random samples"
        + (" (persons only)" if only_persons else ""),
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.show()

    # Also print a text summary
    print(f"\nShowing {len(samples)} samples from {len(rows)} total rows")
    for r in samples:
        print(
            f"  frame={r['frame_id']:>6}  t={r['timestamp_sec']:>8}s  "
            f"persons={r['num_persons']}  detected={r['person_detected']}"
        )


def main():
    args = parse_args()
    preview(
        csv_path=args.csv,
        n=args.n,
        only_persons=args.only_persons,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
