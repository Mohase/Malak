# WiFi CSI Human Perception — Video Labeling Pipeline

Generates binary person masks from video frames using YOLO segmentation.
These labeled frames will later be synchronized with CSI windows for model training.

## Pipeline overview

```
videos/input.mp4
    │
    ▼  extract_frames.py
frames/frame_000001.jpg  ...
metadata/frames.csv
    │
    ▼  generate_person_masks.py
masks/mask_000001.png    ...
masks_64/mask_000001.png ...   (64×64 for model input)
overlays/overlay_000001.jpg ...
metadata/mask_results.json
    │
    ▼  build_metadata.py
metadata/labels.csv
    │
    ▼  preview_dataset.py
(matplotlib window showing samples)
```

## Setup (Windows PowerShell)

```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

> First run of `generate_person_masks.py` auto-downloads the YOLO weights (~6 MB for yolov8n-seg).

## Step 1 — Extract frames

```powershell
# Extract all frames at native FPS
python scripts/extract_frames.py --video videos/input.mp4

# Extract at 10 FPS (recommended for most recordings)
python scripts/extract_frames.py --video videos/input.mp4 --target-fps 10

# Extract at 5 FPS, save as PNG
python scripts/extract_frames.py --video videos/input.mp4 --target-fps 5 --format png
```

Outputs:
- `frames/frame_000001.jpg` ...
- `metadata/frames.csv`
- `metadata/video_info.json`

## Step 2 — Generate person masks

```powershell
# Default: yolov8n-seg (fastest, good quality)
python scripts/generate_person_masks.py

# Specify model and confidence threshold
python scripts/generate_person_masks.py --model yolov8n-seg.pt --conf 0.4

# Use larger model for better accuracy
python scripts/generate_person_masks.py --model yolov8m-seg.pt

# Use YOLO11 (latest generation)
python scripts/generate_person_masks.py --model yolo11n-seg.pt

# Use GPU (if available)
python scripts/generate_person_masks.py --device 0
```

Outputs:
- `masks/mask_000001.png` — full-resolution binary mask (white = person)
- `masks_64/mask_000001.png` — 64×64 downsampled mask
- `overlays/overlay_000001.jpg` — green overlay preview
- `metadata/mask_results.json`

## Step 3 — Build metadata CSV

```powershell
python scripts/build_metadata.py
```

Output: `metadata/labels.csv`

Columns: `frame_id`, `timestamp_sec`, `frame_path`, `mask_path`, `mask_64_path`,
`overlay_path`, `person_detected`, `num_persons`, `video_path`

## Step 4 — Preview the dataset

```powershell
# Show 6 random samples
python scripts/preview_dataset.py

# Show 12 samples, only frames where a person was detected
python scripts/preview_dataset.py --n 12 --only-persons

# Reproducible preview
python scripts/preview_dataset.py --n 6 --seed 42
```

## Folder structure

```
Malak/
├── videos/          ← put your input.mp4 here
├── frames/          ← extracted frames
├── masks/           ← full-res binary masks
├── masks_64/        ← 64×64 masks (model input size)
├── overlays/        ← green overlay previews
├── metadata/
│   ├── frames.csv
│   ├── video_info.json
│   ├── mask_results.json
│   └── labels.csv   ← final labeled dataset
├── models/          ← YOLO weights stored here (optional)
├── scripts/
│   ├── extract_frames.py
│   ├── generate_person_masks.py
│   ├── build_metadata.py
│   └── preview_dataset.py
├── requirements.txt
└── README.md
```

## Model options

| Model | Size | Speed | Accuracy |
|---|---|---|---|
| `yolov8n-seg.pt` | ~6 MB | Fastest | Good |
| `yolov8s-seg.pt` | ~22 MB | Fast | Better |
| `yolov8m-seg.pt` | ~52 MB | Medium | Best of v8 |
| `yolo11n-seg.pt` | ~5 MB | Fastest | Good (latest) |

## Troubleshooting

| Issue | Fix |
|---|---|
| `No module named 'cv2'` | `pip install opencv-python` |
| `No module named 'ultralytics'` | `pip install ultralytics` |
| Low detection accuracy | Increase `--conf 0.25` or try `yolov8s-seg.pt` |
| Too many false positives | Increase `--conf 0.5` |
| Script not found | Run commands from project root (`Malak/`) |


Malak — Conda setup

This repository contains a small data-processing script that renders a rolling signal to MP4 using Matplotlib.

Quick setup (conda):

1. Create the environment:

   conda env create -f environment.yml

2. Activate it:

   conda activate malak

3. Run the example (from the `data_processing` folder):

   python signal_animation.py

Notes:
- The environment includes `ffmpeg` so Matplotlib can write MP4s via FFMpegWriter.
- If your conda distribution doesn't provide `ffmpeg`, install it via your system package manager (brew on macOS): `brew install ffmpeg`.
