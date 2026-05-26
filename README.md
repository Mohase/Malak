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
