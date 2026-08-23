#!/usr/bin/env python3
"""
Camera recorder -- video plus a timestamp for every single frame.

Run this alongside collect_csi.py. Both use the same host clock, so the two
streams can be aligned afterwards by sync_csi_camera.py.

Two things this does that a naive recorder does not:

  1. Timestamps EVERY frame instead of assuming a constant frame rate.
     Laptop webcams do not deliver constant FPS -- they slow down in dim light
     because exposure lengthens. Counting frames at an assumed 30 fps drifts
     steadily, and over a 30-minute session that drift is larger than the thing
     you are trying to measure.

  2. Refuses to guess which camera to use.
     macOS Continuity Camera makes an iPhone appear as a capture device
     alongside the built-in one, and OpenCV exposes no reliable way to tell
     them apart by index -- the order is not guaranteed between boots. Since
     recording the wrong camera silently invalidates a whole session's ground
     truth, --camera is required and you confirm it visually first.

Outputs (data/raw/):
    cam_{session}.mp4          the video
    cam_{session}.npz          frame_id, host_ts, plus metadata
    cam_{session}_frame0.jpg   first frame, so a wrong camera is obvious

Usage:
    python3 BSC/collect_camera.py --list-cameras       # do this once, look at the previews
    python3 BSC/collect_camera.py -c 0 -s walking_01 -d 1200
"""

import argparse
import json
import os
import signal
import sys
import time

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("opencv is required:  pip install opencv-python")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "raw")

# Measured on the FaceTime HD camera: with only 15 warm-up frames the first
# seconds show frame intervals with std 15-20 ms and spikes to 240 ms. With 40,
# timing settles to std ~2 ms and max ~40 ms. The camera needs this long to
# finish auto-exposure and settle its pipeline, and unsettled timing at the
# start of a session is exactly where the LoS sync fiducial lives.
WARMUP_FRAMES = 40
MAX_PROBE_INDEX = 4

running = True


def handle_sigint(sig, frame):
    global running
    running = False
    print("\n  Stopping...")


signal.signal(signal.SIGINT, handle_sigint)


def list_cameras(out_dir):
    """Probe every index and save a preview frame so the user can identify them."""
    os.makedirs(out_dir, exist_ok=True)
    print("Probing camera indices and saving previews.\n")

    found = 0
    for idx in range(MAX_PROBE_INDEX):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        for _ in range(WARMUP_FRAMES):
            cap.read()
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not ok:
            print(f"  index {idx}: opens but delivers no frames")
            continue

        path = os.path.join(out_dir, f"camera_preview_{idx}.jpg")
        cv2.imwrite(path, frame)
        print(f"  index {idx}: {w}x{h}  ->  {path}")
        found += 1

    if not found:
        print("\n  No cameras delivered frames. On macOS check:")
        print("    System Settings > Privacy & Security > Camera")
        return 1

    print("\n  Open those preview images and see which one shows the room.")
    print("  Then record with:  python3 BSC/collect_camera.py -c <index> -s <session>")
    print("\n  Strongly recommended: turn OFF Continuity Camera on your iPhone")
    print("  (iPhone > Settings > General > AirPlay & Continuity > Continuity Camera).")
    print("  Otherwise the phone can claim an index and shift the built-in camera.")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Record video with per-frame timestamps.")
    ap.add_argument("-c", "--camera", type=int,
                    help="Camera index (required; use --list-cameras first)")
    ap.add_argument("-s", "--session", help="Session name (must match the CSI session)")
    ap.add_argument("-d", "--duration", type=float, default=0,
                    help="Seconds to record (0 = until Ctrl+C)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0,
                    help="Requested FPS. This camera runs at ~30 regardless of what "
                         "is asked; per-frame timestamps are recorded either way "
                         "(default 30)")
    ap.add_argument("-o", "--output-dir", default=DEFAULT_OUT)
    ap.add_argument("--note", default="")
    ap.add_argument("--list-cameras", action="store_true")
    args = ap.parse_args()

    if args.list_cameras:
        return list_cameras(args.output_dir)

    # Required, not defaulted: recording the iPhone instead of the room would
    # silently ruin the session's ground truth.
    if args.camera is None:
        ap.error("--camera is required. Run --list-cameras and look at the previews.")
    if not args.session:
        ap.error("--session is required")

    os.makedirs(args.output_dir, exist_ok=True)
    vid_path = os.path.join(args.output_dir, f"cam_{args.session}.mp4")
    ts_path = os.path.join(args.output_dir, f"cam_{args.session}.npz")
    jpg_path = os.path.join(args.output_dir, f"cam_{args.session}_frame0.jpg")

    for p in (vid_path, ts_path):
        if os.path.exists(p):
            ap.error(f"{p} already exists -- choose another session name")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}. Try --list-cameras.")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    print("Camera Recorder")
    print(f"  Session   {args.session}")
    print(f"  Camera    index {args.camera}")

    # Warm up: early frames fail or arrive badly exposed, and their timestamps
    # would be misleading.
    for _ in range(WARMUP_FRAMES):
        cap.read()

    ok, frame = cap.read()
    if not ok:
        print("  Camera opened but delivers no frames.")
        print("  Check System Settings > Privacy & Security > Camera.")
        cap.release()
        return 1

    h, w = frame.shape[:2]
    cv2.imwrite(jpg_path, frame)
    print(f"  Resolution {w}x{h}")
    print(f"  Video      {vid_path}")
    print(f"  Preview    {jpg_path}  <- CHECK THIS SHOWS THE ROOM")
    if args.duration:
        print(f"  Duration   {args.duration:.0f} s")
    print("\n  Remember: start the session by walking through the TX-RX line of sight.")
    print("  Ctrl+C to stop.\n")

    writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (w, h))
    if not writer.isOpened():
        print("  Could not open the video writer.")
        cap.release()
        return 1

    stamps = []
    started = time.time()
    deadline = started + args.duration if args.duration else float("inf")
    last_print = 0.0
    dropped = 0

    try:
        while running and time.time() < deadline:
            ok, frame = cap.read()
            # Stamp immediately after the read returns, so the timestamp is as
            # close to capture as this layer can get.
            t = time.time()
            if not ok:
                dropped += 1
                if dropped > 100:
                    print("\n  Camera stopped delivering frames -- ending early.")
                    break
                continue

            if frame.shape[0] != h or frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h))

            writer.write(frame)
            stamps.append(t)

            if t - last_print >= 2.0:
                last_print = t
                el = t - started
                print(f"  {el:5.0f}s  {len(stamps):6d} frames  "
                      f"({len(stamps)/el:4.1f} fps avg)")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        writer.release()

    if not stamps:
        print("\n  No frames captured. Nothing written.")
        return 1

    ts = np.array(stamps, dtype=np.float64)
    dt = np.diff(ts) if len(ts) > 1 else np.array([0.0])
    span = ts[-1] - ts[0] if len(ts) > 1 else 0.0

    meta = {
        "session": args.session,
        "note": args.note,
        "camera_index": args.camera,
        "started_unix": started,
        "started_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
        "requested_fps": args.fps,
        "measured_fps": round(len(ts) / span, 2) if span else 0.0,
        "frames": len(ts),
        "duration_s": round(span, 2),
        "width": w,
        "height": h,
        "dropped_reads": dropped,
        "frame_interval_ms": {
            "mean": round(float(dt.mean()) * 1000, 2),
            "std": round(float(dt.std()) * 1000, 2),
            "max": round(float(dt.max()) * 1000, 2),
        },
        "video_path": os.path.basename(vid_path),
    }

    np.savez_compressed(
        ts_path,
        frame_id=np.arange(len(ts), dtype=np.int64),
        host_ts=ts,
        meta=np.array(json.dumps(meta, indent=2)),
    )

    print("\n" + "=" * 58)
    print(f"  frames        {len(ts)}")
    print(f"  duration      {span:.1f} s")
    print(f"  measured fps  {meta['measured_fps']}")
    print(f"  interval      mean {meta['frame_interval_ms']['mean']} ms, "
          f"std {meta['frame_interval_ms']['std']} ms, "
          f"max {meta['frame_interval_ms']['max']} ms")
    if dropped:
        print(f"  dropped reads {dropped}")
    if meta["frame_interval_ms"]["std"] > 50:
        print("  NOTE: frame timing is uneven -- this is why every frame is")
        print("        timestamped rather than assuming a fixed rate.")
    print(f"\n  Video   {vid_path}  ({os.path.getsize(vid_path)/1e6:.1f} MB)")
    print(f"  Stamps  {ts_path}")
    print("=" * 58 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
