#!/usr/bin/env python3
"""
Run YOLO person detection over a recorded video -> per-frame positions.

Detection runs offline, after recording, on purpose. Running YOLO live would
steal CPU from the CSI reader threads and add unpredictable latency to the
frame timestamps -- the very thing the whole sync scheme depends on.

Each detection is joined to that frame's recorded timestamp, so positions carry
real host-clock times rather than frame numbers.

Output (data/raw/det_{session}.npz):
    frame_id      int64   (N,)     index into the video
    host_ts       float64 (N,)     host clock, copied from cam_{session}.npz
    present       bool    (N,)     was a person detected
    cx, cy        float32 (N,)     box centre, normalised 0-1 (NaN when absent)
    x1,y1,x2,y2   float32 (N,)     box corners, normalised 0-1
    conf          float32 (N,)     detection confidence (0 when absent)
    meta          JSON string

Normalised coordinates keep the labels independent of resolution, so changing
camera settings later does not invalidate earlier sessions.

Usage:
    python3 BSC/detect_video.py -s walking_01
    python3 BSC/detect_video.py -s walking_01 --model yolov8x.pt --conf 0.5
"""

import argparse
import json
import os
import sys
import time

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("opencv is required:  pip install opencv-python")

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("ultralytics is required:  pip install ultralytics")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "raw")
PERSON_CLASS = 0            # COCO class id for "person"


def main():
    ap = argparse.ArgumentParser(description="YOLO person detection over recorded video.")
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "yolov8n.pt"),
                    help="YOLO weights (default yolov8n.pt; yolov8x.pt is slower "
                         "but more accurate)")
    ap.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    ap.add_argument("-o", "--output-dir", default=DEFAULT_OUT)
    ap.add_argument("--stride", type=int, default=1,
                    help="Process every Nth frame (default 1 = all)")
    args = ap.parse_args()

    vid_path = os.path.join(args.output_dir, f"cam_{args.session}.mp4")
    ts_path = os.path.join(args.output_dir, f"cam_{args.session}.npz")
    out_path = os.path.join(args.output_dir, f"det_{args.session}.npz")

    for p in (vid_path, ts_path):
        if not os.path.exists(p):
            sys.exit(f"not found: {p}\nRecord it first with collect_camera.py")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} already exists -- remove it to re-run detection")

    cam = np.load(ts_path, allow_pickle=True)
    stamps = cam["host_ts"]
    cam_meta = json.loads(str(cam["meta"]))

    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        sys.exit(f"could not open {vid_path}")
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # The timestamp file is the authority on how many frames were captured.
    # A mismatch means the video and stamps disagree, which would misalign every
    # label -- worth saying loudly rather than silently truncating.
    if abs(n_video - len(stamps)) > 2:
        print(f"  WARNING: video reports {n_video} frames but {len(stamps)} "
              f"timestamps were recorded.")
        print(f"  Using the smaller count; check the session if the gap is large.")
    n = min(n_video, len(stamps)) if n_video > 0 else len(stamps)

    model = YOLO(args.model)

    print("YOLO Person Detection")
    print(f"  Session  {args.session}")
    print(f"  Video    {vid_path}")
    print(f"  Model    {os.path.basename(args.model)}  (conf {args.conf})")
    print(f"  Frames   {n}")
    print()

    frame_ids, present = [], []
    cx, cy = [], []
    x1s, y1s, x2s, y2s, confs = [], [], [], [], []

    t0 = time.time()
    idx = 0
    processed = 0
    while idx < n:
        ok, frame = cap.read()
        if not ok:
            break
        if args.stride > 1 and idx % args.stride:
            idx += 1
            continue

        h, w = frame.shape[:2]
        res = model.predict(frame, classes=[PERSON_CLASS], conf=args.conf,
                            verbose=False)[0]

        frame_ids.append(idx)
        if len(res.boxes):
            # Most confident person wins. These sessions have a single subject;
            # if that changes, this is the line to revisit.
            b = res.boxes[int(np.argmax(res.boxes.conf.cpu().numpy()))]
            X1, Y1, X2, Y2 = b.xyxy[0].cpu().numpy()
            present.append(True)
            x1s.append(X1 / w); y1s.append(Y1 / h)
            x2s.append(X2 / w); y2s.append(Y2 / h)
            cx.append((X1 + X2) / 2 / w)
            cy.append((Y1 + Y2) / 2 / h)
            confs.append(float(b.conf[0]))
        else:
            present.append(False)
            for lst in (x1s, y1s, x2s, y2s, cx, cy):
                lst.append(np.nan)
            confs.append(0.0)

        idx += 1
        processed += 1
        if processed % 200 == 0:
            el = time.time() - t0
            rate = processed / el
            eta = (n - idx) / rate / args.stride if rate else 0
            det = 100.0 * np.mean(present)
            print(f"  {idx}/{n} frames | {rate:.1f} fps | "
                  f"{det:.0f}% with person | ETA {eta/60:.1f} min")

    cap.release()

    if not frame_ids:
        sys.exit("no frames processed")

    fid = np.array(frame_ids, dtype=np.int64)
    det_rate = float(np.mean(present))

    meta = {
        "session": args.session,
        "model": os.path.basename(args.model),
        "conf_threshold": args.conf,
        "stride": args.stride,
        "frames_processed": len(fid),
        "detection_rate": round(det_rate, 4),
        "camera_meta": cam_meta,
        "processing_s": round(time.time() - t0, 1),
    }

    np.savez_compressed(
        out_path,
        frame_id=fid,
        host_ts=stamps[fid],
        present=np.array(present, dtype=bool),
        cx=np.array(cx, dtype=np.float32),
        cy=np.array(cy, dtype=np.float32),
        x1=np.array(x1s, dtype=np.float32),
        y1=np.array(y1s, dtype=np.float32),
        x2=np.array(x2s, dtype=np.float32),
        y2=np.array(y2s, dtype=np.float32),
        conf=np.array(confs, dtype=np.float32),
        meta=np.array(json.dumps(meta, indent=2)),
    )

    print("\n" + "=" * 58)
    print(f"  frames processed  {len(fid)}")
    print(f"  person detected   {100*det_rate:.1f}% of frames")
    print(f"  took              {(time.time()-t0)/60:.1f} min")
    if det_rate < 0.5:
        print("\n  NOTE: person found in under half the frames. If the subject was")
        print("        present throughout, lower --conf or try --model yolov8x.pt.")
    print(f"\n  Written to {out_path}")
    print("=" * 58 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
