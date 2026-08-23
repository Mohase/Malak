#!/usr/bin/env python3
"""
Record CSI and camera together as one session.

Starting the two recorders by hand in separate terminals invites two mistakes
that are only discovered later: mistyping the session name so the streams never
pair up, and forgetting one of them entirely. This starts both with a single
name and reports whether both actually ran.

The camera is started first and given a moment to warm up, so it is already
delivering settled frames before CSI recording begins. Both then run for the
same duration.

Usage:
    python3 BSC/record_session.py -s walk_1rx -d 1500 -p /dev/cu.usbserial-XXXX -c 1
    python3 BSC/record_session.py -s walk_2rx -d 1500 \\
        -p /dev/cu.usbserial-A /dev/cu.usbserial-B -c 1 --note "two RX, subject walking"

    --no-camera   CSI only (empty-room baselines need no ground truth)
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "raw")

# The camera recorder discards 40 warm-up frames (~1.5 s) before its first
# timestamp. Starting it ahead of CSI means the video is already settled when
# the CSI stream begins, so the LoS crossing lands in good data on both sides.
CAMERA_HEAD_START = 3.0

# Guided fiducial. Spoken cues make the still/cross/still marker identical every
# session instead of depending on the operator's timing, and the same clock that
# schedules them records when they happened.
FIDUCIAL_SCRIPT = [
    (0.0,  "stand still"),
    (6.0,  "cross now"),
    (10.0, "stand still"),
    (16.0, "fiducial done"),
]


def say(text):
    """Speak a cue without blocking the schedule."""
    try:
        subprocess.Popen(["say", "-r", "220", text],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:                                        # noqa: BLE001
        pass


def beep():
    try:
        subprocess.Popen(["afplay", "/System/Library/Sounds/Ping.aiff"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:                                        # noqa: BLE001
        pass


def parse_segments(spec):
    """'out_left:120,inside:120' -> [('out_left', 120.0), ('inside', 120.0)]"""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"segment '{part}' must be label:seconds")
        label, secs = part.rsplit(":", 1)
        out.append((label.strip(), float(secs)))
    return out


def pace_cue(i):
    """Alternating inhale/exhale prompt. Spoken, so no clock-watching."""
    say("in" if i % 2 == 0 else "out")


def run_cues(segments, lead_in, prep, t0, record, pace_bpm=0.0):
    """Speak the schedule and record when each segment actually started/ended.

    Times are taken from the same clock the recorders stamp with, so the
    boundaries in the saved file are real observations rather than the plan.
    """
    # Only cues that fit inside the lead-in; a short lead-in would otherwise
    # push "fiducial done" past the start of the first segment.
    for dt, text in [(d, t) for d, t in FIDUCIAL_SCRIPT if d < lead_in]:
        while time.time() < t0 + dt:
            time.sleep(0.02)
        beep()
        say(text)

    t = t0 + lead_in
    for i, (label, dur) in enumerate(segments):
        while time.time() < t:
            time.sleep(0.02)
        start = time.time()
        beep()
        say(f"{label.replace('_', ' ')}. go")
        print(f"\n  >>> SEGMENT {i+1}/{len(segments)}: {label} "
              f"({dur:.0f}s) <<<\n", flush=True)

        if pace_bpm > 0:
            # One breath = one inhale + one exhale, so cues come at twice the
            # breathing rate. The commanded rate becomes exact ground truth:
            # the estimate is compared against a number you set, not against a
            # count someone tried to keep while holding still.
            half = 30.0 / pace_bpm
            n = 0
            nxt = start
            while time.time() < t + dur:
                if time.time() >= nxt:
                    pace_cue(n)
                    n += 1
                    nxt = start + n * half
                time.sleep(0.02)
        else:
            while time.time() < t + dur:
                time.sleep(0.02)
        end = time.time()
        beep()
        record.append({"label": label, "t_start": start, "t_end": end,
                       "planned_s": dur})

        t += dur
        if i < len(segments) - 1:
            nxt = segments[i + 1][0].replace("_", " ")
            say(f"stop. move to {nxt}")
            print(f"  --- {prep:.0f}s to move to {segments[i+1][0]} ---", flush=True)
            t += prep
        else:
            say("session complete")


def main():
    ap = argparse.ArgumentParser(description="Record CSI + camera as one session.")
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("-d", "--duration", type=float,
                    help="Seconds (omit if --segments is given)")
    ap.add_argument("--segments", default=None,
                    help="Segmented run, e.g. 'out_left:120,inside:120,out_right:120'. "
                         "Spoken cues mark each boundary and the real times are saved "
                         "to seg_<session>.npz for splitting later.")
    ap.add_argument("--prep", type=float, default=10.0,
                    help="Seconds between segments to move position (default 10)")
    ap.add_argument("--pace-bpm", type=float, default=0.0,
                    help="Speak in/out prompts at this many breaths per minute "
                         "during each segment. The commanded rate is then exact "
                         "ground truth (0 = off)")
    ap.add_argument("--lead-in", type=float, default=20.0,
                    help="Seconds at the start for the guided fiducial (default 20)")
    ap.add_argument("-p", "--port", nargs="+", required=True, help="One or two RX ports")
    ap.add_argument("-c", "--camera", type=int, help="Camera index (required unless --no-camera)")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-camera", action="store_true", help="CSI only")
    ap.add_argument("--checkpoint", type=float, default=120.0)
    args = ap.parse_args()

    if not args.no_camera and args.camera is None:
        ap.error("--camera is required (or pass --no-camera)")

    segments = []
    if args.segments:
        try:
            segments = parse_segments(args.segments)
        except ValueError as e:
            ap.error(str(e))
        need = FIDUCIAL_SCRIPT[-1][0] + 2
        if args.lead_in < need:
            ap.error(f"--lead-in must be at least {need:.0f}s to fit the guided "
                     f"fiducial (still / cross / still)")
        total = args.lead_in + sum(d for _, d in segments) + args.prep * (len(segments) - 1)
        if args.duration and abs(args.duration - total) > 1:
            ap.error(f"--duration {args.duration:.0f}s disagrees with the segment "
                     f"schedule ({total:.0f}s). Omit --duration.")
        args.duration = total
    elif args.duration is None:
        ap.error("give --duration or --segments")

    # Refuse before recording rather than failing at the end.
    clashes = [p for p in (
        os.path.join(RAW, f"bsc_{args.session}.npz"),
        os.path.join(RAW, f"bsc_{args.session}.partial.npz"),
        os.path.join(RAW, f"cam_{args.session}.mp4"),
        os.path.join(RAW, f"cam_{args.session}.npz"),
    ) if os.path.exists(p)]
    if clashes:
        print("These files already exist for this session name:")
        for c in clashes:
            print(f"  {c}")
        print("Choose a different --session, or remove them.")
        return 1

    print("=" * 62)
    print(f"  SESSION   {args.session}")
    print(f"  Duration  {args.duration:.0f} s ({args.duration/60:.1f} min)")
    print(f"  CSI       {', '.join(args.port)}")
    print(f"  Camera    {'disabled' if args.no_camera else f'index {args.camera}'}")
    print("=" * 62)
    if segments:
        print("  Schedule:")
        print(f"    0s      guided fiducial (spoken cues), {args.lead_in:.0f}s")
        t = args.lead_in
        for i, (label, dur) in enumerate(segments):
            print(f"    {t:5.0f}s  {label}  ({dur:.0f}s)")
            t += dur
            if i < len(segments) - 1:
                print(f"    {t:5.0f}s  move ({args.prep:.0f}s)")
                t += args.prep
        print("=" * 62)
        print("\n  Cues are spoken aloud. Follow them; nothing to time yourself.\n")
    elif not args.no_camera:
        print("\n  >>> START WITH A WALK THROUGH THE TX-RX LINE OF SIGHT <<<")
        print("      It is the sync fiducial; without it the streams cannot be aligned.\n")

    procs = {}

    if not args.no_camera:
        cam_cmd = [sys.executable, os.path.join(HERE, "collect_camera.py"),
                   "-c", str(args.camera), "-s", args.session,
                   "-d", str(args.duration + CAMERA_HEAD_START),
                   "--note", args.note]
        # Log rather than discard: when the camera fails, the reason (wrong
        # index, permission denied, name clash) is the only useful information
        # and throwing it away turns a 10-second fix into a guessing game.
        cam_log_path = os.path.join(RAW, f"cam_{args.session}.log")
        cam_log = open(cam_log_path, "w")
        procs["camera"] = subprocess.Popen(cam_cmd, stdout=cam_log,
                                           stderr=subprocess.STDOUT)
        print(f"  camera starting, {CAMERA_HEAD_START:.0f}s head start to settle...")
        time.sleep(CAMERA_HEAD_START)

    seg_record = []
    cue_thread = None
    if segments:
        # Start the clock when CSI starts, so segment times sit on the same
        # timeline as the packets.
        cue_t0 = time.time()
        cue_thread = threading.Thread(
            target=run_cues,
            args=(segments, args.lead_in, args.prep, cue_t0, seg_record,
                  args.pace_bpm),
            daemon=True)
        cue_thread.start()

    csi_cmd = [sys.executable, os.path.join(HERE, "collect_csi.py"),
               "-p", *args.port, "-s", args.session, "-d", str(args.duration),
               "--checkpoint", str(args.checkpoint), "--note", args.note]
    procs["csi"] = subprocess.Popen(csi_cmd)

    rc = {}
    try:
        rc["csi"] = procs["csi"].wait()
        if "camera" in procs:
            rc["camera"] = procs["camera"].wait()
    except KeyboardInterrupt:
        print("\n  Interrupted -- stopping both recorders.")
        for p in procs.values():
            p.terminate()
        for name, p in procs.items():
            rc[name] = p.wait()

    if not args.no_camera:
        cam_log.close()

    if segments:
        if cue_thread:
            cue_thread.join(timeout=5.0)
        seg_path = os.path.join(RAW, f"seg_{args.session}.npz")
        np.savez_compressed(
            seg_path,
            label=np.array([s_["label"] for s_ in seg_record]),
            t_start=np.array([s_["t_start"] for s_ in seg_record], dtype=np.float64),
            t_end=np.array([s_["t_end"] for s_ in seg_record], dtype=np.float64),
            meta=np.array(json.dumps({
                "session": args.session,
                "lead_in_s": args.lead_in,
                "prep_s": args.prep,
                "pace_bpm": args.pace_bpm,
                "segments": seg_record,
                "note": args.note,
            }, indent=2)))
        print(f"\n  segment boundaries -> {os.path.basename(seg_path)}")
        for s_ in seg_record:
            print(f"    {s_['label']:16s} {s_['t_end']-s_['t_start']:6.1f}s")

    print("\n" + "=" * 62)
    ok = True
    for name in ("csi", "camera"):
        if name not in rc:
            continue
        status = "ok" if rc[name] == 0 else f"FAILED (exit {rc[name]})"
        print(f"  {name:8s} {status}")
        ok = ok and rc[name] == 0

    if rc.get("camera", 0) != 0:
        print("\n  --- camera output ---")
        with open(cam_log_path) as f:
            for line in f.read().strip().splitlines()[-12:]:
                print(f"  {line}")
        print("  ---------------------")
        print("  Camera indices shift when devices connect or disconnect")
        print("  (Continuity Camera, Bluetooth). Re-check with:")
        print("    python3 BSC/collect_camera.py --list-cameras")

    for label, path in (("csi", f"bsc_{args.session}.npz"),
                        ("video", f"cam_{args.session}.mp4"),
                        ("stamps", f"cam_{args.session}.npz")):
        full = os.path.join(RAW, path)
        if os.path.exists(full):
            print(f"  {label:8s} {path}  ({os.path.getsize(full)/1e6:.1f} MB)")
        elif label != "csi" and args.no_camera:
            continue
        else:
            print(f"  {label:8s} MISSING")
            ok = False

    print("=" * 62)
    print("\n  Next:")
    print(f"    python3 BSC/validate_capture.py data/raw/bsc_{args.session}.npz")
    if not args.no_camera:
        print(f"    python3 BSC/detect_video.py -s {args.session}")
        print(f"    python3 BSC/sync_csi_camera.py -s {args.session}")
    print()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
