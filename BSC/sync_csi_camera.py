#!/usr/bin/env python3
"""
Align a CSI capture with YOLO detections and write a labelled dataset.

The two streams share the host clock, but not perfectly. A camera frame is
timestamped when the laptop receives it, while the light hit the sensor tens of
milliseconds earlier (exposure + USB + decode). CSI packets have their own small
delay. The result is a systematic offset that varies between sessions and cannot
safely be assumed to be zero.

So this script MEASURES the offset instead of assuming it, using the deliberate
line-of-sight crossing at the start of every session:

  * From CSI it builds a motion signal -- how much the channel is changing from
    packet to packet. A body crossing the direct path produces a large spike.
  * From the camera it builds a motion signal -- how fast the detected person is
    moving across the frame. The same crossing produces a spike there too.
  * Cross-correlating the two over a range of lags finds the offset that best
    lines them up.

Both signals are resampled onto a uniform grid first, because CSI packets arrive
unevenly and camera frames even more so.

If the correlation is weak the offset is reported but NOT applied, because a
confidently-wrong alignment is worse than a known-unaligned dataset.

Output (data/processed/sync_{session}.npz): every CSI array, plus per-packet
labels cx, cy, present, conf, and the measured offset in the metadata.

Usage:
    python3 BSC/sync_csi_camera.py -s walking_01
    python3 BSC/sync_csi_camera.py -s walking_01 --max-lag 3 --tolerance 0.05
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_frame import find_active_subcarriers  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")

GRID_HZ = 20.0              # common grid for the correlation
SMOOTH_S = 0.25             # smoothing window for both motion signals
MIN_CORRELATION = 0.25      # below this the offset is not trusted
MAX_OFFSET_SPREAD = 0.15    # estimates across search ranges must agree within this
PLAUSIBLE_OFFSET = 1.0      # |offset| beyond this is not a camera latency
DEFAULT_MAX_LAG = 3.0       # seconds to search either way
DEFAULT_TOLERANCE = 0.10    # max CSI-to-frame gap when labelling
DEFAULT_FIDUCIAL_S = 25.0   # correlate only over the start, where the marker is


def smooth(x, n):
    if n < 2:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


SMOOTH_WIN_S = 0.5          # moving average before differencing
MOTION_LAG_S = 1.0          # difference across roughly one crossing


def csi_motion(iq, ts):
    """Channel change on the timescale of a walking person.

    Smooth over ~0.5 s, then difference across a ~1 s lag.

    The obvious version -- difference consecutive packets -- does not work, and
    measured against a known fiducial it was actively inverted: standing still
    scored 5.51 and walking through the link scored 4.86, a ratio of 0.88x. At
    100 Hz, consecutive packets are ~10 ms apart, and over 10 ms the channel
    barely changes even when someone walks through it, so the difference is
    almost pure measurement noise. Human motion lives near 1 Hz, not 50 Hz.

    Smoothing first suppresses that noise; differencing across ~1 s then matches
    the timescale a body actually takes to cross the link. Measured on the same
    fiducial, this scores 2.24x for crossing vs standing still.
    """
    active = find_active_subcarriers(iq)
    amp = np.abs(iq[:, active]).astype(np.float64)

    # Derive the packet rate from timestamps rather than assuming 100 Hz.
    span = ts[-1] - ts[0]
    rate = (len(ts) - 1) / span if span > 0 else 100.0
    win = max(3, int(SMOOTH_WIN_S * rate))
    lag = max(2, int(MOTION_LAG_S * rate))
    if len(amp) <= win + lag:
        return ts[1:], np.abs(np.diff(amp, axis=0)).mean(axis=1)

    k = np.ones(win) / win
    sm = np.apply_along_axis(lambda x: np.convolve(x, k, mode="same"), 0, amp)
    d = np.abs(sm[lag:] - sm[:-lag]).mean(axis=1)
    return ts[lag:], d


def camera_motion(det_ts, cx, cy, present):
    """How fast the detected person moves across the frame."""
    x = np.where(present, cx, np.nan)
    y = np.where(present, cy, np.nan)
    # Absent frames become zero motion rather than propagating NaN.
    dx = np.diff(x)
    dy = np.diff(y)
    dt = np.diff(det_ts)
    speed = np.sqrt(np.nan_to_num(dx) ** 2 + np.nan_to_num(dy) ** 2)
    speed = np.where(dt > 0, speed / np.maximum(dt, 1e-6), 0.0)
    return det_ts[1:], np.nan_to_num(speed)


def resample(ts, v, grid):
    return np.interp(grid, ts, v, left=0.0, right=0.0)


def normalise(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x * 0.0


def estimate_offset(csi_ts, csi_v, cam_ts, cam_v, max_lag):
    """Return (offset_seconds, peak_correlation, lags, correlation_curve).

    offset is what to ADD to camera timestamps to line them up with CSI.
    """
    t0 = max(csi_ts[0], cam_ts[0])
    t1 = min(csi_ts[-1], cam_ts[-1])
    if t1 - t0 < 5.0:
        return None, 0.0, None, None

    grid = np.arange(t0, t1, 1.0 / GRID_HZ)
    a = normalise(smooth(resample(csi_ts, csi_v, grid), int(SMOOTH_S * GRID_HZ)))
    b = normalise(smooth(resample(cam_ts, cam_v, grid), int(SMOOTH_S * GRID_HZ)))

    max_shift = int(max_lag * GRID_HZ)
    lags = np.arange(-max_shift, max_shift + 1)
    corr = np.empty(len(lags))
    n = len(grid)
    for i, lag in enumerate(lags):
        if lag < 0:
            x, y = a[:n + lag], b[-lag:]
        elif lag > 0:
            x, y = a[lag:], b[:n - lag]
        else:
            x, y = a, b
        corr[i] = np.dot(x, y) / len(x) if len(x) else 0.0

    best = int(np.argmax(corr))
    return lags[best] / GRID_HZ, float(corr[best]), lags / GRID_HZ, corr


def offset_is_stable(ct, cv, vt, vv, max_lag, tol=0.15):
    """Re-estimate the offset over several search ranges and check it agrees.

    This replaced a "peak prominence" test that measured how far the correlation
    maximum stood above the rest of the curve. That test was unreliable: on a
    recording with a genuine fiducial it scored 2.8, 1.6 and 1.9 sigma for search
    ranges of 3.0 s, 1.5 s and 1.0 s -- the same data and the same answer, three
    different verdicts, none of them stable enough to threshold against.

    Stability is the better evidence. A real lock is a property of the data, so
    it should not care how wide a window you searched. On that same recording the
    estimate was +200 ms at every range. A spurious peak, by contrast, moves when
    the search range changes -- earlier runs without a fiducial jumped between
    -2450 ms, -2650 ms and +2700 ms, always drifting toward whatever boundary was
    set.

    Returns (offsets, spread_seconds, is_stable).
    """
    ranges = [max_lag, max_lag * 0.6, max_lag * 0.35]
    offsets = []
    for r in ranges:
        if r < 0.3:
            continue
        off, _, _, _ = estimate_offset(ct, cv, vt, vv, r)
        if off is None:
            return [], float("inf"), False
        offsets.append(off)
    if len(offsets) < 2:
        return offsets, float("inf"), False
    spread = max(offsets) - min(offsets)
    return offsets, spread, spread <= tol


def main():
    ap = argparse.ArgumentParser(description="Align CSI with camera detections.")
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--rx", type=int, default=None,
                    help="Which receiver to use for the motion signal (default: first)")
    ap.add_argument("--max-lag", type=float, default=DEFAULT_MAX_LAG,
                    help=f"Seconds to search either way (default {DEFAULT_MAX_LAG})")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE,
                    help=f"Max CSI-to-frame time gap when labelling "
                         f"(default {DEFAULT_TOLERANCE}s)")
    ap.add_argument("--fiducial-window", type=float, default=DEFAULT_FIDUCIAL_S,
                    help="Seconds from the session start to use for offset "
                         "estimation, where the LoS crossing lives. Continuous "
                         "movement later in the session dilutes the correlation, "
                         "so restricting the window sharpens the peak. "
                         f"0 = use everything (default {DEFAULT_FIDUCIAL_S:.0f}s)")
    ap.add_argument("--force-offset", type=float, default=None,
                    help="Skip estimation and apply this offset in seconds")
    ap.add_argument("--no-offset", action="store_true",
                    help="Measure the offset but do not apply it")
    args = ap.parse_args()

    csi_path = os.path.join(RAW, f"bsc_{args.session}.npz")
    det_path = os.path.join(RAW, f"det_{args.session}.npz")
    out_path = os.path.join(PROC, f"sync_{args.session}.npz")

    for p in (csi_path, det_path):
        if not os.path.exists(p):
            sys.exit(f"not found: {p}")
    os.makedirs(PROC, exist_ok=True)

    csi = np.load(csi_path, allow_pickle=True)
    det = np.load(det_path, allow_pickle=True)

    prefixes = ([""] if "iq" in csi.files
                else sorted({k.split("_")[0] + "_" for k in csi.files if k.endswith("_iq")}))
    motion_pre = prefixes[0] if args.rx is None else f"rx{args.rx}_"
    if motion_pre not in prefixes:
        sys.exit(f"receiver '{motion_pre}' not in this capture (have {prefixes})")

    print("Sync CSI <-> Camera")
    print(f"  Session     {args.session}")
    print(f"  Receivers   {[p or '(single)' for p in prefixes]}")
    print(f"  CSI packets {len(csi[motion_pre + 'iq'])}")
    print(f"  Video frames {len(det['frame_id'])}, "
          f"person in {100*np.mean(det['present']):.0f}%")

    # -- Measure the offset ---------------------------------------------------
    ct, cv = csi_motion(csi[motion_pre + "iq"], csi[motion_pre + "host_ts"])
    vt, vv = camera_motion(det["host_ts"], det["cx"], det["cy"], det["present"])

    # Restrict to the start of the session. The fiducial is a single deliberate
    # crossing; correlating it against 25 minutes of unrelated walking buries it.
    if args.fiducial_window > 0:
        t_start = min(ct[0], vt[0])
        cm = ct <= t_start + args.fiducial_window
        vm = vt <= t_start + args.fiducial_window
        if cm.sum() > 50 and vm.sum() > 20:
            ct, cv, vt, vv = ct[cm], cv[cm], vt[vm], vv[vm]
            print(f"  using first {args.fiducial_window:.0f}s for offset estimation")

    offset, peak, lags, curve = estimate_offset(ct, cv, vt, vv, args.max_lag)
    offsets, spread, stable = offset_is_stable(ct, cv, vt, vv, args.max_lag)

    print("\n  ── offset estimation " + "─" * 40)
    if offset is None:
        print("  Streams overlap by less than 5 s -- cannot estimate.")
        peak = 0.0
        offset = 0.0
        applied = 0.0
    else:
        print(f"  best offset        {offset*1000:+.0f} ms")
        print(f"  peak correlation   {peak:.3f}  (need >= {MIN_CORRELATION})")
        print(f"  across search ranges {[f'{o*1000:+.0f}ms' for o in offsets]}"
              f"  spread {spread*1000:.0f} ms  (need <= {MAX_OFFSET_SPREAD*1000:.0f})")
        # Show the shape around the peak so a flat/ambiguous curve is visible.
        if curve is not None:
            order = np.argsort(curve)[::-1][:3]
            alts = ", ".join(f"{lags[i]*1000:+.0f}ms ({curve[i]:.2f})" for i in order)
            print(f"  top candidates     {alts}")

    if args.force_offset is not None:
        applied = args.force_offset
        print(f"  APPLYING forced offset {applied*1000:+.0f} ms")
    elif args.no_offset:
        applied = 0.0
        print("  --no-offset given: measured but not applied")
    elif (offset is not None and peak >= MIN_CORRELATION and stable
          and abs(offset) <= PLAUSIBLE_OFFSET):
        applied = offset
        print(f"  APPLYING {applied*1000:+.0f} ms")
    else:
        applied = 0.0
        why = []
        if peak < MIN_CORRELATION:
            why.append(f"correlation {peak:.2f} < {MIN_CORRELATION}")
        if not stable:
            why.append(f"estimate moves {spread*1000:.0f} ms across search ranges "
                       f"(> {MAX_OFFSET_SPREAD*1000:.0f}) -- no stable lock")
        if offset is not None and abs(offset) > PLAUSIBLE_OFFSET:
            why.append(f"{offset*1000:+.0f} ms is not a plausible camera latency "
                       f"(limit {PLAUSIBLE_OFFSET*1000:.0f} ms)")
        print(f"  NOT applying: {'; '.join(why)}.")
        print("  A confidently-wrong alignment is worse than a known-unaligned one.")
        print("  Did the session start with a walk through the TX-RX line of sight?")

    # -- Label every CSI packet from the nearest frame ------------------------
    cam_ts = det["host_ts"] + applied
    order = np.argsort(cam_ts)
    cam_ts = cam_ts[order]

    out = {k: csi[k] for k in csi.files if k != "meta"}
    per_rx_stats = {}

    print("\n  ── labelling " + "─" * 48)
    for pre in prefixes:
        ts = csi[pre + "host_ts"]
        idx = np.searchsorted(cam_ts, ts)
        idx = np.clip(idx, 1, len(cam_ts) - 1)
        left, right = cam_ts[idx - 1], cam_ts[idx]
        pick = np.where(np.abs(ts - left) <= np.abs(ts - right), idx - 1, idx)
        gap = np.abs(ts - cam_ts[pick])
        good = gap <= args.tolerance
        src = order[pick]

        # Carry the bounding box through as well as the centre. With a camera
        # looking along the room the vertical centre cy barely moves, but the
        # box height changes strongly with distance, so it is the usable depth
        # cue. Box keys are optional so older det_*.npz files still load.
        keys = [k for k in ("cx", "cy", "conf", "x1", "y1", "x2", "y2")
                if k in det.files]
        lbl = {}
        for key in keys:
            v = det[key][src].astype(np.float32)
            v[~good] = np.nan
            lbl[key] = v
        pres = det["present"][src].copy()
        pres[~good] = False

        for key in keys:
            out[pre + key] = lbl[key]
        if "y1" in lbl and "y2" in lbl:
            out[pre + "box_h"] = (lbl["y2"] - lbl["y1"]).astype(np.float32)
            out[pre + "box_w"] = (lbl["x2"] - lbl["x1"]).astype(np.float32)
        out[pre + "present"] = pres
        out[pre + "match_gap_s"] = gap.astype(np.float32)
        out[pre + "matched"] = good

        labelled = float(np.mean(good))
        with_person = float(np.mean(pres))
        per_rx_stats[pre or "single"] = {
            "packets": int(len(ts)),
            "matched_pct": round(100 * labelled, 2),
            "with_person_pct": round(100 * with_person, 2),
            "median_gap_ms": round(float(np.median(gap)) * 1000, 2),
        }
        name = pre.rstrip("_") or "single"
        print(f"  {name}: {100*labelled:.1f}% packets matched to a frame "
              f"(median gap {np.median(gap)*1000:.0f} ms), "
              f"{100*with_person:.1f}% with a person")

    csi_meta = json.loads(str(csi["meta"])) if "meta" in csi.files else {}
    det_meta = json.loads(str(det["meta"])) if "meta" in det.files else {}
    meta = {
        "session": args.session,
        "offset_measured_s": round(float(offset), 4) if offset is not None else None,
        "offset_applied_s": round(float(applied), 4),
        "offset_peak_correlation": round(float(peak), 4),
        "offset_spread_s": round(float(spread), 4) if spread != float("inf") else None,
        "offset_estimates_s": [round(float(o), 4) for o in offsets],
        "offset_trusted": bool(peak >= MIN_CORRELATION and stable
                               and offset is not None and abs(offset) <= PLAUSIBLE_OFFSET),
        "match_tolerance_s": args.tolerance,
        "motion_receiver": motion_pre.rstrip("_") or "single",
        "per_receiver": per_rx_stats,
        "csi_meta": csi_meta,
        "detection_meta": det_meta,
    }
    out["meta"] = np.array(json.dumps(meta, indent=2))

    np.savez_compressed(out_path, **out)

    print("\n" + "=" * 58)
    print(f"  Written to {out_path}")
    print(f"  Size: {os.path.getsize(out_path)/1e6:.1f} MB")
    if not (peak >= MIN_CORRELATION and stable):
        print("\n  WARNING: alignment was not trusted -- labels use raw timestamps.")
        print("  Re-run with --force-offset <seconds> if you know the true value.")
    print("=" * 58 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
