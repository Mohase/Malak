#!/usr/bin/env python3
"""
Validate a recorded .npz capture. Run this after every session.

preflight_check.py validates the LINK before recording. This validates the
FILE afterwards -- they catch different things. A link can be healthy while a
capture is still unusable (a board that froze mid-session, a stream that
silently repeated the same packet, arrays that got out of step).

Checks, per receiver:

  Structure    all expected arrays present and the same length
  Continuity   seq gaps (host loss), packet_id gaps (over-air loss)
  Integrity    no NaN/Inf, amplitudes within what int8 I/Q can produce
  Liveness     consecutive identical frames -- a frozen or repeating stream
  Timing       device clock monotonic, actual rate, jitter
  Subcarriers  consistent active set, null subcarriers genuinely null
  Gain         AGC/FFT stability -- a moving gain mimics motion
  Level        RSSI in a sane window, not saturated and not buried
  Phase        present, varied, and detrendable -- no phase, no breathing

Usage:
    python3 BSC/validate_capture.py data/raw/bsc_session.npz
    python3 BSC/validate_capture.py data/raw/*.npz
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_frame import (  # noqa: E402
    MAX_RAW_AMPLITUDE,
    find_active_subcarriers,
    sanitize_phase,
)

# Thresholds.
MAX_HOST_LOSS_PCT = 2.0
MAX_AIR_LOSS_PCT = 5.0
MAX_FROZEN_PCT = 0.5          # identical consecutive frames
MIN_PHASE_STD = 0.01          # rad, after detrending
SATURATED_RSSI = -30          # stronger than this risks distorting CSI
WEAK_RSSI = -75
MAX_JITTER_MS = 5.0           # std of inter-packet interval
PHASE_SAMPLE = 3000           # cap packets used for the phase analysis


def find_receivers(d):
    """Return [(rx_label, prefix), ...] for the receivers present in the file."""
    if "iq" in d.files:
        return [("(single)", "")]
    prefixes = sorted({k.split("_")[0] for k in d.files if k.endswith("_iq")})
    return [(p, p + "_") for p in prefixes]


def check_receiver(d, label, pre, problems, warnings):
    print(f"\n  ── receiver {label} " + "─" * 46)

    expected = ["iq", "host_ts", "device_ts_us", "seq", "packet_id",
                "rssi", "noise_floor", "agc_gain", "fft_gain", "rx_id"]
    missing = [k for k in expected if pre + k not in d.files]
    if missing:
        problems.append(f"{label}: missing arrays {missing}")
        return

    iq = d[pre + "iq"]
    n = len(iq)
    if n == 0:
        problems.append(f"{label}: contains zero packets")
        return

    # -- Structure ------------------------------------------------------------
    bad_len = [k for k in expected if len(d[pre + k]) != n]
    if bad_len:
        problems.append(
            f"{label}: arrays out of step with iq ({n}): {bad_len}. "
            "The file is internally inconsistent -- do not use it.")

    rx_ids = set(np.unique(d[pre + "rx_id"]).tolist())
    if len(rx_ids) != 1:
        problems.append(f"{label}: mixed rx_id values {sorted(rx_ids)} in one stream")
    elif pre and f"rx{rx_ids.copy().pop()}_" != pre:
        problems.append(
            f"{label}: array prefix '{pre}' disagrees with rx_id "
            f"{rx_ids.copy().pop()} in the data")

    print(f"    packets            {n}")

    # -- Continuity -----------------------------------------------------------
    seq = d[pre + "seq"].astype(np.int64)
    pid = d[pre + "packet_id"].astype(np.int64)

    if np.any(np.diff(seq) <= 0):
        problems.append(f"{label}: seq not strictly increasing -- packets reordered or duplicated")
    host_lost = int(np.sum(np.diff(seq) - 1))
    air_lost = int(np.sum(np.clip(np.diff(pid) - 1, 0, None)))
    host_pct = 100.0 * host_lost / (n + host_lost) if n + host_lost else 0.0
    air_pct = 100.0 * air_lost / (n + air_lost) if n + air_lost else 0.0

    print(f"    host loss          {host_lost} ({host_pct:.2f}%)")
    print(f"    over-air loss      {air_lost} ({air_pct:.2f}%)")
    if host_pct > MAX_HOST_LOSS_PCT:
        problems.append(f"{label}: {host_pct:.1f}% host-side loss")
    if air_pct > MAX_AIR_LOSS_PCT:
        warnings.append(f"{label}: {air_pct:.1f}% over-air loss -- check distance/interference")

    # -- Integrity ------------------------------------------------------------
    if not np.all(np.isfinite(iq.view(np.float32))):
        problems.append(f"{label}: contains NaN or Inf")

    amp = np.abs(iq)
    over = int(np.sum(np.any(amp > MAX_RAW_AMPLITUDE, axis=1)))
    if over:
        problems.append(
            f"{label}: {over} packets exceed amplitude {MAX_RAW_AMPLITUDE:.0f}, "
            "impossible for int8 I/Q -- stream was misaligned")

    all_zero = int(np.sum(~np.any(amp > 0, axis=1)))
    if all_zero:
        warnings.append(f"{label}: {all_zero} all-zero packets")

    # -- Liveness: a frozen stream repeats identical frames --------------------
    if n > 1:
        same = int(np.sum(np.all(iq[1:] == iq[:-1], axis=1)))
        frozen_pct = 100.0 * same / (n - 1)
        print(f"    identical frames   {same} ({frozen_pct:.2f}%)")
        if frozen_pct > MAX_FROZEN_PCT:
            problems.append(
                f"{label}: {frozen_pct:.1f}% of frames identical to the previous one. "
                "The receiver likely froze and repeated stale data.")

    # -- Timing ---------------------------------------------------------------
    ts = d[pre + "device_ts_us"].astype(np.int64)
    dt = np.diff(ts)
    wraps = int(np.sum(dt < 0))
    if wraps:
        # esp_timer is 64-bit but we transmit the low 32 bits: wraps every ~71 min.
        warnings.append(
            f"{label}: device clock wrapped {wraps}x (expected on sessions over ~71 min); "
            "unwrap before using device_ts_us for timing")
        dt = dt[dt > 0]
    span_s = (ts[-1] - ts[0]) / 1e6 if wraps == 0 else np.sum(dt) / 1e6
    rate = (n - 1) / span_s if span_s > 0 else 0.0
    print(f"    duration           {span_s:.1f} s")
    print(f"    rate (device clk)  {rate:.1f} Hz")
    print(f"    interval           mean {dt.mean()/1000:.2f} ms, "
          f"std {dt.std()/1000:.2f} ms, max {dt.max()/1000:.1f} ms")
    if dt.std() / 1000 > MAX_JITTER_MS:
        warnings.append(
            f"{label}: timing jitter std {dt.std()/1000:.1f} ms -- resample onto a "
            "uniform grid before any FFT")

    if np.any(np.diff(d[pre + "host_ts"]) < 0):
        problems.append(f"{label}: host timestamps go backwards")

    # -- Subcarriers ----------------------------------------------------------
    active = find_active_subcarriers(iq)
    n_active = int(active.sum())
    print(f"    active subcarriers {n_active} of {iq.shape[1]}")
    if n_active < 10:
        problems.append(f"{label}: only {n_active} active subcarriers")

    # Null subcarriers should be null in every packet, not just most.
    null_leak = int(np.sum(amp[:, ~active] > 0))
    if null_leak:
        warnings.append(
            f"{label}: {null_leak} non-zero samples on supposedly-null subcarriers")

    per_pkt_active = (amp > 0).sum(axis=1)
    if per_pkt_active.std() > 2:
        warnings.append(
            f"{label}: active subcarrier count varies between packets "
            f"(std {per_pkt_active.std():.1f}) -- mixed frame types")

    # -- Gain -----------------------------------------------------------------
    agc, fft = d[pre + "agc_gain"], d[pre + "fft_gain"]
    n_agc, n_fft = len(set(agc.tolist())), len(set(fft.tolist()))
    print(f"    AGC gain           {agc.min()}..{agc.max()} ({n_agc} distinct)")
    print(f"    FFT gain           {fft.min()}..{fft.max()} ({n_fft} distinct)")
    # The firmware locks AGC after ~100 packets; check the settled portion.
    if n > 200:
        if len(set(agc[150:].tolist())) > 1:
            warnings.append(
                f"{label}: AGC still moving after lock -- gain steps can look like motion")
        if len(set(fft[150:].tolist())) > 3:
            warnings.append(
                f"{label}: FFT gain takes {len(set(fft[150:].tolist()))} values after lock; "
                "compensate per packet rather than using a single scale factor")

    # -- Level ----------------------------------------------------------------
    rssi = d[pre + "rssi"]
    print(f"    RSSI               {rssi.mean():.1f} dBm "
          f"(min {rssi.min()}, max {rssi.max()})")
    print(f"    noise floor        {d[pre + 'noise_floor'].mean():.1f} dBm")
    if rssi.mean() > SATURATED_RSSI:
        warnings.append(
            f"{label}: RSSI {rssi.mean():.0f} dBm is very strong -- risk of receiver "
            "saturation distorting CSI. Increase separation.")
    if rssi.mean() < WEAK_RSSI:
        warnings.append(f"{label}: RSSI {rssi.mean():.0f} dBm is weak -- low SNR")

    # -- Phase ----------------------------------------------------------------
    sample = iq[:PHASE_SAMPLE]
    raw_std = float(np.std(np.angle(sample[:, active])))
    clean = np.vstack([sanitize_phase(r)[active] for r in sample])
    clean_std = float(clean.std())
    print(f"    phase              raw std {raw_std:.3f} rad "
          f"-> detrended {clean_std:.3f} rad")
    if raw_std < MIN_PHASE_STD:
        problems.append(f"{label}: phase is constant -- unusable for breathing")
    elif clean_std < MIN_PHASE_STD:
        problems.append(f"{label}: nothing survives phase detrending -- no channel phase")


def check_cross_rx(d, receivers, warnings):
    """With two receivers, report how well they can be paired."""
    if len(receivers) != 2:
        return
    (_, p1), (_, p2) = receivers
    if p1 + "packet_id" not in d.files or p2 + "packet_id" not in d.files:
        return

    a = d[p1 + "packet_id"].astype(np.int64)
    b = d[p2 + "packet_id"].astype(np.int64)
    common = np.intersect1d(a, b)
    frac = 100.0 * len(common) / min(len(a), len(b)) if min(len(a), len(b)) else 0.0

    print(f"\n  ── cross-receiver " + "─" * 46)
    print(f"    packets seen by both   {len(common)} ({frac:.1f}%)")
    if len(common):
        i1 = np.searchsorted(a, common)
        i2 = np.searchsorted(b, common)
        skew = (d[p1 + "host_ts"][i1] - d[p2 + "host_ts"][i2]) * 1000
        print(f"    host-clock skew        mean {skew.mean():.1f} ms, "
              f"std {skew.std():.1f} ms")
        print(f"    -> pair the receivers on packet_id (exact), not on timestamps")
    if frac < 50:
        warnings.append(
            f"only {frac:.0f}% of packets seen by both receivers -- limits joint analysis")


def validate(path):
    print("=" * 68)
    print(f"  {os.path.basename(path)}")
    print("=" * 68)

    try:
        d = np.load(path, allow_pickle=True)
    except Exception as e:                                   # noqa: BLE001
        print(f"  FAILED TO LOAD: {e}\n")
        return 1

    problems, warnings = [], []

    if "meta" in d.files:
        m = json.loads(str(d["meta"]))
        print(f"  session   {m.get('session')}")
        print(f"  recorded  {m.get('started_iso')}")
        print(f"  note      {m.get('note') or '(none)'}")
        declared = m.get("n_receivers")
    else:
        warnings.append("no meta block -- session provenance is missing")
        declared = None

    receivers = find_receivers(d)
    if declared is not None and declared != len(receivers):
        problems.append(
            f"meta declares {declared} receivers but {len(receivers)} found in arrays")

    for label, pre in receivers:
        check_receiver(d, label, pre, problems, warnings)

    check_cross_rx(d, receivers, warnings)

    print("\n  " + "-" * 64)
    for p in problems:
        print(f"  [PROBLEM] {p}")
    for w in warnings:
        print(f"  [WARN]    {w}")
    if not problems and not warnings:
        print("  No issues detected.")
    print("  " + "-" * 64)

    size_mb = os.path.getsize(path) / 1e6
    if problems:
        print(f"  VERDICT: FAIL -- {size_mb:.1f} MB, do not use for training\n")
        return 1
    if warnings:
        print(f"  VERDICT: PASS WITH WARNINGS -- {size_mb:.1f} MB, usable\n")
        return 0
    print(f"  VERDICT: PASS -- {size_mb:.1f} MB, clean\n")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Validate recorded .npz captures.")
    ap.add_argument("files", nargs="+", help="One or more .npz capture files")
    args = ap.parse_args()

    paths = []
    for f in args.files:
        paths.extend(sorted(glob.glob(f)) if any(c in f for c in "*?[") else [f])

    worst = 0
    for p in paths:
        if not os.path.exists(p):
            print(f"not found: {p}")
            worst = 1
            continue
        worst = max(worst, validate(p))
    return worst


if __name__ == "__main__":
    sys.exit(main())
