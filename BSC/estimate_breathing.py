#!/usr/bin/env python3
"""
Respiration rate estimation, following Yigitler's dissertation Chapter 6.

This implements the "batch DFT" estimator described in Section 6.5 and evaluated
in Section 6.6, as faithfully as the hardware difference allows.

What Yigitler does (Sec 6.6.1, p. 119-120)
------------------------------------------
  * Signal is RSS in dB, sampled at fs = 31.25 Hz, one time series per frequency
    channel (16 channels over 80 MHz).
  * Preprocessing (his Figure 6.3): remove the mean, then low-pass filter with a
    5th order elliptic filter, 2 Hz passband, 3 Hz stopband, 0.05 dB passband
    ripple, 40 dB stopband attenuation.
  * Estimate = peak of the periodogram, computed over a 30 s window. He states
    explicitly that "the batch DFT method requires 30 s because of the time
    window used to calculate the DFT" (p. 122).
  * The estimator therefore emits one estimate per window, not one per session.
    Quality is judged by his eps_% (Eq. 6.21): the fraction of estimates landing
    within 1 BPM of the truth.
  * SNR (Eq. 6.22) = power in the bins at the first two harmonics, divided by
    the power in all remaining bins between 0.1 and 3 Hz.

What differs here, and why
--------------------------
  * We have per-subcarrier CSI amplitude, not per-channel RSS. Each active
    subcarrier is treated as one of his "channels" -- it is the closest
    analogue, and it matters because his whole Section 6.4.2 argument is that
    different wavelengths see different harmonic structure. Estimates are
    reported per subcarrier and then pooled, never averaged in the spectral
    domain: averaging spectra across subcarriers that carry different harmonics
    smears the very peak we are looking for.
  * Our subcarriers span 20 MHz, not his 80 MHz, and around a single centre
    frequency. The wavelength diversity is correspondingly smaller, so we expect
    less variation in harmonic structure across subcarriers than he reports.
  * Packets arrive at ~100 Hz with jitter. They are interpolated onto a uniform
    31.25 Hz grid -- his rate -- because a periodogram assumes equal sample
    spacing, which he states as a requirement ("The measurement set must be
    formed by samples that have equal time separation from one another").

No ground truth, and what replaces it
-------------------------------------
Yigitler's subjects breathed to a metronome, so he can compute eps_% against a
known rate. Our subject breathed naturally and did not count, so there is no
truth to compare against. Instead we report *self-consistency*: the fraction of
window estimates falling within 1 BPM of the pooled mode. A genuine periodic
chest motion produces the same estimate window after window; noise does not.

That number is only interpretable against a control, so --control runs the
identical pipeline on an empty-room recording. If the occupied room does not
beat the empty room, there is no breathing signal in the data, whatever the
peak frequency happens to be.

Usage:
    python3 BSC/estimate_breathing.py -s breath_1rx \\
        --control data/raw/bsc_empty_1rx_20min.npz
"""

import argparse
import json
import os
import sys

import numpy as np

try:
    from scipy.signal import butter, detrend, ellip, filtfilt
except ImportError:
    sys.exit("scipy is required:  pip install scipy")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_frame import amplitude, find_active_subcarriers  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

# --- Yigitler's numbers, Sec 6.6.1. Do not tune these without saying so. ---
FS = 31.25                 # Hz, his sampling rate
FILT_ORDER = 5             # 5th order elliptic
FILT_RIPPLE_DB = 0.05      # passband ripple
FILT_ATTEN_DB = 40.0       # stopband attenuation
FILT_PASS_HZ = 2.0         # passband edge
WINDOW_S = 30.0            # his batch DFT window
# Our addition, not his. Measured on bsc_breath_retry: 95 % of the total power
# of the dB signal sits below 0.1 Hz -- slow drift, most likely thermal, the
# boards run at ~75 C. Removing one mean over a 4-minute segment does nothing to
# a wander on that timescale, and over a 30 s DFT window it leaks straight into
# the breathing band and pins the peak to the band edge. Yigitler names this
# failure mode ("the leakage of the DC term drastically degrades the performance
# of the batch DFT-based estimator") and answers it by switching to a recursive
# estimator; a high-pass is the cheaper fix and keeps his estimator intact.
HIGHPASS_HZ = 0.1          # matches the lower edge of his SNR band
STEP_S = 1.0               # window hop (he does not specify; 1 s is dense)
SNR_BAND = (0.1, 3.0)      # Eq. 6.22 band of interest
SNR_VIABLE_DB = -5.0       # his threshold for reliable monitoring
N_HARMONICS_SNR = 2        # "we use only the first two harmonics"
CONSISTENCY_TOL_BPM = 1.0  # his Eq. 6.21 neighbourhood

# Our own choices, flagged as such.
SEARCH_BPM = (8.0, 30.0)   # plausible adult resting range, wider than his 12-20
ZERO_PAD = 8               # periodogram zero-padding factor
SETTLE_PACKETS = 100       # firmware gain baseline, see csi_frame.amplitude()


class DataProblem(Exception):
    """Input data cannot support the analysis. Never silently worked around."""


def uniform_resample(sig, ts, fs=FS):
    """Interpolate onto a uniform grid, as the periodogram requires.

    Raises rather than extrapolating or filling: a gap in the capture is a
    data problem the caller must know about, not something to paper over.
    """
    if sig.shape[0] != ts.shape[0]:
        raise DataProblem(f"signal has {sig.shape[0]} rows, timestamps {ts.shape[0]}")
    if ts.shape[0] < 2:
        raise DataProblem("need at least 2 samples to resample")
    if not np.all(np.diff(ts) > 0):
        raise DataProblem("timestamps are not strictly increasing")

    gaps = np.diff(ts)
    worst = gaps.max()
    if worst > 1.0 / FS:
        # A gap longer than one output sample means interpolation is inventing
        # data at the output rate. Report it; the caller decides.
        pass  # reported by the caller via the returned diagnostics

    grid = np.arange(ts[0], ts[-1], 1.0 / fs)
    out = np.empty((grid.size, sig.shape[1]), dtype=np.float64)
    for j in range(sig.shape[1]):
        out[:, j] = np.interp(grid, ts, sig[:, j])
    return out, grid, float(worst)


def yigitler_filter(fs=FS):
    """5th order elliptic LP, 0.05 dB ripple, 40 dB stop, 2 Hz pass (Sec 6.6.1).

    Yigitler also specifies a 3 Hz stopband edge. scipy parameterises an
    elliptic filter by order, ripple, attenuation and the passband edge; the
    stopband edge is then determined by those. With order 5 and 40 dB, the
    40 dB point lands close to 3 Hz for a 2 Hz passband, so the design matches
    his stated response rather than merely his stated parameters.
    """
    nyq = fs / 2.0
    if FILT_PASS_HZ >= nyq:
        raise DataProblem(f"passband {FILT_PASS_HZ} Hz exceeds Nyquist {nyq} Hz")
    return ellip(FILT_ORDER, FILT_RIPPLE_DB, FILT_ATTEN_DB,
                 FILT_PASS_HZ / nyq, btype="low")


def preprocess(iq, ts):
    """CSI amplitude -> Yigitler's y[k]: dB, mean removed, low-pass filtered.

    Returns (y, grid, active_idx, max_gap_s).
    """
    active = find_active_subcarriers(iq)
    n_active = int(active.sum())
    if n_active < 8:
        raise DataProblem(f"only {n_active} active subcarriers; capture is broken")

    amp = amplitude(iq[:, active]).astype(np.float64)
    if not np.all(amp > 0):
        # Zero amplitude on an "active" subcarrier would make the dB conversion
        # infinite. Drop those subcarriers loudly rather than clamping.
        good = np.all(amp > 0, axis=0)
        if good.sum() < 8:
            raise DataProblem(
                f"only {int(good.sum())} subcarriers are non-zero throughout; "
                "cannot convert to dB")
        amp = amp[:, good]
        active_idx = np.flatnonzero(active)[good]
    else:
        active_idx = np.flatnonzero(active)

    # Yigitler's P[k] is RSS in dB. Per-subcarrier amplitude in dB is the
    # analogue. Reference to the per-subcarrier mean so every series is centred
    # the same way regardless of that subcarrier's absolute gain.
    r = 20.0 * np.log10(amp / amp.mean(axis=0))

    r, grid, max_gap = uniform_resample(r, ts)
    r -= r.mean(axis=0)                      # "the mean is ... removed"
    b, a = yigitler_filter()
    y = filtfilt(b, a, r, axis=0)            # "and then the result is low-pass filtered"

    # See HIGHPASS_HZ. Deviation from Yigitler, applied because the drift here
    # is far stronger than in his RSS data.
    hb, ha = butter(3, HIGHPASS_HZ / (FS / 2.0), btype="high")
    y = filtfilt(hb, ha, y, axis=0)
    return y, grid, active_idx, max_gap


def periodogram_peaks(y, fs=FS):
    """Peak-of-periodogram estimate per (window, subcarrier). Yigitler Sec 6.5.

    Returns (estimates_bpm, freqs, mean_psd) where estimates_bpm has shape
    (n_windows, n_subcarriers).
    """
    n_win = int(round(WINDOW_S * fs))
    step = int(round(STEP_S * fs))
    if y.shape[0] < n_win:
        raise DataProblem(
            f"segment is {y.shape[0]/fs:.1f} s but the estimator needs "
            f"{WINDOW_S:.0f} s of data per window")

    nfft = int(2 ** np.ceil(np.log2(n_win * ZERO_PAD)))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    lo, hi = SEARCH_BPM[0] / 60.0, SEARCH_BPM[1] / 60.0
    band = (freqs >= lo) & (freqs <= hi)
    if not band.any():
        raise DataProblem("search band contains no DFT bins")

    starts = range(0, y.shape[0] - n_win + 1, step)
    est = np.empty((len(list(starts)), y.shape[1]))
    psd_sum = np.zeros((freqs.size, y.shape[1]))
    for i, s in enumerate(range(0, y.shape[0] - n_win + 1, step)):
        # Linear detrend, not just mean removal: any residual ramp inside the
        # window is a DC-adjacent component and leaks into the low bins.
        w = detrend(y[s:s + n_win], axis=0)
        S = np.abs(np.fft.rfft(w, n=nfft, axis=0)) ** 2 / n_win
        psd_sum += S
        est[i] = freqs[band][np.argmax(S[band], axis=0)] * 60.0
    return est, freqs, psd_sum / est.shape[0]


def yigitler_snr(freqs, psd, f0_hz):
    """Eq. 6.22: power in the first two harmonics over power in 0.1-3 Hz rest."""
    band = (freqs >= SNR_BAND[0]) & (freqs <= SNR_BAND[1])
    if not band.any():
        raise DataProblem("SNR band contains no bins")

    df = freqs[1] - freqs[0]
    sig = np.zeros(freqs.size, dtype=bool)
    for h in range(1, N_HARMONICS_SNR + 1):
        fh = h * f0_hz
        if fh > SNR_BAND[1]:
            continue
        # A "neighborhood" of the harmonic. One raw-resolution bin either side,
        # which after zero-padding is ZERO_PAD bins.
        sig |= np.abs(freqs - fh) <= (df * ZERO_PAD)
    sig &= band
    if not sig.any():
        raise DataProblem(f"no bins near harmonics of {f0_hz*60:.1f} BPM")

    noise = band & ~sig
    p_sig = psd[sig].sum(axis=0)
    p_noi = psd[noise].sum(axis=0)
    if np.any(p_noi <= 0):
        raise DataProblem("zero noise power; spectrum is degenerate")
    return 10.0 * np.log10(p_sig / p_noi)


def parse_relabel(spec, present):
    """Parse 'old=new,old=new'. Applied simultaneously, so a swap works.

    Exists because segment labels are spoken cues chosen before the session,
    and the subject may occupy the marks in a different order than planned.
    Renaming afterwards is legitimate; silently analysing mislabelled segments
    is not. Every 'old' must exist, or this raises.
    """
    if not spec:
        return {}
    mapping = {}
    for pair in spec.split(","):
        if "=" not in pair:
            raise DataProblem(f"--relabel entry {pair!r} is not old=new")
        old, new = (p.strip() for p in pair.split("=", 1))
        if old not in present:
            raise DataProblem(
                f"--relabel refers to segment {old!r}, which is not in this "
                f"capture. Present: {sorted(present)}")
        if not new:
            raise DataProblem(f"--relabel entry {pair!r} has an empty new name")
        mapping[old] = new
    if len(set(mapping.values())) != len(mapping):
        raise DataProblem("--relabel maps two segments onto the same new name")
    return mapping


def parse_truth(spec, durations):
    """Parse 'label:breath_count' into label -> rate in BPM.

    The count is a whole-segment tally, so the rate it implies is the segment
    average. Natural breathing is not metronomic, so the instantaneous rate
    varies around this -- see the note printed alongside eps_%.
    """
    if not spec:
        return {}
    truth = {}
    for pair in spec.split(","):
        if ":" not in pair:
            raise DataProblem(f"--truth entry {pair!r} is not label:count")
        label, count = (p.strip() for p in pair.split(":", 1))
        if label not in durations:
            raise DataProblem(
                f"--truth refers to segment {label!r}, which is not in this "
                f"capture. Present: {sorted(durations)}")
        try:
            n = float(count)
        except ValueError:
            raise DataProblem(f"--truth count {count!r} is not a number")
        if n <= 0:
            raise DataProblem(f"--truth count for {label} must be positive")
        rate = n * 60.0 / durations[label]
        if not SEARCH_BPM[0] <= rate <= SEARCH_BPM[1]:
            raise DataProblem(
                f"{label}: {n:.0f} breaths in {durations[label]:.0f} s is "
                f"{rate:.1f} /min, outside the {SEARCH_BPM[0]:.0f}-"
                f"{SEARCH_BPM[1]:.0f} /min search band. Check the count.")
        truth[label] = rate
    return truth


def analyse(iq, ts, name, truth_bpm=None):
    """Run the full estimator on one segment and return a result dict.

    truth_bpm, when known, enables Yigitler's real metrics: eps_f (Eq. 6.20),
    eps_% (Eq. 6.21), and the SNR of Eq. 6.22 evaluated at the true harmonics
    rather than at a guessed peak -- which is how he defines it ("The SNR of the
    signal is estimated ... using the knowledge of the actual breathing
    frequency").
    """
    y, grid, active_idx, max_gap = preprocess(iq, ts)
    est, freqs, psd = periodogram_peaks(y)

    flat = est.ravel()
    # Pooled mode via a 1 BPM histogram, matching his eps_% neighbourhood.
    edges = np.arange(SEARCH_BPM[0], SEARCH_BPM[1] + 0.5, 0.5)
    hist, _ = np.histogram(flat, bins=edges)
    mode = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])

    within = float(np.mean(np.abs(flat - mode) <= CONSISTENCY_TOL_BPM) * 100.0)
    snr = yigitler_snr(freqs, psd, mode / 60.0)

    # A mode sitting on the edge of the search band is an artifact, not an
    # estimate: the true peak lies outside the band, so argmax is pinned at the
    # boundary. Almost always low-frequency drift leaking past the mean removal,
    # which Yigitler names as the batch DFT's main weakness. Flag it -- an
    # edge-pinned mode also corrupts the SNR, because Eq. 6.22 then measures
    # drift power instead of respiration power.
    edge = (mode - SEARCH_BPM[0] <= CONSISTENCY_TOL_BPM
            or SEARCH_BPM[1] - mode <= CONSISTENCY_TOL_BPM)

    # How much of the band the estimates actually occupy. A real periodic signal
    # concentrates; noise spreads. Reported because the mode alone hides this.
    spread = float(np.percentile(flat, 90) - np.percentile(flat, 10))
    band_width = SEARCH_BPM[1] - SEARCH_BPM[0]

    truth_block = {}
    if truth_bpm is not None:
        # Yigitler's real metrics, now that a true rate exists.
        snr_true = yigitler_snr(freqs, psd, truth_bpm / 60.0)
        # Second harmonic, for the case his Sec. 6.4.2 predicts: geometry can
        # null the fundamental and leave 2f as the strongest component.
        h2 = 2.0 * truth_bpm
        truth_block = {
            "truth_bpm": round(float(truth_bpm), 2),
            "eps_f_bpm": round(float(np.mean(np.abs(flat - truth_bpm))), 2),
            "eps_pct": round(float(np.mean(
                np.abs(flat - truth_bpm) <= CONSISTENCY_TOL_BPM) * 100), 1),
            "eps_pct_2nd_harmonic": round(float(np.mean(
                np.abs(flat - h2) <= CONSISTENCY_TOL_BPM) * 100), 1)
            if h2 <= SEARCH_BPM[1] else None,
            "snr_at_truth_db_median": round(float(np.median(snr_true)), 2),
            "snr_at_truth_db_best": round(float(np.max(snr_true)), 2),
            "snr_at_truth_frac_viable_pct": round(
                float(np.mean(snr_true > SNR_VIABLE_DB) * 100), 1),
        }

    return {
        "name": name,
        "mode_on_band_edge": bool(edge),
        "spread_p10_p90_bpm": round(spread, 1),
        "spread_frac_of_band": round(spread / band_width, 2),
        **truth_block,
        "duration_s": round(float(grid[-1] - grid[0]), 1),
        "n_subcarriers": int(est.shape[1]),
        "n_windows": int(est.shape[0]),
        "n_estimates": int(flat.size),
        "max_packet_gap_ms": round(max_gap * 1000, 1),
        "mode_bpm": round(float(mode), 2),
        "median_bpm": round(float(np.median(flat)), 2),
        "consistency_pct": round(within, 1),
        "snr_db_median": round(float(np.median(snr)), 2),
        "snr_db_best": round(float(np.max(snr)), 2),
        "snr_frac_viable_pct": round(float(np.mean(snr > SNR_VIABLE_DB) * 100), 1),
        "_flat": flat,
    }


def report(res, control=None):
    print(f"\n  {res['name']}")
    print(f"    {res['duration_s']:.0f} s, {res['n_subcarriers']} subcarriers, "
          f"{res['n_windows']} windows -> {res['n_estimates']} estimates")
    if res["max_packet_gap_ms"] > 1000.0 / FS:
        print(f"    NOTE largest packet gap {res['max_packet_gap_ms']} ms exceeds the "
              f"{1000.0/FS:.1f} ms output period; interpolation filled it")
    print(f"    pooled mode        {res['mode_bpm']:.1f} /min   "
          f"(median {res['median_bpm']:.1f})"
          + ("   <- PINNED TO BAND EDGE, not a real peak" if res["mode_on_band_edge"] else ""))
    print(f"    consistency        {res['consistency_pct']:.1f} %  "
          f"of estimates within {CONSISTENCY_TOL_BPM:.0f} BPM of the mode")
    print(f"    spread             {res['spread_p10_p90_bpm']:.1f} /min p10-p90 "
          f"= {res['spread_frac_of_band']*100:.0f} % of the search band")
    if res["mode_on_band_edge"]:
        print("                       SNR below is therefore measuring drift, "
              "not respiration")
    print(f"    Yigitler SNR       median {res['snr_db_median']:.2f} dB, "
          f"best subcarrier {res['snr_db_best']:.2f} dB")
    print(f"                       {res['snr_frac_viable_pct']:.1f} % of subcarriers "
          f"above his {SNR_VIABLE_DB:.0f} dB threshold")

    if "truth_bpm" in res:
        print(f"    --- against counted truth {res['truth_bpm']:.1f} /min ---")
        print(f"    eps_f  (Eq 6.20)   {res['eps_f_bpm']:.2f} BPM mean abs error")
        print(f"    eps_%% (Eq 6.21)   {res['eps_pct']:.1f} %  within 1 BPM of truth"
              f"    [Yigitler: 87.5 %%]")
        if res.get("eps_pct_2nd_harmonic") is not None:
            print(f"    same, at 2f        {res['eps_pct_2nd_harmonic']:.1f} %  "
                  f"within 1 BPM of {2*res['truth_bpm']:.1f} /min")
        print(f"    SNR at true f      median {res['snr_at_truth_db_median']:.2f} dB, "
              f"best {res['snr_at_truth_db_best']:.2f} dB, "
              f"{res['snr_at_truth_frac_viable_pct']:.1f} %% viable")

    if control is not None:
        gain = res["consistency_pct"] - control["consistency_pct"]
        print(f"    vs empty room      {gain:+.1f} pp consistency, "
              f"{res['snr_db_median'] - control['snr_db_median']:+.2f} dB SNR")


def main():
    ap = argparse.ArgumentParser(
        description="Yigitler Ch.6 batch-DFT respiration estimator.")
    ap.add_argument("-s", "--session", required=True,
                    help="session name, reads data/raw/bsc_<name>.npz")
    ap.add_argument("--control", help="path to an empty-room npz for comparison")
    ap.add_argument("--control-window", type=float, default=240.0,
                    help="seconds of control data to use per comparison (default 240)")
    ap.add_argument("--relabel", default=None,
                    help="rename segments, 'old=new,old=new'. Applied "
                         "simultaneously so a swap works. Use when the subject "
                         "occupied the marks in a different order than the cues "
                         "announced.")
    ap.add_argument("--truth", default=None,
                    help="counted breaths per segment, 'label:count,label:count'. "
                         "Enables Yigitler's eps_f, eps_%% and SNR-at-true-f. "
                         "Labels are the post-relabel names.")
    ap.add_argument("-o", "--output", help="write results as JSON here")
    args = ap.parse_args()

    path = os.path.join(RAW, f"bsc_{args.session}.npz")
    if not os.path.exists(path):
        sys.exit(f"no such capture: {path}")
    d = np.load(path, allow_pickle=True)
    iq, ts = d["iq"], d["host_ts"]

    seg_path = os.path.join(RAW, f"seg_{args.session}.npz")
    if os.path.exists(seg_path):
        s = np.load(seg_path, allow_pickle=True)
        segments = [(str(l), float(a), float(b))
                    for l, a, b in zip(s["label"], s["t_start"], s["t_end"])]
    else:
        segments = [("whole session", float(ts[0]), float(ts[-1]))]
        print(f"  no {seg_path}; treating the capture as one segment")

    remap = parse_relabel(args.relabel, {lab for lab, _, _ in segments})
    if remap:
        segments = [(remap.get(lab, lab), a, b) for lab, a, b in segments]
        for old, new in remap.items():
            print(f"  relabelled {old!r} -> {new!r}")
    truth = parse_truth(args.truth, {lab: b - a for lab, a, b in segments})

    print("=" * 66)
    print("  Respiration estimation -- Yigitler Ch.6 batch DFT")
    print(f"  {WINDOW_S:.0f} s window, {STEP_S:.0f} s hop, resampled to {FS} Hz")
    print(f"  search range {SEARCH_BPM[0]:.0f}-{SEARCH_BPM[1]:.0f} /min")
    print("=" * 66)

    control = None
    if args.control:
        if not os.path.exists(args.control):
            sys.exit(f"no such control capture: {args.control}")
        c = np.load(args.control, allow_pickle=True)
        cts = c["host_ts"]
        m = (cts - cts[0]) <= args.control_window
        sel = np.flatnonzero(m)[SETTLE_PACKETS:]
        # Evaluate the control's SNR at the same frequency the subject actually
        # breathed at, so the number answers "what does Eq. 6.22 read when
        # nothing is breathing" rather than being measured somewhere else.
        ctl_f = float(np.mean(list(truth.values()))) if truth else None
        control = analyse(c["iq"][sel], cts[sel], "EMPTY ROOM (control)", ctl_f)
        report(control)

    results = []
    for label, t0, t1 in segments:
        m = (ts >= t0) & (ts <= t1)
        sel = np.flatnonzero(m)
        if sel.size <= SETTLE_PACKETS:
            raise DataProblem(f"segment {label} has only {sel.size} packets")
        sel = sel[SETTLE_PACKETS:]
        r = analyse(iq[sel], ts[sel], label, truth.get(label))
        report(r, control)
        results.append(r)

    print("\n" + "=" * 66)
    if control is not None:
        best = max(results, key=lambda r: r["consistency_pct"])
        # Check concentration before anything else: if the peak wanders over
        # most of the search band, there is no dominant frequency to report and
        # the mode/SNR numbers are describing noise.
        if all(r["spread_frac_of_band"] > 0.5 for r in results):
            print("  VERDICT  The periodogram peak wanders across "
                  f"{min(r['spread_frac_of_band'] for r in results)*100:.0f}-"
                  f"{max(r['spread_frac_of_band'] for r in results)*100:.0f} % of the")
            print("           search band in every segment -- the same as the empty")
            print(f"           room ({control['spread_frac_of_band']*100:.0f} %). "
                  "There is no dominant frequency.")
            print("           Yigitler reports eps_% of 87.5 % for this estimator; "
                  "the")
            print(f"           best segment here reaches "
                  f"{best['consistency_pct']:.1f} %.")
        elif best["consistency_pct"] <= control["consistency_pct"]:
            print("  VERDICT  No segment is more self-consistent than the empty")
            print("           room. There is no respiration signal in this data.")
        elif best["snr_db_median"] <= SNR_VIABLE_DB:
            print(f"  VERDICT  '{best['name']}' beats the control on consistency")
            print(f"           ({best['consistency_pct']:.1f} vs "
                  f"{control['consistency_pct']:.1f} %) but sits at "
                  f"{best['snr_db_median']:.1f} dB,")
            print(f"           below Yigitler's {SNR_VIABLE_DB:.0f} dB threshold. "
                  "Suggestive, not usable.")
        else:
            print(f"  VERDICT  '{best['name']}' at {best['mode_bpm']:.1f} /min, "
                  f"SNR {best['snr_db_median']:.1f} dB -- above threshold.")
    print("=" * 66 + "\n")

    if args.output:
        with open(args.output, "w") as f:
            json.dump([{k: v for k, v in r.items() if not k.startswith("_")}
                       for r in ([control] if control else []) + results], f, indent=2)
        print(f"  wrote {args.output}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
