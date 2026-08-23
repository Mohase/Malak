#!/usr/bin/env python3
"""
CSI link preflight check -- run this before every capture session.

Reads CSI2 v6 frames from the RX board, validates the stream, and gives a
PASS/FAIL verdict. Exit code is 0 on pass, 1 on fail, so a capture script can
gate on it.

What it checks and why each one matters:

  Framing      CRC failures, resyncs, junk bytes. Catches the console-newline
               corruption that silently wrecked the earlier datasets.
  Rate         Measured pkt/s against the TX send frequency, from both the host
               clock and the RX's own clock. A gap between the two means the
               host is the bottleneck, not the radio.
  Loss         seq gaps (host lost frames) vs packet_id gaps (lost over the
               air). Different causes, different fixes.
  Amplitude    int8 I/Q cannot exceed ~181. Anything above that means the
               stream is byte-misaligned.
  Phase        Whether phase is present, varied, and detrendable. Without this
               there is no breathing signal, and amplitude checks alone would
               happily pass a stream with dead phase.
  Gain         Whether the AGC baseline locked, and whether it stayed locked.
               A moving AGC injects amplitude steps that mimic motion.

Usage:
    python3 BSC/preflight_check.py --list-ports
    python3 BSC/preflight_check.py -p /dev/cu.usbserial-XXXX
    python3 BSC/preflight_check.py -p /dev/cu.usbserial-XXXX -d 30 --expect-rate 100
"""

import argparse
import os
import signal
import sys
import time
from collections import Counter

import numpy as np

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial is required:  pip install pyserial")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_frame import (  # noqa: E402
    MAX_RAW_AMPLITUDE,
    FrameReader,
    find_active_subcarriers,
    open_serial,
    sanitize_phase,
)

# Verdict thresholds.
MIN_RATE_FRACTION = 0.90     # measured vs expected packet rate
MAX_LOSS_PCT = 2.0           # host-side loss
MAX_AIR_LOSS_PCT = 5.0       # over-the-air loss (more tolerable)
MAX_BAD_FRAME_PCT = 1.0
WEAK_RSSI_DBM = -75
MIN_PHASE_STD = 0.01         # rad; below this phase is effectively constant
MIN_SNR_DB = 10.0

running = True


def handle_sigint(sig, frame):
    global running
    running = False


signal.signal(signal.SIGINT, handle_sigint)


class LinkStats:
    def __init__(self, keep=3000):
        self.frames = 0
        self.keep = keep
        self.iq = []
        self.rssi = []
        self.noise = []
        self.agc = []
        self.fft = []
        self.baseline_ready_at = None

        self.last_seq = None
        self.seq_gaps = 0
        self.host_lost = 0

        self.last_pid = None
        self.pid_gaps = 0
        self.air_lost = 0

        self.impossible = 0
        self.all_zero = 0
        self.nsub = Counter()
        self.rx_ids = Counter()
        self.channels = Counter()

        self.host_t0 = self.host_t1 = None
        self.dev_t0 = self.dev_t1 = None

    def add(self, f, now):
        self.frames += 1

        if self.host_t0 is None:
            self.host_t0, self.dev_t0 = now, f["device_ts_us"]
        self.host_t1, self.dev_t1 = now, f["device_ts_us"]

        # Host-side loss: frames the RX emitted that we never received.
        seq = f["seq"]
        if self.last_seq is not None and seq > self.last_seq + 1:
            self.seq_gaps += 1
            self.host_lost += seq - self.last_seq - 1
        self.last_seq = seq

        # Over-the-air loss: packets the TX sent that the RX never decoded.
        pid = f["packet_id"]
        if self.last_pid is not None and pid > self.last_pid + 1:
            self.pid_gaps += 1
            self.air_lost += pid - self.last_pid - 1
        self.last_pid = pid

        self.rssi.append(f["rssi"])
        self.noise.append(f["noise_floor"])
        self.agc.append(f["agc_gain"])
        self.fft.append(f["fft_gain"])
        self.rx_ids[f["rx_id"]] += 1
        self.channels[f["channel"]] += 1
        self.nsub[f["n_sub"]] += 1

        if f["gain_baseline_ready"] and self.baseline_ready_at is None:
            self.baseline_ready_at = self.frames

        iq = f["iq"]
        amp = np.abs(iq)
        if not np.any(amp > 0):
            self.all_zero += 1
        if np.any(amp > MAX_RAW_AMPLITUDE):
            self.impossible += 1

        # Keep a bounded sample for the phase/SNR analysis.
        if len(self.iq) < self.keep:
            self.iq.append(iq)

    @property
    def elapsed(self):
        if self.host_t0 is None or self.host_t1 <= self.host_t0:
            return 0.0
        return self.host_t1 - self.host_t0

    @property
    def rate(self):
        return self.frames / self.elapsed if self.elapsed else 0.0

    @property
    def device_rate(self):
        if self.dev_t0 is None or self.frames < 2:
            return 0.0
        span = (self.dev_t1 - self.dev_t0) & 0xFFFFFFFF
        return (self.frames - 1) / (span / 1e6) if span else 0.0

    @property
    def host_loss_pct(self):
        total = self.frames + self.host_lost
        return 100.0 * self.host_lost / total if total else 0.0

    @property
    def air_loss_pct(self):
        total = self.frames + self.air_lost
        return 100.0 * self.air_lost / total if total else 0.0


def analyse_phase(stats, problems, warnings):
    """Report on phase health -- the part that decides if breathing is viable."""
    if len(stats.iq) < 20:
        warnings.append("Too few frames captured to assess phase quality.")
        return

    mat = np.vstack(stats.iq)                       # (n_packets, n_sub)
    active = find_active_subcarriers(mat)
    n_active = int(active.sum())

    print(f"\n  Active subcarriers            {n_active} of {mat.shape[1]}")
    if n_active < 10:
        problems.append(
            f"Only {n_active} active subcarriers. Expected tens. CSI is not "
            "being captured properly -- check the CSI config and bandwidth.")
        return

    raw_phase = np.angle(mat[:, active])
    raw_std = float(np.std(raw_phase))

    clean = np.vstack([sanitize_phase(row)[active] for row in mat])
    clean_std = float(np.std(clean))
    per_sub_std = float(np.mean(np.std(clean, axis=0)))

    print(f"  Raw phase std                 {raw_std:.3f} rad")
    print(f"  Detrended phase std           {clean_std:.3f} rad")
    print(f"  Per-subcarrier phase std      {per_sub_std:.3f} rad")

    if raw_std < MIN_PHASE_STD:
        problems.append(
            "Phase is essentially constant across packets. Either phase is not "
            "being transmitted or the I/Q is degenerate -- breathing detection "
            "is impossible in this state.")
    elif clean_std < MIN_PHASE_STD:
        problems.append(
            "Phase carries no structure beyond the linear CFO/SFO term. After "
            "detrending nothing is left, so there is no usable channel phase.")
    elif per_sub_std > 1.5:
        warnings.append(
            f"Detrended phase is very noisy ({per_sub_std:.2f} rad per "
            "subcarrier). Expect heavy filtering to be needed; check SNR and "
            "whether the AGC is locked.")

    # Crude SNR: mean power on active subcarriers vs power on null ones, which
    # carry only noise.
    amp = np.abs(mat)
    sig = float(np.mean(amp[:, active] ** 2))
    if (~active).sum() >= 3:
        noise = float(np.mean(amp[:, ~active] ** 2))
        if noise > 0:
            snr_db = 10 * np.log10(sig / noise)
            print(f"  Crude SNR (active vs null)    {snr_db:.1f} dB")
            if snr_db < MIN_SNR_DB:
                warnings.append(
                    f"Crude SNR only {snr_db:.0f} dB. Move the boards closer or "
                    "reduce interference -- low SNR buries the breathing signal.")
        else:
            print("  Crude SNR (active vs null)    null subcarriers exactly zero (clean)")


def report(stats, reader, expect_rate):
    print("\n" + "=" * 64)
    print("  PREFLIGHT REPORT")
    print("=" * 64)

    if stats.frames == 0:
        print("\n  No valid CSI frames received.\n")
        print("  Check, in order:")
        print("    1. TX board powered and running the csi_tx firmware")
        print("    2. Both boards flashed with matching channel and bandwidth")
        print("    3. Baud rate is 921600 (must match the firmware)")
        print("    4. Correct serial port -- the UART bridge, not the JTAG port")
        print(f"    5. Bytes were arriving but unparseable: "
              f"{reader.junk_bytes} junk, {reader.bad_frames} bad, "
              f"{reader.crc_errors} CRC fails")
        print("\n  VERDICT: FAIL\n")
        return 1

    problems, warnings = [], []

    # -- Throughput -----------------------------------------------------------
    print(f"\n  Duration                      {stats.elapsed:.1f} s")
    print(f"  Frames received               {stats.frames}")
    print(f"  Rate (host clock)             {stats.rate:.1f} pkt/s")
    print(f"  Rate (device clock)           {stats.device_rate:.1f} pkt/s")

    if expect_rate:
        pct = 100.0 * stats.rate / expect_rate
        print(f"  Expected                      {expect_rate:.0f} pkt/s ({pct:.0f}% achieved)")
        if stats.rate < expect_rate * MIN_RATE_FRACTION:
            problems.append(
                f"Only {pct:.0f}% of the expected packet rate. Check TX is running, "
                "and look at the loss breakdown below to see where they go.")

    if stats.device_rate > 0 and stats.rate > 0:
        drift = abs(stats.device_rate - stats.rate) / stats.device_rate
        if drift > 0.10:
            warnings.append(
                f"Host and device clocks disagree by {100*drift:.0f}%. USB buffering "
                "is distorting arrival times -- use device_ts_us for timing.")

    # -- Loss -----------------------------------------------------------------
    print(f"\n  Host-side loss (seq gaps)     {stats.host_lost} in {stats.seq_gaps} gaps "
          f"({stats.host_loss_pct:.2f}%)")
    print(f"  Over-air loss (pid gaps)      {stats.air_lost} in {stats.pid_gaps} gaps "
          f"({stats.air_loss_pct:.2f}%)")

    if stats.host_loss_pct > MAX_LOSS_PCT:
        problems.append(
            f"{stats.host_loss_pct:.1f}% host-side loss. The RX produced these frames "
            "but they never arrived -- raise CSI_QUEUE_DEPTH or the UART baud rate.")
    if stats.air_loss_pct > MAX_AIR_LOSS_PCT:
        problems.append(
            f"{stats.air_loss_pct:.1f}% over-the-air loss. Packets are not being "
            "decoded -- check distance, interference, and that the channel is quiet.")

    # -- Framing --------------------------------------------------------------
    attempts = stats.frames + reader.bad_frames + reader.crc_errors
    bad_pct = 100.0 * (reader.bad_frames + reader.crc_errors) / attempts if attempts else 0.0
    print(f"\n  CRC failures                  {reader.crc_errors}")
    print(f"  Malformed frames              {reader.bad_frames}")
    print(f"  Resyncs                       {reader.resyncs}")
    print(f"  Junk bytes discarded          {reader.junk_bytes}")

    if bad_pct > MAX_BAD_FRAME_PCT:
        problems.append(
            f"{bad_pct:.1f}% of frames failed validation. The byte stream is being "
            "corrupted -- check that nothing else writes to the RX UART.")
    elif reader.crc_errors or reader.bad_frames:
        warnings.append(
            f"{reader.crc_errors + reader.bad_frames} frames rejected. Low rate, "
            "but worth watching over a longer run.")

    # -- Payload sanity -------------------------------------------------------
    print(f"\n  Impossible amplitudes         {stats.impossible}")
    print(f"  All-zero frames               {stats.all_zero}")

    if stats.impossible:
        problems.append(
            f"{stats.impossible} frames contain amplitudes above {MAX_RAW_AMPLITUDE:.0f}, "
            "which int8 I/Q cannot produce. The stream is byte-misaligned.")
    if stats.all_zero:
        warnings.append(f"{stats.all_zero} frames are entirely zero.")

    if len(stats.nsub) > 1:
        shown = ", ".join(f"{n} ({100.0*c/stats.frames:.0f}%)"
                          for n, c in stats.nsub.most_common(4))
        warnings.append(
            f"Subcarrier count varies between frames: {shown}. Mixed frame types "
            "will break fixed-width windowing -- filter to one type when building "
            "the dataset.")

    if len(stats.rx_ids) > 1:
        warnings.append(f"Multiple rx_id values seen: {sorted(stats.rx_ids)}.")
    if len(stats.channels) > 1:
        warnings.append(f"Frames from multiple channels: {sorted(stats.channels)}.")

    # -- Gain -----------------------------------------------------------------
    agc_uniq, fft_uniq = len(set(stats.agc)), len(set(stats.fft))
    print(f"\n  AGC gain                      {min(stats.agc)}..{max(stats.agc)} "
          f"({agc_uniq} distinct)")
    print(f"  FFT gain                      {min(stats.fft)}..{max(stats.fft)} "
          f"({fft_uniq} distinct)")

    if stats.baseline_ready_at is None:
        warnings.append(
            "AGC baseline never locked -- fewer than 100 frames, or the gain "
            "control could not settle. Gain steps will appear as fake motion.")
    else:
        print(f"  Gain baseline locked at       frame {stats.baseline_ready_at}")
        post = stats.agc[stats.baseline_ready_at:]
        if post and len(set(post)) > 1:
            warnings.append(
                f"AGC still moving after lock ({len(set(post))} distinct values). "
                "Amplitude steps will look like motion.")

    # -- RSSI -----------------------------------------------------------------
    mean_rssi = sum(stats.rssi) / len(stats.rssi)
    mean_noise = sum(stats.noise) / len(stats.noise)
    print(f"\n  RSSI                          {mean_rssi:.1f} dBm "
          f"(min {min(stats.rssi)}, max {max(stats.rssi)})")
    print(f"  Noise floor                   {mean_noise:.1f} dBm")
    if mean_rssi < WEAK_RSSI_DBM:
        warnings.append(
            f"Mean RSSI {mean_rssi:.0f} dBm is weak. Low SNR will dominate any "
            "breathing signal.")

    # -- Phase ----------------------------------------------------------------
    analyse_phase(stats, problems, warnings)

    # -- Verdict --------------------------------------------------------------
    print("\n" + "-" * 64)
    for p in problems:
        print(f"  [PROBLEM] {p}")
    for w in warnings:
        print(f"  [WARN]    {w}")
    if not problems and not warnings:
        print("  No issues detected.")
    print("-" * 64)

    if problems:
        print("  VERDICT: FAIL -- do not record until these are fixed\n")
        return 1
    if warnings:
        print("  VERDICT: PASS WITH WARNINGS -- usable, but review the notes\n")
        return 0
    print("  VERDICT: PASS -- link is healthy, safe to record\n")
    return 0


def show_ports():
    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports found. Is the board plugged in?")
        return
    print("Available serial ports:\n")
    for p in ports:
        print(f"  {p.device:34s} {p.description}")
    print("\nUse the USB-UART bridge port (usually cu.usbserial-* or cu.wchusbserial-*).")


def main():
    ap = argparse.ArgumentParser(
        description="Preflight-check the ESP32 CSI link before a capture session.")
    ap.add_argument("-p", "--port", help="Serial port of the RX board")
    ap.add_argument("-b", "--baud", type=int, default=921600,
                    help="Baud rate, must match the firmware (default 921600)")
    ap.add_argument("-d", "--duration", type=float, default=20.0,
                    help="Seconds to sample (default 20)")
    ap.add_argument("--expect-rate", type=float, default=100.0,
                    help="Expected pkt/s = the TX send frequency (default 100)")
    ap.add_argument("--list-ports", action="store_true", help="List serial ports and exit")
    args = ap.parse_args()

    if args.list_ports:
        show_ports()
        return 0
    if not args.port:
        ap.error("--port is required (or use --list-ports)")

    print("CSI Preflight Check")
    print(f"  Port      {args.port} @ {args.baud}")
    print(f"  Duration  {args.duration:.0f} s")
    print("  Keep the room still during this check. Ctrl+C to stop early.\n")

    try:
        ser = open_serial(args.port, args.baud, timeout=1.0)
    except serial.SerialException as e:
        print(f"Could not open {args.port}: {e}")
        return 1

    reader = FrameReader(ser)
    stats = LinkStats()
    deadline = time.time() + args.duration
    last_print = 0.0

    try:
        while running and time.time() < deadline:
            try:
                frame = reader.next_frame()
            except TimeoutError:
                continue
            if frame is None:
                continue

            stats.add(frame, time.time())

            now = time.time()
            if now - last_print >= 1.0:
                last_print = now
                print(f"  {stats.frames:6d} frames | {stats.rate:5.1f} pkt/s | "
                      f"RSSI {frame['rssi']:4d} dBm | "
                      f"{max(0.0, deadline - now):4.0f}s left")
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()

    return report(stats, reader, args.expect_rate)


if __name__ == "__main__":
    sys.exit(main())
