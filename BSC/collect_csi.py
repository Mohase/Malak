#!/usr/bin/env python3
"""
CSI recorder -- captures raw I/Q to a compressed .npz session file.

Writes .npz rather than CSV on purpose. The old pipeline used CSV, which for
complex CSI would mean either two columns per subcarrier or a lossy conversion,
and a 30-minute run at 100 Hz is 180k rows x 100+ subcarriers. .npz keeps the
complex dtype intact, loads in one call, and is roughly 10x smaller.

Supports one or two receivers. With two, each RX gets its own reader thread and
its own arrays; alignment happens later against the shared host clock and each
board's device_ts_us.

Output (data/raw/bsc_{session}.npz). With one receiver the keys are bare
("iq", "seq", ...). With two, every key is prefixed by that board's OWN id --
"rx1_iq", "rx2_iq" -- taken from the frames themselves, never from the order
the ports were listed on the command line.

    iq            complex64 (N, n_sub)   raw, uncompensated
    host_ts       float64   (N,)         host unix time at parse
    device_ts_us  uint32    (N,)         RX-local clock
    seq           uint32    (N,)         RX frame counter
    packet_id     uint32    (N,)         TX packet counter
    rssi          int8      (N,)
    noise_floor   int8      (N,)
    agc_gain      uint8     (N,)
    fft_gain      int8      (N,)
    rx_id         uint8     (N,)
    meta          JSON string with session config and capture statistics

Usage:
    python3 BSC/collect_csi.py -p /dev/cu.usbserial-XXXX --session empty_room_01 -d 60
    python3 BSC/collect_csi.py -p /dev/cu.usbserial-A /dev/cu.usbserial-B --session two_rx -d 600
"""

import argparse
import json
import os
import signal
import sys
import threading
import time

import numpy as np

try:
    import serial
except ImportError:
    sys.exit("pyserial is required:  pip install pyserial")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_frame import FrameReader, open_serial  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "data", "raw")

running = True


def handle_sigint(sig, frame):
    global running
    running = False
    print("\n  Stopping...")


signal.signal(signal.SIGINT, handle_sigint)


class Recorder(threading.Thread):
    """Reads one serial port until the deadline, accumulating frames."""

    def __init__(self, port, baud, deadline):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.deadline = deadline
        self.error = None

        self.iq = []
        self.host_ts = []
        self.device_ts_us = []
        self.seq = []
        self.packet_id = []
        self.rssi = []
        self.noise_floor = []
        self.agc_gain = []
        self.fft_gain = []
        self.rx_id = []

        self.reader = None
        self.n_sub = None
        self.shape_mismatches = 0

    @property
    def count(self):
        return len(self.iq)

    def run(self):
        try:
            ser = open_serial(self.port, self.baud, timeout=1.0)
        except serial.SerialException as e:
            self.error = f"could not open {self.port}: {e}"
            return

        self.reader = FrameReader(ser)
        try:
            while running and time.time() < self.deadline:
                try:
                    f = self.reader.next_frame()
                except TimeoutError:
                    continue
                if f is None:
                    continue

                # Lock the subcarrier count to the first frame. Mixed frame
                # types would otherwise produce a ragged array.
                if self.n_sub is None:
                    self.n_sub = f["n_sub"]
                elif f["n_sub"] != self.n_sub:
                    self.shape_mismatches += 1
                    continue

                self.host_ts.append(time.time())
                self.iq.append(f["iq"])
                self.device_ts_us.append(f["device_ts_us"])
                self.seq.append(f["seq"])
                self.packet_id.append(f["packet_id"])
                self.rssi.append(f["rssi"])
                self.noise_floor.append(f["noise_floor"])
                self.agc_gain.append(f["agc_gain"])
                self.fft_gain.append(f["fft_gain"])
                self.rx_id.append(f["rx_id"])
        except Exception as e:                       # noqa: BLE001
            self.error = f"{self.port}: {e}"
        finally:
            ser.close()

    @property
    def live_status(self):
        """One-line status for the progress display.

        Reads only the tail of each list, so it never blocks the reader thread.
        Shows RSSI and cumulative loss because those are what drift over a long
        session -- a board slowly losing signal, or packets starting to drop,
        should be visible while there is still time to stop and fix it.
        """
        n = self.safe_count
        if n == 0:
            return "waiting..."
        rssi = self.rssi[n - 1]
        lost = (self.seq[n - 1] - self.seq[0] + 1) - n
        air = (self.packet_id[n - 1] - self.packet_id[0] + 1) - n
        return f"{n:7d} pkt | {rssi:4d} dBm | lost {lost}/{air}"

    @property
    def safe_count(self):
        """Number of packets safe to read while the reader thread is running.

        run() appends rx_id last, so every other list already has at least this
        many entries. Slicing to this length gives a consistent snapshot without
        locking -- important because checkpoints must not stall the reader.
        """
        return len(self.rx_id)

    def arrays(self, prefix="", limit=None):
        if not self.iq:
            return {}
        n = self.safe_count if limit is None else min(limit, self.safe_count)
        if n == 0:
            return {}
        return {
            f"{prefix}iq": np.vstack(self.iq[:n]),
            f"{prefix}host_ts": np.array(self.host_ts[:n], dtype=np.float64),
            f"{prefix}device_ts_us": np.array(self.device_ts_us[:n], dtype=np.uint32),
            f"{prefix}seq": np.array(self.seq[:n], dtype=np.uint32),
            f"{prefix}packet_id": np.array(self.packet_id[:n], dtype=np.uint32),
            f"{prefix}rssi": np.array(self.rssi[:n], dtype=np.int8),
            f"{prefix}noise_floor": np.array(self.noise_floor[:n], dtype=np.int8),
            f"{prefix}agc_gain": np.array(self.agc_gain[:n], dtype=np.uint8),
            f"{prefix}fft_gain": np.array(self.fft_gain[:n], dtype=np.int8),
            f"{prefix}rx_id": np.array(self.rx_id[:n], dtype=np.uint8),
        }

    def stats(self, limit=None):
        n = self.safe_count if limit is None else min(limit, self.safe_count)
        seq = np.array(self.seq[:n], dtype=np.int64)
        pid = np.array(self.packet_id[:n], dtype=np.int64)
        host_lost = int(np.sum(np.diff(seq) - 1)) if seq.size > 1 else 0
        air_lost = int(np.sum(np.diff(pid) - 1)) if pid.size > 1 else 0
        span = (self.host_ts[n - 1] - self.host_ts[0]) if n > 1 else 0.0
        return {
            "port": self.port,
            "frames": n,
            "n_sub": self.n_sub,
            "duration_s": round(span, 2),
            "rate_hz": round(n / span, 1) if span else 0.0,
            "host_lost": host_lost,
            "air_lost": air_lost,
            "crc_errors": self.reader.crc_errors if self.reader else 0,
            "bad_frames": self.reader.bad_frames if self.reader else 0,
            "resyncs": self.reader.resyncs if self.reader else 0,
            "shape_mismatches": self.shape_mismatches,
        }


def probe_rx_id(port, baud, timeout=6.0):
    """Read one frame to learn which receiver is on this port.

    Returns the rx_id, or None if no valid frame arrived in time.
    """
    try:
        ser = open_serial(port, baud, timeout=0.5)
    except Exception as e:                                   # noqa: BLE001
        return None, f"could not open: {e}"

    # Opening the port resets the board on most USB-UART bridges, so expect
    # roughly a second of silence while it reboots. Keep waiting through
    # individual read timeouts until the overall deadline -- giving up on the
    # first one would report a healthy link as dead.
    time.sleep(1.2)

    reader = FrameReader(ser)
    end = time.time() + timeout
    try:
        while time.time() < end:
            try:
                f = reader.next_frame()
            except TimeoutError:
                continue
            if f:
                return f["rx_id"], None
    finally:
        ser.close()
    return None, "no valid CSI frames (is the TX powered?)"


def verify_receivers(ports, baud):
    """Refuse to record unless every receiver is alive and uniquely identified.

    A silent misconfiguration here is expensive: a 30-minute capture where both
    boards claim the same rx_id cannot be separated afterwards, and nothing
    downstream can detect the problem. Fail before recording, not after.
    """
    print("  Verifying receivers...")
    ids = []
    for p in ports:
        rx_id, err = probe_rx_id(p, baud)
        if err:
            print(f"\n  ABORT: {p} -- {err}")
            print("  Run:  python3 BSC/preflight_check.py -p " + p)
            return None
        print(f"    {p}  ->  rx_id={rx_id}")
        ids.append(rx_id)

    if len(set(ids)) != len(ids):
        print(f"\n  ABORT: receivers report duplicate rx_id {ids}.")
        print("  Both boards would be indistinguishable in the recording.")
        print("  Reflash one with a different id:  ./BSC/flash.sh rx <port> 2")
        return None
    return ids


def build_and_save(path, recorders, args, started, partial=False):
    """Assemble arrays and write them. Returns (ok, per_rx_stats).

    Used for both periodic checkpoints and the final save, so a checkpoint file
    is a fully valid capture in its own right -- if a session dies at minute 28,
    the checkpoint is loadable and validatable exactly like a normal file.
    """
    arrays, per_rx, used_ids = {}, [], {}
    limit = min((r.safe_count for r in recorders if r.safe_count), default=0)
    if limit == 0:
        return False, []

    for r in recorders:
        if r.safe_count == 0:
            continue
        ids = set(r.rx_id[:limit])
        if len(ids) != 1:
            print(f"\n  ABORT: {r.port} produced mixed rx_id values {sorted(ids)}.")
            return False, []
        rx_id = ids.pop()
        if rx_id in used_ids:
            print(f"\n  ABORT: {r.port} and {used_ids[rx_id]} both report rx_id={rx_id}.")
            return False, []
        used_ids[rx_id] = r.port

        prefix = "" if len(recorders) == 1 else f"rx{rx_id}_"
        arrays.update(r.arrays(prefix, limit=limit))
        st = r.stats(limit=limit)
        st["rx_id"] = int(rx_id)
        st["array_prefix"] = prefix or "(none, single receiver)"
        per_rx.append(st)

    meta = {
        "session": args.session,
        "note": args.note,
        "started_unix": started,
        "started_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
        "requested_duration_s": args.duration,
        "baud": args.baud,
        "frame_version": 6,
        "n_receivers": len(per_rx),
        "partial": partial,
        "receivers": per_rx,
    }
    arrays["meta"] = np.array(json.dumps(meta, indent=2))

    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)          # atomic: never leave a half-written file
    return True, per_rx


def main():
    global running

    ap = argparse.ArgumentParser(description="Record raw CSI I/Q to a .npz session file.")
    ap.add_argument("-p", "--port", nargs="+", required=True,
                    help="One or two serial ports (RX boards)")
    ap.add_argument("-b", "--baud", type=int, default=921600, help="Baud rate")
    ap.add_argument("-s", "--session", required=True, help="Session name")
    ap.add_argument("-d", "--duration", type=float, default=60.0,
                    help="Seconds to record (default 60)")
    ap.add_argument("-o", "--output-dir", default=DEFAULT_OUT)
    ap.add_argument("--note", default="", help="Free-text note stored in the metadata")
    ap.add_argument("--checkpoint", type=float, default=120.0,
                    help="Seconds between partial saves; 0 disables (default 120)")
    ap.add_argument("--skip-verify", action="store_true",
                    help="Skip the pre-recording receiver identity check (not recommended)")
    args = ap.parse_args()

    if len(args.port) > 2:
        ap.error("at most two receivers are supported")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"bsc_{args.session}.npz")
    partial_path = os.path.join(args.output_dir, f"bsc_{args.session}.partial.npz")

    if os.path.exists(out_path):
        ap.error(f"{out_path} already exists -- choose another session name")

    # A leftover partial means a previous run of this session name crashed.
    # That file may be the only copy of real data, so never overwrite it silently.
    if os.path.exists(partial_path):
        ap.error(
            f"{partial_path} exists -- a previous '{args.session}' run crashed and "
            f"its data survived ({os.path.getsize(partial_path)/1e6:.1f} MB).\n"
            f"  Keep it:    mv '{partial_path}' '{out_path}'\n"
            f"  Discard it: rm '{partial_path}'\n"
            f"  Or choose a different --session name.")

    # Clear any zero-length temp file from a kill mid-write. Only ever remove
    # empty ones: a non-empty temp could still hold data worth looking at.
    for stale in (out_path + ".tmp.npz", partial_path + ".tmp.npz"):
        if os.path.exists(stale) and os.path.getsize(stale) == 0:
            os.remove(stale)

    print("CSI Recorder")
    print(f"  Session   {args.session}")
    print(f"  Ports     {', '.join(args.port)}")
    print(f"  Duration  {args.duration:.0f} s")
    print(f"  Output    {out_path}")
    print("  Ctrl+C to stop early.\n")

    verified_ids = None
    if not args.skip_verify:
        verified_ids = verify_receivers(args.port, args.baud)
        if verified_ids is None:
            return 1
        print()

    started = time.time()
    last_ckpt = started
    deadline = started + args.duration
    recorders = [Recorder(p, args.baud, deadline) for p in args.port]
    for r in recorders:
        r.start()

    try:
        while running and time.time() < deadline:
            time.sleep(1.0)
            elapsed = time.time() - started
            # Label by the board's own id where known, never by argument order.
            counts = "  ||  ".join(
                f"rx{verified_ids[i] if verified_ids else '?'} "
                f"{r.live_status} | {r.count/elapsed:5.1f} Hz"
                for i, r in enumerate(recorders))

            # Periodic checkpoint: a crash at minute 28 of 30 should cost
            # minutes, not the whole session.
            ckpt = ""
            if args.checkpoint > 0 and (time.time() - last_ckpt) >= args.checkpoint:
                last_ckpt = time.time()
                saved, _ = build_and_save(partial_path, recorders, args, started,
                                          partial=True)
                ckpt = f"   [checkpoint {os.path.getsize(partial_path)/1e6:.1f} MB]" if saved else ""
            print(f"  {elapsed:5.0f}s  {counts}{ckpt}")
    except KeyboardInterrupt:
        pass

    running = False
    for r in recorders:
        r.join(timeout=5.0)

    failed = [r for r in recorders if r.error]
    for r in failed:
        print(f"\n  ERROR {r.error}")
    if all(r.count == 0 for r in recorders):
        print("\n  No frames captured. Nothing written.")
        print("  Run preflight_check.py to diagnose the link.")
        return 1
    ok, per_rx = build_and_save(out_path, recorders, args, started, partial=False)
    if not ok:
        print("  Nothing written.")
        return 1

    # The session completed, so the checkpoint is redundant.
    if os.path.exists(partial_path):
        os.remove(partial_path)

    print("\n" + "=" * 58)
    for s in per_rx:
        print(f"  rx_id={s['rx_id']} ({s['port']})  ->  arrays '{s['array_prefix']}'")
        print(f"    frames {s['frames']}  |  {s['rate_hz']} Hz  |  {s['n_sub']} subcarriers")
        print(f"    lost: {s['host_lost']} host, {s['air_lost']} air  |  "
              f"crc {s['crc_errors']}, bad {s['bad_frames']}, resync {s['resyncs']}")
        if s["shape_mismatches"]:
            print(f"    dropped {s['shape_mismatches']} frames with a different "
                  f"subcarrier count")
    print(f"\n  Written to {out_path}")
    print(f"  Size: {os.path.getsize(out_path) / 1e6:.1f} MB")
    print("=" * 58 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
