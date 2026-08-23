#!/usr/bin/env python3
"""
Identify which board is on which serial port.

Needed because the FT232R bridges on these boards ship with a duplicated
serial-number string, so both receivers can enumerate under the same or
near-identical device names. Port name alone cannot tell them apart.

This listens on each candidate port and reports what it hears:

    rx_id       from the CSI2 frame header -- the authoritative answer, but
                only available while the TX is powered and transmitting
    tx          the transmitter's diagnostic line
    silent      an RX with no TX in range, or a board that is not running

Usage:
    python3 BSC/identify.py                     # probe every usbserial port
    python3 BSC/identify.py -p /dev/cu.usbserial-A5069RR4
    python3 BSC/identify.py --timeout 5
"""

import argparse
import os
import sys

import numpy as np

try:
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial is required:  pip install pyserial")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_frame import FrameReader, open_serial  # noqa: E402


def probe(port, baud, timeout):
    """Listen briefly and work out what is on the other end."""
    try:
        ser = open_serial(port, baud, timeout=0.5)
    except Exception as e:                                   # noqa: BLE001
        return {"port": port, "role": "error", "detail": str(e)}

    reader = FrameReader(ser)
    frames = []
    raw = bytearray()

    import time
    end = time.time() + timeout
    try:
        # Grab raw bytes first so we can spot the TX's text diagnostic, which
        # is not a CSI2 frame and would otherwise just look like junk.
        while time.time() < end and len(raw) < 8192:
            chunk = ser.read(1024)
            if chunk:
                raw.extend(chunk)
            if b"TX  sent=" in raw:
                break
    finally:
        pass

    if b"TX  sent=" in raw:
        line = next((l for l in raw.decode("utf-8", "replace").splitlines()
                     if "TX  sent=" in l), "").strip()
        ser.close()
        return {"port": port, "role": "TX", "detail": line}

    # Not the transmitter -- try to read actual CSI frames.
    end = time.time() + timeout
    try:
        while time.time() < end and len(frames) < 5:
            try:
                f = reader.next_frame()
            except TimeoutError:
                # Keep waiting until the deadline. Bailing out on the first
                # timeout would report a healthy but briefly-quiet board as
                # dead -- a wrong diagnosis is worse than a slow one.
                continue
            if f:
                frames.append(f)
    except Exception:                                        # noqa: BLE001
        pass
    finally:
        ser.close()

    if frames:
        f = frames[0]
        return {
            "port": port,
            "role": f"RX (rx_id={f['rx_id']})",
            "detail": (f"{f['n_sub']} subcarriers, RSSI {f['rssi']} dBm, "
                       f"tx_mac {f['mac']}"),
        }

    if raw:
        return {"port": port, "role": "silent",
                "detail": f"{len(raw)} bytes, no valid frames "
                          f"(boot transient, or wrong baud)"}
    return {"port": port, "role": "silent",
            "detail": "no data -- RX with no TX powered, or board not running"}


# USB vendor IDs of the bridge chips found on ESP32 dev boards. Matching on VID
# rather than on the port name is the only approach that works on all three
# platforms: macOS names ports /dev/cu.usbserial-*, Linux /dev/ttyUSB*, and
# Windows COM3 -- a name that carries no hint of what is on the other end.
USB_SERIAL_VIDS = {
    0x0403: "FTDI",
    0x10C4: "Silicon Labs CP210x",
    0x1A86: "WCH CH34x",
    0x303A: "Espressif native USB",
}


def discover_ports():
    """Serial ports that look like a USB-UART bridge, on any platform."""
    return sorted(p.device for p in list_ports.comports()
                  if p.vid in USB_SERIAL_VIDS)


def main():
    ap = argparse.ArgumentParser(description="Identify boards on serial ports.")
    ap.add_argument("-p", "--port", nargs="*", help="Ports to probe (default: all usbserial)")
    ap.add_argument("-b", "--baud", type=int, default=921600)
    ap.add_argument("-t", "--timeout", type=float, default=3.0,
                    help="Seconds to listen per port (default 3)")
    args = ap.parse_args()

    ports = args.port or discover_ports()
    if not ports:
        print("No USB-serial adapters found. Every port this machine reports:")
        found = list(list_ports.comports())
        if not found:
            print("  (none at all -- check the cable, and on Windows check")
            print("   Device Manager > Ports (COM & LPT) for a driver warning)")
        for p in found:
            vid = f"{p.vid:04X}" if p.vid is not None else "----"
            print(f"  {p.device:20s} vid={vid}  {p.description}")
        print("\nIf your board is listed above, pass it explicitly:  -p <port>")
        return 1

    print(f"Probing {len(ports)} port(s), {args.timeout:.0f}s each.")
    print("For a definitive rx_id the TX must be powered and transmitting.\n")

    results = [probe(p, args.baud, args.timeout) for p in ports]

    width = max(len(r["port"]) for r in results)
    for r in results:
        print(f"  {r['port']:<{width}}  {r['role']:<16}  {r['detail']}")

    rx_ids = [r["role"] for r in results if r["role"].startswith("RX")]
    if len(rx_ids) != len(set(rx_ids)):
        print("\n  WARNING: two receivers report the same rx_id. Reflash one of "
              "them with a different id:  ./BSC/flash.sh rx <port> <id>")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
