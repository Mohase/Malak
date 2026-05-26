"""
Read CSI_DATA lines from the receiver's serial port and save to CSV.

Line format from ESP32:
  CSI_DATA,<rssi>,<rate>,<noise_floor>,<len>,<d0>,<d1>,...

Usage:
  python scripts/log_serial.py              # auto-detect port
  python scripts/log_serial.py COM3         # specify port
  python scripts/log_serial.py COM3 115200  # specify port + baud
"""

import sys
import os
import serial
import serial.tools.list_ports

BAUD = int(sys.argv[2]) if len(sys.argv) > 2 else 115200
PORT = sys.argv[1] if len(sys.argv) > 1 else None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_FILE = os.path.join(SCRIPT_DIR, "..", "data", "csi_log.csv")


def pick_port():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        raise SystemExit("No serial ports found. Plug in the receiver ESP.")
    if len(ports) == 1:
        print(f"Auto-selected: {ports[0].device} ({ports[0].description})")
        return ports[0].device
    print("Multiple ports found:")
    for i, p in enumerate(ports):
        print(f"  [{i}] {p.device}  {p.description}")
    idx = int(input("Enter port number: "))
    return ports[idx].device


def main():
    port = PORT or pick_port()
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)

    new_file = not (os.path.isfile(OUT_FILE) and os.path.getsize(OUT_FILE) > 0)
    print(f"Port : {port} @ {BAUD}")
    print(f"File : {os.path.abspath(OUT_FILE)}")
    print("Press Ctrl+C to stop.\n")

    with serial.Serial(port, BAUD, timeout=1) as ser, \
         open(OUT_FILE, "a", newline="") as f:

        if new_file:
            # Column names: fixed prefix + variable CSI samples
            f.write("rssi,rate,noise_floor,csi_len,csi_values\n")
            f.flush()

        count = 0
        while True:
            try:
                raw = ser.readline()
            except serial.SerialException as e:
                print(f"Serial error: {e}")
                break

            if not raw:
                continue

            line = raw.decode("utf-8", errors="replace").strip()

            if not line.startswith("CSI_DATA,"):
                continue

            # Strip the "CSI_DATA," prefix and write the rest
            csv_line = line[len("CSI_DATA,"):]
            f.write(csv_line + "\n")
            f.flush()
            count += 1

            if count % 100 == 0:
                print(f"  {count} rows saved...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nLogging stopped.")
