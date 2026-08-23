#!/usr/bin/env bash
#
# Build and flash the BSC thesis firmware onto an ESP32-S3-N16R8.
#
#   ./BSC/flash.sh tx /dev/cu.usbserial-XXXX
#   ./BSC/flash.sh rx /dev/cu.usbserial-XXXX          # rx_id 1 (default)
#   ./BSC/flash.sh rx /dev/cu.usbserial-YYYY 2        # rx_id 2, second receiver
#
# Add `monitor` as the last argument to open the serial monitor afterwards.
# Do NOT monitor the RX while recording -- it streams binary and the monitor
# would compete for the port.

set -euo pipefail

IDF_PATH_DEFAULT="$HOME/.espressif/v6.0.1/esp-idf"
BSC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 <tx|rx> <serial-port> [rx_id] [monitor]"
    echo
    echo "  tx          transmitter firmware"
    echo "  rx          receiver firmware (streams CSI2 v6 frames)"
    echo "  rx_id       identifies the receiver, 0-255 (rx only, default 1)"
    echo "  monitor     open the serial monitor after flashing"
    exit 1
}

[ $# -ge 2 ] || usage

ROLE="$1"
PORT="$2"
shift 2

RX_ID=1
MONITOR=0
for arg in "$@"; do
    case "$arg" in
        monitor)         MONITOR=1 ;;
        ''|*[!0-9]*)     echo "Unknown argument: $arg"; usage ;;
        *)               RX_ID="$arg" ;;
    esac
done

if [ "$RX_ID" -gt 255 ]; then
    echo "rx_id must be 0-255 (it is a single byte in the frame header)"
    exit 1
fi

case "$ROLE" in
    tx) PROJECT="$BSC_DIR/firmware/csi_tx" ;;
    rx) PROJECT="$BSC_DIR/firmware/csi_rx" ;;
    *)  echo "Role must be 'tx' or 'rx'"; usage ;;
esac

if [ ! -e "$PORT" ]; then
    echo "Serial port not found: $PORT"
    echo
    echo "Available ports:"
    ls /dev/cu.* 2>/dev/null | sed 's/^/  /' || echo "  (none)"
    exit 1
fi

# Source ESP-IDF if idf.py is not already on PATH.
if ! command -v idf.py >/dev/null 2>&1; then
    IDF_PATH_USE="${IDF_PATH:-$IDF_PATH_DEFAULT}"
    if [ ! -f "$IDF_PATH_USE/export.sh" ]; then
        echo "ESP-IDF not found at $IDF_PATH_USE"
        echo "Set IDF_PATH to your ESP-IDF checkout and retry."
        exit 1
    fi
    echo "Sourcing ESP-IDF from $IDF_PATH_USE"
    # shellcheck disable=SC1091
    . "$IDF_PATH_USE/export.sh" >/dev/null
fi

echo "=================================================="
echo "  Role     $ROLE"
echo "  Project  $PROJECT"
echo "  Port     $PORT"
[ "$ROLE" = "rx" ] && echo "  RX_ID    $RX_ID"
echo "  IDF      $(idf.py --version 2>/dev/null || echo unknown)"
echo "=================================================="

cd "$PROJECT"

# A build directory left in a half-configured state (no CMakeCache.txt) makes
# idf.py refuse to continue. Clear it rather than leaving the user stuck.
if [ -d build ] && [ ! -f build/CMakeCache.txt ]; then
    echo "Build directory is in a bad state -- clearing it."
    rm -rf build
fi

# set-target forces a full clean rebuild, so only run it when the target is not
# already correct.
if ! grep -q '^CONFIG_IDF_TARGET="esp32s3"' sdkconfig 2>/dev/null; then
    idf.py set-target esp32s3
fi

if [ "$ROLE" = "rx" ]; then
    idf.py -DRX_ID="$RX_ID" build
else
    idf.py build
fi

idf.py -p "$PORT" flash

echo
echo "Flashed $ROLE to $PORT"

if [ "$MONITOR" = "1" ]; then
    idf.py -p "$PORT" monitor
elif [ "$ROLE" = "rx" ]; then
    echo
    echo "Next: verify the link before recording."
    echo "  python3 $BSC_DIR/preflight_check.py -p $PORT"
fi
