"""
CSI2 v6 frame parser -- shared by every host-side script in BSC/.

The receiver firmware streams raw int8 I/Q. This module turns that byte stream
into complex CSI, and provides the phase sanitisation that raw CSI needs before
it means anything.

Why phase needs sanitising
--------------------------
TX and RX run on independent crystals, so every packet carries:

  * CFO -- carrier frequency offset: a random phase offset, constant across
    subcarriers within a packet but different every packet.
  * SFO/PDD -- sampling frequency offset and packet detection delay: a phase
    slope across subcarrier index, also varying packet to packet.

Raw phase is therefore close to useless on its own. `sanitize_phase()` removes
the linear component (offset + slope) by least-squares fit across subcarriers,
which is the standard linear-detrend approach. What survives is the part that
actually responds to the channel -- and therefore to a moving chest.

Frame layout is documented in firmware/csi_rx/main/app_main.c.
"""

import struct

import numpy as np

MAGIC = b"CSI2"
VERSION = 6
HEADER_BYTES = 28          # ver .. csi_len
CRC_BYTES = 2
FLAG_GAIN_BASELINE_READY = 0x01

# int8 I/Q, so |I|,|Q| <= 127 and amplitude <= sqrt(2)*127 ~= 180.
MAX_RAW_AMPLITUDE = 181.0


class FrameError(Exception):
    """Frame was structurally invalid or failed CRC."""


def open_serial(port, baud, timeout=1.0):
    """Open a port without resetting or stalling the board.

    ESP32 dev boards wire the USB-UART bridge's DTR and RTS lines to the
    chip's EN and IO0 through an auto-reset circuit. pyserial asserts both by
    default on open, which on these boards holds the chip in reset -- the port
    opens fine and then delivers almost nothing, which looks exactly like a
    dead board or a wrong baud rate.

    Measured on an FT232R board: asserted gave 505 bytes where deasserted gave
    10444 over the same interval. Always deassert before opening.
    """
    import serial

    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = timeout
    ser.dtr = False
    ser.rts = False
    ser.open()
    return ser


# ── CRC ──────────────────────────────────────────────────────────────────────

def _crc16_table():
    table = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
        table.append(crc)
    return tuple(table)


_CRC16_TABLE = _crc16_table()


def crc16_ccitt(data):
    """CRC16/CCITT-FALSE -- must match crc16_ccitt() in the RX firmware."""
    crc = 0xFFFF
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16_TABLE[((crc >> 8) ^ b) & 0xFF]
    return crc


# ── Parsing ──────────────────────────────────────────────────────────────────

def parse_payload(payload):
    """Parse a frame payload (everything after magic + frame_len).

    Returns a dict with the header fields plus:
        iq  -- complex64 array, one entry per subcarrier
    Raises FrameError if the frame is malformed or the CRC does not match.
    """
    if len(payload) < HEADER_BYTES + CRC_BYTES:
        raise FrameError(f"payload too short: {len(payload)} bytes")

    ver = payload[0]
    if ver != VERSION:
        raise FrameError(f"unsupported version {ver} (expected {VERSION})")

    csi_len = struct.unpack_from("<H", payload, 26)[0]
    expected = HEADER_BYTES + csi_len + CRC_BYTES
    if len(payload) != expected:
        raise FrameError(f"length mismatch: csi_len={csi_len} implies {expected}, got {len(payload)}")
    if csi_len < 2 or csi_len % 2:
        raise FrameError(f"invalid csi_len {csi_len}")

    got = struct.unpack_from("<H", payload, HEADER_BYTES + csi_len)[0]
    want = crc16_ccitt(payload[:HEADER_BYTES + csi_len])
    if got != want:
        raise FrameError(f"CRC mismatch: got 0x{got:04X}, computed 0x{want:04X}")

    flags = payload[1]
    device_ts_us, seq, packet_id = struct.unpack_from("<III", payload, 2)
    rssi, noise_floor = struct.unpack_from("<bb", payload, 14)
    channel, rx_id, agc_gain = struct.unpack_from("<BBB", payload, 16)
    fft_gain = struct.unpack_from("<b", payload, 19)[0]
    mac = payload[20:26]

    # Firmware order is imag0, real0, imag1, real1, ...
    raw = np.frombuffer(payload, dtype=np.int8, count=csi_len, offset=HEADER_BYTES)
    imag = raw[0::2].astype(np.float32)
    real = raw[1::2].astype(np.float32)

    return {
        "version": ver,
        "flags": flags,
        "gain_baseline_ready": bool(flags & FLAG_GAIN_BASELINE_READY),
        "device_ts_us": device_ts_us,
        "seq": seq,
        "packet_id": packet_id,
        "rssi": rssi,
        "noise_floor": noise_floor,
        "channel": channel,
        "rx_id": rx_id,
        "agc_gain": agc_gain,
        "fft_gain": fft_gain,
        "mac": ":".join(f"{b:02x}" for b in mac),
        "n_sub": csi_len // 2,
        "iq": (real + 1j * imag).astype(np.complex64),
    }


class FrameReader:
    """Reads CSI2 frames from a serial port, resynchronising on the magic.

    Tracks resyncs, CRC failures and discarded bytes so callers can report on
    stream health rather than silently swallowing corruption.
    """

    def __init__(self, ser):
        self.ser = ser
        self.resyncs = 0
        self.crc_errors = 0
        self.bad_frames = 0
        self.junk_bytes = 0

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.ser.read(n - len(buf))
            if not chunk:
                raise TimeoutError("serial timeout")
            buf.extend(chunk)
        return bytes(buf)

    def _sync(self):
        window = bytearray()
        skipped = 0
        while True:
            b = self.ser.read(1)
            if not b:
                raise TimeoutError("serial timeout while syncing")
            window.append(b[0])
            if len(window) > 4:
                del window[0]
                skipped += 1
            if bytes(window) == MAGIC:
                if skipped:
                    self.junk_bytes += skipped
                    self.resyncs += 1
                return

    def next_frame(self):
        """Return the next valid frame, or None if this one was bad.

        Returning None rather than raising keeps the caller's loop simple: a
        bad frame is normal-ish on a noisy link, and the next call resyncs.
        """
        self._sync()
        frame_len = struct.unpack("<H", self._read_exact(2))[0]

        # Guard against a false magic inside the payload producing an absurd
        # length that would block on read for a long time.
        if not (HEADER_BYTES + CRC_BYTES) <= frame_len <= 4096:
            self.bad_frames += 1
            return None

        payload = self._read_exact(frame_len)
        try:
            return parse_payload(payload)
        except FrameError as e:
            if "CRC" in str(e):
                self.crc_errors += 1
            else:
                self.bad_frames += 1
            return None


# ── Signal conditioning ──────────────────────────────────────────────────────

class GainCompensationUnavailable(NotImplementedError):
    """Raised when host-side gain compensation is requested. See amplitude()."""


def amplitude(iq, agc_gain=None, fft_gain=None):
    """Per-subcarrier amplitude.

    Gain compensation is deliberately NOT implemented, and asking for it raises
    rather than returning a plausible-looking wrong number.

    Why. agc_gain and fft_gain come from Espressif's esp_csi_gain_ctrl, which
    ships as a closed binary (.a) with no published formula. An earlier version
    of this function guessed at one -- AGC in dB, FFT as a power-of-two shift --
    and it was wrong by four orders of magnitude. Measured on a real 30 s
    capture: the guessed correction predicted a 20626x difference between two
    gain states whose true amplitude ratio was 0.86x, and it inflated the
    amplitude spread (std/mean) from 0.174 to 47.6.

    In practice nothing is lost, because the receiver firmware sets
    CONFIG_FORCE_GAIN and locks the gain after a 100-packet baseline. Measured
    on the same capture: 2831 of 2832 post-lock packets sat at a single gain
    state, and the correlation between gain and amplitude was -0.018. With the
    gain held constant there is nothing to compensate.

    So: use raw amplitude, and drop the first ~100 packets of every session
    while the baseline settles. validate_capture.py flags any session where the
    gain moves after the lock, which is the case that would need revisiting.
    """
    if agc_gain is not None or fft_gain is not None:
        raise GainCompensationUnavailable(
            "Host-side gain compensation is not implemented: the vendor formula "
            "is not public and a guessed one corrupted amplitudes by ~10^4. The "
            "firmware locks the gain (CONFIG_FORCE_GAIN), so raw amplitude is "
            "already consistent within a session. Call amplitude(iq) with no "
            "gain arguments, and discard the first ~100 packets.")
    amp = np.abs(iq)
    return amp


def sanitize_phase(iq, valid_mask=None):
    """Remove the CFO/SFO linear phase term from one packet.

    Unwraps phase across subcarrier index, fits a straight line, subtracts it.
    This is the standard linear-detrend sanitisation. It removes the random
    per-packet offset and slope while preserving the non-linear structure that
    carries channel information.

    Note this also removes any genuinely linear channel component -- that is
    the accepted cost, since without it the phase is dominated by clock noise.

    Args:
        iq: complex array over subcarriers.
        valid_mask: optional bool array selecting non-null subcarriers. Null
            (guard/DC) subcarriers are exactly zero and would drag the fit.

    Returns:
        Detrended phase in radians, same shape as iq. Positions excluded by
        valid_mask are set to 0.
    """
    iq = np.asarray(iq)
    if valid_mask is None:
        valid_mask = np.abs(iq) > 0

    out = np.zeros(iq.shape, dtype=np.float32)
    idx = np.flatnonzero(valid_mask)
    if idx.size < 3:
        return out

    phase = np.unwrap(np.angle(iq[idx]))
    slope, offset = np.polyfit(idx.astype(np.float64), phase, 1)
    out[idx] = (phase - (slope * idx + offset)).astype(np.float32)
    return out


def find_active_subcarriers(iq_matrix, min_fraction=0.9):
    """Boolean mask of subcarriers that are non-zero in most packets.

    ESP32 CSI buffers contain null guard and DC subcarriers that are always
    zero. Determine them from the data rather than hardcoding indices, since
    they move with bandwidth and IDF version.

    Args:
        iq_matrix: complex array, shape (n_packets, n_sub).
        min_fraction: a subcarrier must be non-zero in at least this fraction
            of packets to count as active.
    """
    iq_matrix = np.asarray(iq_matrix)
    nonzero_fraction = (np.abs(iq_matrix) > 0).mean(axis=0)
    return nonzero_fraction >= min_fraction
