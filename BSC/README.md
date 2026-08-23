# BSC — WiFi CSI human sensing

Thesis data-collection stack for ESP32-S3-N16R8. Captures **raw I/Q CSI** — amplitude *and* phase — for localization and breathing detection.

Self-contained: firmware, host tools, and validation all live here. The upstream `esp-csi` examples are left untouched.

---

## Why this exists alongside the original pipeline

The original `scripts/` pipeline was amplitude-only, because the RX firmware computed `sqrt(re² + im²)` on-device and discarded phase. Breathing detection needs phase — chest displacement is millimetre-scale and invisible in amplitude — so the firmware had to change.

Three problems were fixed on the way:

| Problem | Old behaviour | Now |
|---|---|---|
| **Phase destroyed** | amplitude computed on-device | raw int8 I/Q streamed, host converts |
| **Stream corruption** | `write(STDOUT_FILENO, …)` translated LF→CRLF, injecting `0x0D` into the binary payload and byte-misaligning it (visible as amplitude `0x0A0D` = 2573 and multiples of 256) | `uart_write_bytes()` bypasses the VFS console layer |
| **Silent corruption** | no integrity check; garbage parsed as plausible data | CRC16 per frame, rejected on mismatch |

Gain handling also moved: the firmware now *reports* `agc_gain`/`fft_gain` in the header instead of applying compensation to the samples. Compensation on the host is reversible; on-device it was not.

---

## Hardware

- 1× ESP32-S3-N16R8 as **TX** — broadcasts ESP-NOW at 100 Hz
- 1–2× ESP32-S3-N16R8 as **RX** — captures CSI, streams to host over UART

Start with 1 TX + 1 RX. Add the second RX once the single link is clean.

> **Two RX does not give you AoA.** The S3 is single-antenna, so there is no phase difference across array elements to work with. What a second RX buys you is a second spatially separated link — useful for crude multilateration from per-link features, and for redundancy. Worth stating plainly in the thesis rather than implying array processing.

Both boards must agree on channel (1), bandwidth (HT20), PHY mode and rate. These are compile-time constants at the top of each `app_main.c`.

---

## Flashing

```bash
./BSC/flash.sh tx /dev/cu.usbserial-AAAA          # transmitter
./BSC/flash.sh rx /dev/cu.usbserial-BBBB          # receiver, rx_id 1 (default)
./BSC/flash.sh rx /dev/cu.usbserial-CCCC 2        # second receiver, rx_id 2
```

**The two boards can enumerate under the same port name** — the FT232R bridges ship with a duplicated serial string, so the port name cannot tell them apart. Use `identify.py`, which reads the `rx_id` out of the actual frame header:

```bash
python3 BSC/identify.py
#   /dev/cu.usbserial-A5069RR4  RX (rx_id=1)  128 subcarriers, RSSI -52 dBm
```

It warns if two receivers report the same id. Run it after every flash — do not assume the id took.

Append `monitor` to open the serial monitor after flashing. On the TX this prints a useful per-second send count. **Never monitor the RX while recording** — it streams binary and the monitor competes for the port.

Find your ports with `python3 BSC/preflight_check.py --list-ports`. Use the **USB-UART bridge** port (`cu.usbserial-*` / `cu.wchusbserial-*`), not the USB-JTAG port.

Verified on real hardware: ESP32-S3 rev v0.2, 16 MB flash (QIO), 8 MB octal PSRAM, FT232R bridge. TX confirmed running at exactly 100 Hz with zero send failures. Both projects build against ESP-IDF v6.0.1 with zero warnings. `flash.sh` sources IDF automatically from `~/.espressif/v6.0.1/esp-idf`, or set `IDF_PATH`.

---

## Session protocol

**Every session starts with an ISOLATED walk through the TX-RX line of sight:**

    1. stand still, off to the side          ~5 s
    2. ONE brisk walk straight through the line
    3. stand still again                     ~5 s
    4. then begin the session proper

Do this inside the recording, not before it starts. The stillness either side is
the point: a crossing buried in continuous walking does not work. Measured on a
30 s test of continuous walking, the offset estimate reached only 2.6 sigma
prominence against a 3.0 threshold and was correctly refused -- every part of the
session looked equally busy, so there was no unique spike to align on.

The camera and CSI share the host clock, but a video frame is timestamped when
the laptop *receives* it -- exposure, USB transfer and decode put the actual
capture 20-100 ms earlier, and the webcam's frame rate is variable (measured:
28.3 fps when 20 was requested, intervals from 35 ms to 234 ms). So the offset
between the streams is real, varies per session, and cannot be assumed.

A LoS crossing puts one sharp, unmistakable spike in **both** streams.
`sync_csi_camera.py` cross-correlates them to measure the true offset. Without
that spike the correlation curve is flat, the best lag is arbitrary, and the
script refuses to apply an offset rather than guess -- so skipping the crossing
costs you the alignment.

This belongs in the methodology chapter: it is the difference between "we
assumed the clocks agreed" and "we verified alignment per session".

---

## Recording

**Always preflight first.** It exits non-zero on failure, so you can gate a capture on it.

```bash
python3 BSC/preflight_check.py -p /dev/cu.usbserial-BBBB -d 20
```

Then record:

```bash
python3 BSC/collect_csi.py -p /dev/cu.usbserial-BBBB --session empty_room_01 -d 60

# two receivers at once
python3 BSC/collect_csi.py -p /dev/cu.usbserial-BBBB /dev/cu.usbserial-CCCC \
        --session walking_01 -d 600 --note "subject walking a 2m square"
```

Output is `data/raw/bsc_{session}.npz` — complex64 I/Q plus per-packet metadata. `.npz` rather than CSV because complex values in CSV mean either two columns per subcarrier or a lossy conversion, and it is ~10× smaller.

---

## What preflight checks

| Check | Why it matters |
|---|---|
| CRC failures, resyncs, junk bytes | catches the stream corruption that wrecked the earlier datasets |
| Rate — host clock **and** device clock | disagreement means the *host* is the bottleneck, not the radio |
| `seq` gaps vs `packet_id` gaps | host-side loss and over-the-air loss have different fixes |
| Amplitude ≤ 181 | int8 I/Q cannot exceed this; higher means byte misalignment |
| Phase present, varied, detrendable | **no phase, no breathing** — an amplitude-only check passes a dead-phase stream |
| AGC baseline locked and stayed locked | a moving AGC injects steps that mimic motion |
| Crude SNR, RSSI, subcarrier stability | low SNR buries breathing; varying subcarrier counts break windowing |

Verdicts: `PASS`, `PASS WITH WARNINGS`, `FAIL`. Do not record on `FAIL`.

---

## Phase needs sanitising before it means anything

TX and RX run on independent crystals. Every packet carries a random phase offset (CFO) and a random phase slope across subcarriers (SFO/packet-detection delay). **Raw phase straight off the chip is dominated by clock noise, not the channel.**

`csi_frame.sanitize_phase()` removes the linear component by least-squares fit across subcarrier index — the standard linear-detrend approach. Validated offline: recovered phase correlates **1.000** with a known injected channel term after CFO/SFO removal.

The tradeoff, worth stating in the thesis: this also removes any genuinely *linear* channel component. That is the accepted cost, since without it nothing usable survives.

```python
import numpy as np, sys; sys.path.insert(0, "BSC")
from csi_frame import sanitize_phase, find_active_subcarriers, amplitude

d = np.load("data/raw/bsc_empty_room_01.npz", allow_pickle=True)
iq = d["iq"]                                    # (N, n_sub) complex64
active = find_active_subcarriers(iq)            # nulls found from data, not hardcoded
amp = amplitude(iq)                             # raw; see note on gain below
phase = np.vstack([sanitize_phase(row)[active] for row in iq])
print(np.load("data/raw/bsc_empty_room_01.npz", allow_pickle=True)["meta"].item())
```

---

## Gain: locked in firmware, not compensated on the host

`agc_gain` and `fft_gain` are recorded per packet for diagnostics, but there is
**no host-side gain compensation** and asking for it raises an error.

Espressif's `esp_csi_gain_ctrl` ships as a closed binary with no published
formula. A guessed formula was measurably wrong: on a real 30 s capture it
predicted a 20626x correction between two gain states whose true amplitude
ratio was 0.86x, and it inflated amplitude spread from std/mean 0.174 to 47.6.

Nothing is lost, because the firmware sets `CONFIG_FORCE_GAIN` and locks the
gain after a 100-packet baseline. On that same capture, 2831 of 2832 post-lock
packets sat at one gain state and the gain-amplitude correlation was -0.018.

**Practical rule: use raw amplitude, and discard the first ~100 packets of every
session** while the baseline settles. `validate_capture.py` flags any session
where the gain moves after the lock.

---

## Wire format (CSI2 v6)

Little-endian. Defined in `firmware/csi_rx/main/app_main.c`, parsed by `csi_frame.py`.

```
'C''S''I''2'   magic                         4 B
frame_len      u16   bytes that follow       2 B
─── payload (CRC covers all of this except the CRC itself) ───
ver            u8    = 6
flags          u8    bit0 = gain baseline ready
device_ts_us   u32   RX-local esp_timer
seq            u32   frames emitted by RX    → gap = host lost data
packet_id      u32   TX-side counter         → gap = over-the-air loss
rssi           i8
noise_floor    i8
channel        u8
rx_id          u8    0 or 1
agc_gain       u8
fft_gain       i8
mac[6]               TX MAC
csi_len        u16
csi[csi_len]   i8    interleaved: imag0, real0, imag1, real1, …
crc16          u16   CCITT-FALSE
```

At 100 Hz with ~185 subcarriers this is ~40 kB/s — about 45% of the 921600 baud link.

---

## Files

```
BSC/
├── firmware/
│   ├── csi_tx/main/app_main.c     ESP-NOW broadcaster, 100 Hz
│   └── csi_rx/main/app_main.c     CSI capture → raw I/Q over UART
├── csi_frame.py                   CSI2 v6 parser, CRC, phase sanitisation
├── preflight_check.py             link validation, PASS/FAIL
├── collect_csi.py                 recorder, 1–2 RX, → .npz
├── identify.py                    which board is on which port
├── validate_capture.py            post-session integrity check
├── collect_camera.py              video + per-frame timestamps
├── detect_video.py                YOLO person detection (offline)
├── sync_csi_camera.py             measure clock offset, write labelled data
└── flash.sh                       build + flash helper
```

---

## Build-time overrides

```bash
idf.py build -DRX_ID=2          # receiver identity (rx only)
idf.py build -DTX_RATE_HZ=50    # send rate (tx only; must divide 1000)
```

100 Hz suits localization and is generous for breathing (0.1–0.5 Hz). 50 Hz halves the data volume for long breathing sessions.

`CONFIG_FORCE_GAIN` in the RX (default **on**) locks the AGC after the baseline settles. Recommended for breathing, where gain steps would otherwise look like motion; costs some packets if the signal level drifts far from baseline.

---

## Three gotchas, all already handled

Found while bringing up the first board. Documented because they cost real time and both fail *silently*.

**1. `CONFIG_ESP_CONSOLE_UART_BAUDRATE` is ignored unless `CONFIG_ESP_CONSOLE_UART_CUSTOM=y`.**
The Kconfig only exposes a prompt for the baud rate when `ESP_CONSOLE_UART_CUSTOM` is set (`esp_stdio/Kconfig:152`). With the default `ESP_CONSOLE_UART_DEFAULT=y`, any value you write is dropped with no warning and the console silently stays at 115200. The symptom is a port that delivers pure binary garbage at 921600. Both `sdkconfig.defaults` now set `CUSTOM=y`; if you ever see unreadable output, check this first.

**2. `idf.py -DRX_ID=n` does not reach the C compiler on its own.**
It sets a CMake variable, not a preprocessor define. Without the `target_compile_definitions()` block in `main/CMakeLists.txt`, the C code silently falls back to its `#ifndef` default and *every receiver reports the same id* — which would quietly mislabel half a two-RX dataset. Both `main/CMakeLists.txt` files now forward it. Verify with `identify.py` after flashing, never assume.

**3. pyserial's default DTR/RTS holds the board in reset.**
Dev boards wire the bridge's DTR and RTS to EN and IO0 through an auto-reset circuit. pyserial asserts both on open, which on this board suppressed nearly all output — measured 505 bytes asserted vs 10444 deasserted over the same interval. The symptom is indistinguishable from a dead board or a wrong port. All scripts here go through `csi_frame.open_serial()`, which deasserts both before opening. **If you write your own capture script, use `open_serial()` — do not call `serial.Serial(port, baud)` directly.**

---

## Known limits

- **AoA is not available** — single antenna per board, as above.
- **`sanitize_phase` removes linear channel components** along with clock drift.
- **`collect_csi.py` locks the subcarrier count to the first frame** and drops frames that differ. Mixed frame types (HT20/HT40/legacy) would otherwise produce a ragged array; the count of dropped frames is reported at the end and stored in the metadata.
- **Host timestamps have USB-buffering jitter** of several ms. Use `device_ts_us` for intra-device timing and `host_ts` only for coarse cross-device or camera alignment.
- **Two RX are not clock-synchronised.** Each has its own `device_ts_us` epoch; align via the host clock, and expect millisecond-level uncertainty.
