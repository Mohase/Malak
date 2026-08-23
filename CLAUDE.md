# BSc thesis — WiFi CSI human sensing (ESP32-S3)

Fork of Espressif's `esp-csi`. All original work lives in `BSC/`. Upstream code is
untouched — do not "tidy" it.

## Standing rules — these override defaults

1. **Fail loud, never silent.** Bugs, ambiguities and edge cases must raise or abort,
   never fall back to a plausible-looking default. Three silent bugs have already
   cost datasets: an `rx_id` that never reached the compiler so a board reported id
   0; a gain-compensation formula that was wrong by 10^4 and returned confident
   numbers anyway; a link-health probe that declared a working link dead on the
   first timeout. When in doubt, raise with a message that says what to do next.
2. **Every session starts with a horizontal walk through the TX–RX line of sight.**
   This is the timing fiducial that aligns CSI with the camera. It is also to be
   described in the thesis methodology — do not drop it to save time.
3. **Receivers are `rx_id` 1 and 2, not 0 and 1.** Arrays are named by the board's
   own reported id (`rx1_iq`, `rx2_iq`), never by argument order.

## Two machines

| | Mac (analysis) | Windows laptop (capture only) |
|---|---|---|
| ESP-IDF, flashing | yes | **no** |
| Analysis, plotting, YOLO | yes | **no** |
| Camera recording | yes | no |
| Reads one receiver over USB | yes | yes |

The Windows laptop exists for one reason: the two receivers must sit further apart
than one set of USB cables reaches. It captures RX2 and nothing else.

---

## If you are on the Windows capture laptop

### What you are here to do

Run `collect_csi.py` against one board and hand the resulting `.npz` back. That is
all. **Do not** run analysis, install ESP-IDF, reflash anything, or modify files
under `data/`. If asked to do any of those, say they belong on the Mac.

### Setup (once)

```
pip install numpy pyserial
```

That is the entire dependency list for capture. `scipy`, `opencv` and `ultralytics`
are analysis-only and are not needed here.

Plug the board in and check **Device Manager → Ports (COM & LPT)**. A yellow warning
triangle means the FTDI VCP driver is missing — get it from ftdichip.com.

### Confirm which board this is

```
python BSC/identify.py
```

Port discovery matches on USB vendor ID, so it works without knowing the COM number.
It must report **`RX (rx_id=2)`**. If it reports `rx_id=1` you have the wrong board —
the two are not interchangeable, and swapping them mirrors every position in the
session. Reflashing can only happen on the Mac.

If it reports `silent`, the transmitter is not powered. Fix that before recording;
a silent capture looks like a successful one until analysis.

### Record

The Mac runs the cues, the camera and RX1. This machine runs RX2 only.

```
python BSC/collect_csi.py -p COM3 --session <name>_rx2 -d <seconds>
```

- Use the **same session name** the Mac is using, suffixed `_rx2`.
- **Start this before the Mac**, and give it ~30 s more duration so it fully brackets
  the Mac's recording.
- Checkpoints land on disk every 120 s, so a crash costs at most two minutes.

Clock skew between the two laptops does not matter. The receivers are aligned on
`packet_id` — the transmitter's own packet counter, carried in every frame — so
pairing is exact regardless of host time. Verified at 100 % overlap on a previous
two-receiver run.

### After each session, report

- packets captured, duration, mean rate
- CRC errors, resyncs, bad frames (printed in the summary)
- any gap over 100 ms

If the rate is not ~100 Hz, or CRC errors are non-zero, say so plainly rather than
reporting success. A degraded capture is worth knowing about while the setup is
still standing.

### Getting data back

By USB stick or Drive — **not git**. Sessions run to tens of MB and GitHub rejects
files over 100 MB. `data/` is gitignored for exactly this reason.

---

## Current state (2026-08-24)

**Established:** person inside the Fresnel zone scores 3.66 on the motion metric
versus 1.10–1.29 outside — roughly 3× separation. This is the thesis result.

**Negative, with a measured cause:** respiration is not recoverable. Following
Yiğitler's Chapter 6 batch-DFT estimator against counted ground truth gives
ε\_% of 12–18 % where he reports 87.5 %, at an SNR of −9.6 to −11.7 dB against his
−5 dB threshold. Two causes, both quantified:

- **Link length.** The body-scattered path falls as 1/(r₁²r₂²) while the direct path
  only falls as 1/d², so a 5.06 m link buries the reflection. Shortening to 2 m is
  worth **+7.6 dB** and alone clears the threshold.
- **Frequency diversity.** The 108 CSI values are 52 LLTF + 56 HT-LTF — two channel
  estimates of the *same* 20 MHz band, whose coherence bandwidth is ~12 MHz. Effective
  diversity is **2.1**, not 108, and no choice of subcarriers raises it. Yiğitler had
  16 channels over 80 MHz. Worth **+2.3 dB** to fix, and it needs firmware.

### Geometry for the next session

TX **2.0 m** out, centred between the two receivers. Receivers as far apart as the
room allows, at 75 cm height. At 130 cm apart the links cross at 33°, which is good;
below ~20° the second receiver adds little. Fresnel half-width at the midpoint of a
2.1 m link is **26 cm**, not the 40 cm taped for the old 5.06 m geometry — re-tape.

### Planned sessions

| session | duration | purpose |
|---|---|---|
| empty room | 5 min | control for the new geometry; the old one was 5.06 m / 1 RX and no longer applies |
| Fresnel | 7 min | inside vs outside, both links — the headline two-receiver result |
| breathing | 7 min | now above threshold at 2 m; count breaths per segment, do not pace |
| walking | 30 min | only if the CNN is to be trained on two links |
