# ESP32 CSI Setup — Flashing Guide (Windows)

## Prerequisites

Install pyserial once:
```powershell
python -m pip install pyserial
```

PlatformIO is at:
```
C:\Users\irfan\.platformio\penv\Scripts\pio.exe
```

Add a shortcut in PowerShell (paste into your session):
```powershell
Set-Alias pio "C:\Users\irfan\.platformio\penv\Scripts\pio.exe"
```

---

## Step 1 — Build esp_sender

```powershell
Set-Alias pio "C:\Users\irfan\.platformio\penv\Scripts\pio.exe"
cd C:\Users\irfan\projects\RF\Malak\esp_sender
pio run
```

First build downloads toolchain (~5 min). Subsequent builds are fast.

---

## Step 2 — Flash esp_sender

**Plug in the sender ESP now.**

Check its port:
```powershell
pio device list
```

Flash (replace `COM3` with the actual port):
```powershell
pio run --target upload --upload-port COM3
```

If upload fails with "Failed to connect":
- Hold the **BOOT** button on the ESP32
- Press and release **EN** (reset) once
- Release **BOOT**
- Re-run the upload command

---

## Step 3 — Build esp_receiver

```powershell
cd C:\Users\irfan\projects\RF\Malak\esp_receiver
pio run
```

---

## Step 4 — Flash esp_receiver

**Unplug sender. Plug in the receiver ESP.**

```powershell
pio device list
```

```powershell
pio run --target upload --upload-port COM3
```

---

## Step 5 — Verify both ESPs work

Open two PowerShell windows.

**Window 1 — Receiver serial monitor** (watch for CSI_DATA lines):
```powershell
Set-Alias pio "C:\Users\irfan\.platformio\penv\Scripts\pio.exe"
cd C:\Users\irfan\projects\RF\Malak\esp_receiver
pio device monitor --port COM3 --baud 115200
```

**Window 2 — Sender serial monitor**:
```powershell
Set-Alias pio "C:\Users\irfan\.platformio\penv\Scripts\pio.exe"
cd C:\Users\irfan\projects\RF\Malak\esp_sender
pio device monitor --port COM4 --baud 115200
```

Both ESPs must be plugged in simultaneously. After ~5 seconds the sender connects and the receiver starts printing `CSI_DATA,...` lines at ~100 Hz.

---

## Step 6 — Log CSI to CSV

With receiver plugged in:
```powershell
cd C:\Users\irfan\projects\RF\Malak
python scripts\log_serial.py COM3
```

Or let it auto-detect the port:
```powershell
python scripts\log_serial.py
```

Data is saved to `data\csi_log.csv`.

---

## CSV Format

```
rssi,rate,noise_floor,csi_len,csi_values
-55,12,161,128,-3,2,1,-4,...
```

| Column | Meaning |
|---|---|
| rssi | Received signal strength (dBm) |
| rate | PHY rate index |
| noise_floor | Noise floor (raw, 0.25 dBm units) |
| csi_len | Number of CSI bytes |
| csi_values | Alternating imag/real pairs per subcarrier |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `pio: command not found` | Use full path or run `Set-Alias pio "C:\Users\irfan\.platformio\penv\Scripts\pio.exe"` |
| Upload fails | Hold BOOT, tap EN, release BOOT, retry upload |
| No CSI_DATA lines | Sender not connected yet; wait 5s after both boards boot |
| `No module named serial` | Run `python -m pip install pyserial` |
