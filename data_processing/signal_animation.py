
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

CSV_PATH    = "sample_signal.csv"
TIME_COL    = "time"
SIGNAL_COL  = "amplitude"
WINDOW_S    = 30.0
STEP_S      = 0.5        # coarser step → fewer frames, faster render
FPS         = 15
OUTPUT_FILE = "signal_rolling.mp4"

df     = pd.read_csv(CSV_PATH)
time   = df[TIME_COL].values.astype(float)
signal = df[SIGNAL_COL].values.astype(float)
t_start, t_end = time[0], time[-1]

frame_starts = np.arange(t_start, t_end - WINDOW_S + STEP_S, STEP_S)
n_frames = len(frame_starts)
print(f"Frames: {n_frames}, video length: {n_frames/FPS:.1f}s")

y_pad  = (signal.max() - signal.min()) * 0.08
y_min  = signal.min() - y_pad
y_max  = signal.max() + y_pad

fig, ax = plt.subplots(figsize=(10, 3), dpi=80)
fig.patch.set_facecolor("#0e1117")
ax.set_facecolor("#161b22")
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")
ax.tick_params(colors="#8b949e", labelsize=8)
ax.set_xlabel("Time (s)", color="#8b949e")
ax.set_ylabel(SIGNAL_COL, color="#8b949e")
ax.set_ylim(y_min, y_max)
ax.set_xlim(t_start, t_start + WINDOW_S)
ax.grid(True, color="#21262d", linewidth=0.5, linestyle="--")

line,      = ax.plot([], [], lw=1.0, color="#58a6ff")
time_label = ax.text(0.01, 0.95, "", transform=ax.transAxes,
                     color="#e6edf3", fontsize=8, va="top", fontfamily="monospace")
ax.set_title("Rolling Signal — 30s Window", color="#e6edf3", fontsize=10, pad=8)
fig.tight_layout()

def animate(i):
    ws, we = frame_starts[i], frame_starts[i] + WINDOW_S
    mask = (time >= ws) & (time <= we)
    line.set_data(time[mask], signal[mask])
    ax.set_xlim(ws, we)
    time_label.set_text(f"t = {ws:.1f}s – {we:.1f}s")
    return line, time_label

ani = animation.FuncAnimation(fig, animate, frames=n_frames,
                               interval=1000/FPS, blit=False)

writer = animation.FFMpegWriter(fps=FPS, bitrate=1200,
                                extra_args=["-vcodec", "libx264",
                                            "-pix_fmt", "yuv420p",
                                            "-preset", "fast"])
ani.save(OUTPUT_FILE, writer=writer,
         savefig_kwargs={"facecolor": fig.get_facecolor()},
         progress_callback=lambda i, n: print(f"\r{i}/{n}", end="") if i % 20 == 0 else None)
plt.close()
print(f"\nDone → {OUTPUT_FILE}")