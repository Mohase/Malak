import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from filters import preprocess_csi


CSV_PATH    = "sample_signal.csv"
TIME_COL    = "time"
SIGNAL_COL  = "amplitude"
WINDOW_S    = 30.0
STEP_S      = 0.5        # coarser step → fewer frames, faster render
FPS         = 15
OUTPUT_FILE = "signal_rolling.mp4"
APPLY_FILTERS: bool = False


def load_signal(path):
    df = pd.read_csv(path)
    time = df[TIME_COL].values.astype(float)
    if SIGNAL_COL in df.columns:
        signal = df[SIGNAL_COL].values.astype(float)
    else:
        cols = [c for c in df.columns if c != TIME_COL]
        signal = df[cols[0]].values.astype(float)
    return time, signal


def main(apply_filters: bool = False, fixed_ymin: float | None = None,
         fixed_ymax: float | None = None, log_scale: bool = False,
         clip_percentile: float | None = None):
    time, signal = load_signal(CSV_PATH)
    t_start, t_end = time[0], time[-1]

    if apply_filters:
        try:
            raw = signal.reshape(-1, 1)
            # estimate sampling frequency from time column
            dt = np.median(np.diff(time))
            fs = 1.0 / dt if dt > 0 else 100.0
            filtered = preprocess_csi(raw, fs=fs)
            signal = filtered[:, 0]
            print("Applied CSI preprocessing pipeline to signal.")
        except Exception as e:
            print(f"Warning: failed to apply filters: {e}")

    frame_starts = np.arange(t_start, t_end - WINDOW_S + STEP_S, STEP_S)
    n_frames = len(frame_starts)
    print(f"Frames: {n_frames}, video length: {n_frames/FPS:.1f}s")

    # Prepare plotting signal; optionally convert to positive values for log scale
    plot_signal = signal.copy()
    if log_scale:
        min_val = plot_signal.min()
        if min_val <= 0:
            offset = abs(min_val) + 1e-6
            plot_signal = plot_signal + offset

    # Optionally compute y-limits robustly by clipping extreme percentiles
    if clip_percentile is not None and clip_percentile > 0.0:
        p_low = float(clip_percentile)
        p_high = 100.0 - float(clip_percentile)
        vmin = np.percentile(plot_signal, p_low)
        vmax = np.percentile(plot_signal, p_high)
        y_pad = (vmax - vmin) * 0.08
        y_min = vmin - y_pad
        y_max = vmax + y_pad
    else:
        y_pad  = (plot_signal.max() - plot_signal.min()) * 0.08
        y_min  = plot_signal.min() - y_pad
        y_max  = plot_signal.max() + y_pad

    # override with fixed values if provided
    if fixed_ymin is not None:
        y_min = fixed_ymin
    if fixed_ymax is not None:
        y_max = fixed_ymax

    fig, ax = plt.subplots(figsize=(10, 3), dpi=80)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.set_xlabel("Time (s)", color="#8b949e")
    ax.set_ylabel(SIGNAL_COL, color="#8b949e")
    ax.set_ylim(y_min, y_max)
    if log_scale:
        ax.set_yscale('log')
    ax.set_xlim(t_start, t_start + WINDOW_S)
    ax.grid(True, color="#21262d", linewidth=0.5, linestyle="--")

    line,      = ax.plot([], [], lw=1.0, color="#58a6ff")
    time_label = ax.text(0.01, 0.95, "", transform=ax.transAxes,
                         color="#e6edf3", fontsize=8, va="top", fontfamily="monospace")
    ax.set_title("Rolling Signal — 30s Window", color="#e6edf3", fontsize=10, pad=8)
    fig.tight_layout()

    def animate(i):
        ws = float(frame_starts[i])
        we = float(frame_starts[i] + WINDOW_S)
        mask = (time >= ws) & (time <= we)
        line.set_data(time[mask], plot_signal[mask])
        ax.set_xlim(ws, we)
        time_label.set_text(f"t = {ws:.1f}s – {we:.1f}s")
        return line, time_label

    ani = animation.FuncAnimation(fig, animate, frames=n_frames,
                                   interval=1000/FPS, blit=False)

    # choose output filename; append _filtered if filters were applied
    output_file = OUTPUT_FILE
    if apply_filters:
        base, ext = os.path.splitext(output_file)
        if not base.endswith("_filtered"):
            output_file = f"{base}_filtered{ext}"

    writer = animation.FFMpegWriter(fps=FPS, bitrate=1200,
                                    extra_args=["-vcodec", "libx264",
                                                "-pix_fmt", "yuv420p",
                                                "-preset", "fast"])
    ani.save(output_file, writer=writer,
             savefig_kwargs={"facecolor": fig.get_facecolor()},
             progress_callback=lambda i, n: print(f"\r{i}/{n}", end="") if i % 20 == 0 else None)
    plt.close()
    print(f"\nDone → {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply-filters", action="store_true",
                        help="Apply CSI preprocessing pipeline to the signal before rendering")
    parser.add_argument("--ymin", type=float, default=None, help="Fix lower amplitude bound for plotting")
    parser.add_argument("--ymax", type=float, default=None, help="Fix upper amplitude bound for plotting")
    parser.add_argument("--log-scale", action="store_true", help="Plot amplitude axis on a log scale")
    parser.add_argument("--clip-percentile", type=float, default=None,
                        help="Robustly compute y-limits by clipping this percentile on both ends (e.g. 1.0)")
    args = parser.parse_args()
    main(apply_filters=args.apply_filters, fixed_ymin=args.ymin,
         fixed_ymax=args.ymax, log_scale=args.log_scale,
         clip_percentile=args.clip_percentile)