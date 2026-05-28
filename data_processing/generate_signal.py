"""Generate synthetic signal(s) with blended noise for testing preprocessing.

Produces a CSV with a `time` column and one or more subcarrier columns.

Usage example:
  python generate_signal.py --duration 120 --fs 100 --n-sub 4 --out sample_signal.csv
"""
import argparse
import numpy as np
import pandas as pd


def make_blended_signal(duration=60.0, fs=100.0, n_sub=1,
                        movement_freq=0.5, movement_amp=1.0,
                        white_std=0.2, hf_amp=0.1,
                        spike_prob=0.0005, spike_amp=5.0,
                        drift_amp=0.2, multipath_count=3, multipath_amp=0.8,
                        seed=None):
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1.0 / fs)
    n = len(t)

    signals = np.zeros((n, n_sub), dtype=float)

    # static multipath baseline (different phase per subcarrier)
    for s in range(n_sub):
        baseline = np.zeros(n)
        for k in range(multipath_count):
            f = rng.uniform(0.05, 5.0)  # low-to-mid freq reflections
            phi = rng.uniform(0, 2 * np.pi)
            baseline += multipath_amp * (1.0 / (k + 1)) * np.sin(2 * np.pi * f * t + phi)

        # slow movement component (human motion)
        mv_phase = rng.uniform(0, 2 * np.pi)
        movement = movement_amp * np.sin(2 * np.pi * movement_freq * t + mv_phase)

        # optional movement bursts (envelope) to simulate intermittent activity
        burst = np.zeros(n)
        n_bursts = max(1, int(duration / 20))
        for _ in range(n_bursts):
            center = rng.uniform(0, duration)
            width = rng.uniform(1.0, 6.0)
            envelope = np.exp(-0.5 * ((t - center) / width) ** 2)
            burst += envelope * rng.uniform(0.5, 1.5)
        movement *= (0.4 + 0.6 * burst / (burst.max() + 1e-12))

        # high-frequency WiFi-ish noise (coherent tones)
        hf = np.zeros(n)
        for _ in range(5):
            f = rng.uniform(20.0, min(0.48 * fs, 60.0))
            phi = rng.uniform(0, 2 * np.pi)
            hf += hf_amp * np.sin(2 * np.pi * f * t + phi)

        # white gaussian noise
        white = rng.normal(0.0, white_std, size=n)

        # slow thermal drift (random walk scaled)
        steps = rng.normal(0.0, 1.0, size=n) * (drift_amp / np.sqrt(fs))
        drift = np.cumsum(steps)

        # sparse spikes / outliers
        spikes = np.zeros(n)
        mask = rng.random(n) < spike_prob
        spikes[mask] = rng.normal(0.0, spike_amp, size=mask.sum())

        # combine components with slight per-subcarrier variation
        scale = 1.0 + rng.normal(0.0, 0.05)
        signals[:, s] = scale * (baseline + movement + hf + white + drift + spikes)

    return t, signals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--n-sub", type=int, default=1)
    parser.add_argument("--out", type=str, default="sample_signal.csv")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    t, signals = make_blended_signal(duration=args.duration, fs=args.fs,
                                     n_sub=args.n_sub, seed=args.seed)

    # build DataFrame: time + columns
    df = pd.DataFrame({"time": t})
    if signals.shape[1] == 1:
        df['amplitude'] = signals[:, 0]
    else:
        for i in range(signals.shape[1]):
            df[f'sc{i}'] = signals[:, i]

    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({signals.shape[0]} samples, {signals.shape[1]} subcarriers)")


if __name__ == "__main__":
    main()
