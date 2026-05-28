import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler


def hampel_filter(data, window_size=5, threshold=3):
    """Replace outliers with the local median using the Hampel filter.

    data: 1D numpy array
    """
    filtered = data.copy()
    n = len(data)
    for i in range(window_size, n - window_size):
        window = data[i - window_size:i + window_size + 1]
        median = np.median(window)
        mad = np.median(np.abs(window - median))
        if mad == 0:
            continue
        if np.abs(data[i] - median) > threshold * mad:
            filtered[i] = median
    return filtered


def butter_lowpass(data, cutoff=2.0, fs=100.0, order=4):
    """Apply a zero-phase Butterworth low-pass filter.

    data: 1D numpy array
    cutoff: cutoff frequency in Hz
    fs: sampling frequency in Hz
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    # filtfilt performs zero-phase filtering to avoid phase shifts
    filtered = filtfilt(b, a, data)
    return filtered


def remove_static(data, window_size=100):
    """Remove static baseline by subtracting a moving average.

    data: 1D numpy array
    """
    if window_size <= 1:
        return data - np.mean(data)
    kernel = np.ones(window_size) / window_size
    static = np.convolve(data, kernel, mode='same')
    dynamic = data - static
    return dynamic


def normalize_csi(data):
    """Standardize each column (subcarrier) to zero mean and unit variance.

    data: 2D array shape (n_samples, n_subcarriers)
    """
    scaler = StandardScaler()
    return scaler.fit_transform(data)


def preprocess_csi(raw_csi, fs=100.0):
    """Full preprocessing pipeline.

    raw_csi: np.ndarray shape (n_packets, n_subcarriers)
    fs: sampling rate in Hz used for the Butterworth filter
    """
    raw_csi = np.asarray(raw_csi)
    n_packets, n_sub = raw_csi.shape
    filtered = np.zeros_like(raw_csi, dtype=float)

    for i in range(n_sub):
        sub = raw_csi[:, i].astype(float)
        sub = hampel_filter(sub)
        # Guard: if the signal is too short for filtfilt, skip
        if len(sub) > 3 * 4:
            try:
                sub = butter_lowpass(sub, fs=fs)
            except Exception:
                # fallback: skip filtering
                pass
        sub = remove_static(sub, window_size=min(100, max(3, n_packets // 10)))
        filtered[:, i] = sub

    filtered = normalize_csi(filtered)
    return filtered
