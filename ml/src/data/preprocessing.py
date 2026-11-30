"""Preprocessing for PCG recordings, following Potes et al. (2016).

Order used by Potes: resample to 1000 Hz -> band-pass 25-400 Hz -> spike
removal (Schmidt et al., 2010). Normalization is NOT mentioned in the Potes
paper; it is applied here as an optional last step ("iqr" by default,
"zscore" or None also available).

This file is a library only: no plotting, no audio playback, no file writing.
"""
import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt


def resample(audio_file, original_sampling_rate, target_sampling_rate):
    """Resample a 1-D numpy array from one sampling rate to another.

    Args:
        audio_file: numpy array with the signal
        original_sampling_rate: sampling rate of audio_file in Hz
        target_sampling_rate: wanted sampling rate in Hz
    Returns:
        The resampled signal (anti-aliasing is handled by librosa).
    """
    return librosa.resample(
        y=audio_file, orig_sr=original_sampling_rate, target_sr=target_sampling_rate
    )


def bandpass(x, sr, low=25.0, high=400.0, order=4):
    """Zero-phase Butterworth band-pass.

    x     : 1-D numpy array (one recording)
    sr    : sampling rate of x in Hz (1000 after resampling)
    low   : lower cutoff in Hz
    high  : upper cutoff in Hz (must be below sr / 2)
    order : filter order; filtfilt runs it twice, so the effective
            roll-off is steeper than the order suggests
    """
    nyquist = sr / 2
    if not (0 < low < high < nyquist):
        raise ValueError(
            f"Need 0 < low < high < {nyquist} Hz, got low={low}, high={high}"
        )
    # fs=sr lets us give the cutoffs directly in Hz.
    # output="sos" (second-order sections) stays numerically stable at a low
    # cutoff such as 25 Hz; the b/a form with filtfilt can go wrong there.
    sos = butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def remove_spikes(x, sr, window_s=0.5, threshold=3.0, return_count=False):
    """Remove stethoscope-friction spikes (Schmidt et al., 2010).

    The signal is cut into 500 ms windows and the maximum absolute amplitude
    (MAA) of each window is computed. While any window's MAA is more than
    `threshold` times the median MAA, the spike in the loudest window is
    silenced: everything between the zero crossings on each side of the
    window's peak is set to a tiny value. Repeats until no window exceeds
    the threshold. Samples left over at the end (less than one window) are
    kept unchanged.

    Note: written from the published description of the method; small
    index differences from the MATLAB original are possible.

    Returns the cleaned signal, and the number of spikes removed if
    return_count=True.
    """
    x = np.asarray(x, dtype=float).copy()
    if x.ndim != 1:
        raise ValueError("x must be a 1-D array")

    win = int(round(sr * window_s))
    n_windows = len(x) // win
    if n_windows < 3:                      # too short for a meaningful median
        return (x, 0) if return_count else x

    frames = x[: n_windows * win].reshape(n_windows, win)   # a view into x
    maa = np.abs(frames).max(axis=1)
    removed = 0

    # Each pass silences at least one sample, so the loop always ends;
    # max_passes is only a safety net.
    for _ in range(len(x)):
        if not np.any(maa > threshold * np.median(maa)):
            break
        w = int(np.argmax(maa))
        frame = frames[w]
        peak = int(np.argmax(np.abs(frame)))

        # crossings[i] = True means the sign changes between sample i and i+1
        crossings = np.where(np.abs(np.diff(np.sign(frame))) > 1)[0]
        before = crossings[crossings < peak]
        after = crossings[crossings >= peak]
        start = int(before[-1]) + 1 if before.size else 0
        end = int(after[0]) + 1 if after.size else win       # exclusive

        frame[start:end] = 1e-4            # tiny value, as in the original
        maa[w] = np.abs(frame).max()
        removed += 1

    return (x, removed) if return_count else x


def normalize(x):
    """Z-score: subtract the mean, divide by the standard deviation."""
    x = np.asarray(x, dtype=float)
    std = x.std()
    return (x - x.mean()) / std if std > 0 else x - x.mean()


def normalize_iqr(x):
    """Robust scaling: subtract the median, divide by the interquartile range.

    IQR = 75th percentile - 25th percentile. Unlike the standard deviation,
    it is barely affected by a few very loud samples (S1/S2 peaks, leftover
    spikes), so it measures the typical background level of the recording.
    """
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    med = np.median(x)
    return (x - med) / iqr if iqr > 0 else x - med


NORMALIZERS = {"iqr": normalize_iqr, "zscore": normalize, None: lambda x: x}


def normalize_signal(x, method="iqr"):
    """Apply one of the normalizations: "iqr", "zscore" or None (no change)."""
    if method not in NORMALIZERS:
        raise ValueError(f"Unknown normalization {method!r}; use one of {list(NORMALIZERS)}")
    return NORMALIZERS[method](x)


def preprocess(x, sr, target_sr=1000, low=25.0, high=400.0,
               despike=True, normalization="iqr"):
    """Full chain: resample -> band-pass -> spike removal -> normalize.

    Args:
        x: 1-D numpy array, raw recording
        sr: sampling rate of x in Hz (any rate; it is resampled to target_sr)
        normalization: "iqr", "zscore" or None
    Returns:
        (signal, target_sr). The signal is at target_sr.
    """
    if sr != target_sr:
        x = resample(x, sr, target_sr)
    y = bandpass(x, target_sr, low=low, high=high)
    if despike:
        y = remove_spikes(y, target_sr)
    return normalize_signal(y, normalization), target_sr
