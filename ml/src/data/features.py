"""Potes et al. (2016) hand-crafted features: 124 per recording.

    36 time-domain   mean and SD (across cycles) of 18 per-cycle parameters
    36 band power    median power in 9 frequency bands, for each of the 4 states
    52 MFCC          13 coefficients for each of the 4 states

Input: a PREPROCESSED signal (1-D array) and its cardiac cycles (from
data.segmentation). Nothing here depends on a dataset: it only needs the
signal, the cycles and the sampling rate.

Units follow Liu et al. (2016), Table 7, so values can be compared with it:
intervals in milliseconds, ratios in percent.

Choices the Potes paper does not specify (documented here on purpose):
  * Skewness/kurtosis: biased estimators; kurtosis is the plain 4th-moment
    version (a normal signal gives 3), as in MATLAB.
  * SD across cycles uses N-1 (MATLAB default).
  * Band power: periodogram power spectral density with a Hamming window,
    zero-padded to at least POWER_NFFT points; "median power" is the median
    over the FFT bins inside the band. Raw (not log) power.
  * MFCC: computed per state segment with librosa. Settings in FEATURE_SETTINGS
    (n_fft=128, hop=32, 20 mel filters between 25 and 400 Hz, Hamming window).
    A segment shorter than n_fft is zero-padded to n_fft. Coefficient 0 is
    included (13 coefficients: c0..c12), then averaged over the frames of the
    segment, then over the cycles.

NaN / inf handling:
  * A per-cycle value that is NaN or inf (empty or constant state, division
    by zero) is ignored for that parameter only.
  * The mean needs at least 1 valid cycle, the SD at least 2; otherwise that
    feature is NaN.
  * A state shorter than MIN_STATE_SAMPLES samples gives NaN band power / MFCC
    for that cycle.
  * Only complete cycles are used (truncated ones are skipped). If fewer than
    min_cycles remain, NotEnoughCycles is raised.
  * The returned vector may still contain NaN. Filling them (e.g. with the
    TRAINING-set median) is the training pipeline's job, not this file's.
"""
import warnings

import librosa
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

STATES = ("S1", "systole", "S2", "diastole")
SHORT = {"S1": "S1", "systole": "Sys", "S2": "S2", "diastole": "Dia"}

BANDS_HZ = ((25, 45), (45, 65), (65, 85), (85, 105), (105, 125),
            (125, 150), (150, 200), (200, 300), (300, 400))
N_MFCC = 13
MIN_STATE_SAMPLES = 8        # shorter states give NaN band power / MFCC
POWER_NFFT = 1024

FEATURE_SETTINGS = {         # logged with each experiment
    "bands_hz": BANDS_HZ,
    "n_mfcc": N_MFCC,
    "mfcc_n_fft": 128,
    "mfcc_hop_length": 32,
    "mfcc_n_mels": 20,
    "mfcc_fmin_hz": 25.0,
    "mfcc_fmax_hz": 400.0,
    "power_nfft": POWER_NFFT,
    "min_state_samples": MIN_STATE_SAMPLES,
}

# ------------------------------------------------------------------- names
_TIME_PARAMS = (
    "RR", "IntS1", "IntS2", "IntSys", "IntDia",
    "Ratio_SysRR", "Ratio_DiaRR", "Ratio_SysDia",
    "Amp_SysS1", "Amp_DiaS2",
    "Skew_S1", "Skew_Sys", "Skew_S2", "Skew_Dia",
    "Kurt_S1", "Kurt_Sys", "Kurt_S2", "Kurt_Dia",
)
TIME_NAMES = [f"{pre}_{p}" for p in _TIME_PARAMS for pre in ("m", "sd")]
POWER_NAMES = [f"Pow_{SHORT[s]}_{lo}_{hi}" for s in STATES for lo, hi in BANDS_HZ]
MFCC_NAMES = [f"MFCC_{SHORT[s]}_c{k}" for s in STATES for k in range(N_MFCC)]
FEATURE_NAMES = TIME_NAMES + POWER_NAMES + MFCC_NAMES        # 36 + 36 + 52 = 124

GROUPS = {"time": TIME_NAMES, "power": POWER_NAMES, "mfcc": MFCC_NAMES}


class NotEnoughCycles(ValueError):
    """Raised when a recording has too few complete cycles to compute features."""


def get_feature_names(groups=("time", "power", "mfcc")):
    """Names of the features in the chosen groups, in output order.

    Args:
        groups: Any of ``"time"``, ``"power"``, ``"mfcc"``.

    Returns:
        List of feature names.
    """
    return [n for g in groups for n in GROUPS[g]]


# ------------------------------------------------------------ time domain
def _ratio(a, b):
    """Returns ``a / b``, or NaN when ``b`` is zero, so a missing ratio abstains instead of crashing."""
    return a / b if b else np.nan


def _time_params(signal, cycle, sr):
    """The 18 per-cycle parameters of one cycle."""
    ms = 1000.0 / sr
    bounds = cycle.state_bounds
    seg = {s: signal[a:z] for s, (a, z) in bounds.items()}
    dur = {s: (z - a) * ms for s, (a, z) in bounds.items()}
    rr = cycle.length * ms
    amp = {s: float(np.mean(np.abs(x))) if len(x) else np.nan for s, x in seg.items()}

    out = {
        "RR": rr,
        "IntS1": dur["S1"], "IntS2": dur["S2"],
        "IntSys": dur["systole"], "IntDia": dur["diastole"],
        "Ratio_SysRR": 100 * _ratio(dur["systole"], rr),
        "Ratio_DiaRR": 100 * _ratio(dur["diastole"], rr),
        "Ratio_SysDia": 100 * _ratio(dur["systole"], dur["diastole"]),
        "Amp_SysS1": 100 * _ratio(amp["systole"], amp["S1"]),
        "Amp_DiaS2": 100 * _ratio(amp["diastole"], amp["S2"]),
    }
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for s in STATES:
            x = seg[s]
            out[f"Skew_{SHORT[s]}"] = float(skew(x)) if len(x) >= 4 else np.nan
            out[f"Kurt_{SHORT[s]}"] = float(kurtosis(x, fisher=False)) if len(x) >= 4 else np.nan
    return out


def _mean_sd(values):
    """Mean and SD (N-1) over the finite values only."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    mean = float(v.mean()) if v.size >= 1 else np.nan
    sd = float(v.std(ddof=1)) if v.size >= 2 else np.nan
    return mean, sd


def _time_features(signal, cycles, sr):
    """Time-domain features of a recording.

    For every per-cycle parameter (intervals, ratios, amplitude ratios, skewness, kurtosis)
    the mean and the standard deviation over the cycles are returned.

    Args:
        signal: Preprocessed signal.
        cycles: Complete cardiac cycles.
        sr: Sampling rate in Hz.

    Returns:
        Dictionary ``m_<parameter>`` / ``sd_<parameter>`` -> value.
    """
    per_cycle = [_time_params(signal, c, sr) for c in cycles]
    feats = {}
    for p in _TIME_PARAMS:
        feats[f"m_{p}"], feats[f"sd_{p}"] = _mean_sd([c[p] for c in per_cycle])
    return feats


# ---------------------------------------------------------- band power
def _band_powers(x, sr):
    """Median power in each band for one state segment (NaN if too short)."""
    if len(x) < MIN_STATE_SAMPLES:
        return np.full(len(BANDS_HZ), np.nan)
    window = np.hamming(len(x))
    nfft = max(POWER_NFFT, 1 << (len(x) - 1).bit_length())
    spectrum = np.fft.rfft(x * window, n=nfft)
    psd = np.abs(spectrum) ** 2 / (sr * np.sum(window ** 2))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    return np.array([np.median(psd[(freqs >= lo) & (freqs < hi)]) for lo, hi in BANDS_HZ])


def _mfcc(x, sr):
    """13 MFCCs of one state segment, averaged over its frames (NaN if too short)."""
    if len(x) < MIN_STATE_SAMPLES:
        return np.full(N_MFCC, np.nan)
    n_fft = FEATURE_SETTINGS["mfcc_n_fft"]
    x = np.asarray(x, dtype=np.float32)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = librosa.feature.mfcc(
            y=x, sr=sr, n_mfcc=N_MFCC, n_fft=n_fft,
            hop_length=FEATURE_SETTINGS["mfcc_hop_length"],
            n_mels=FEATURE_SETTINGS["mfcc_n_mels"],
            fmin=FEATURE_SETTINGS["mfcc_fmin_hz"],
            fmax=min(FEATURE_SETTINGS["mfcc_fmax_hz"], sr / 2),
            window="hamming", center=False,
        )
    return m.mean(axis=1)


def _mean_over_cycles(rows):
    """Column-wise mean over cycles, ignoring non-finite values."""
    a = np.asarray(rows, dtype=float)
    a[~np.isfinite(a)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # 'mean of empty slice'
        return np.nanmean(a, axis=0)


def _spectral_features(signal, cycles, sr, power=True, mfcc=True):
    """Frequency-domain features, one set per heart-sound state.

    For each state (S1, systole, S2, diastole) and each cycle the band powers and the MFCCs
    are computed, then averaged over the cycles.

    Args:
        signal: Preprocessed signal.
        cycles: Complete cardiac cycles.
        sr: Sampling rate in Hz.
        power: Compute the 9 band powers per state.
        mfcc: Compute the 13 MFCCs per state.

    Returns:
        Dictionary ``Pow_<state>_<low>_<high>`` and ``MFCC_<state>_c<k>`` -> value.
    """
    feats = {}
    for s in STATES:
        segments = [signal[c.state_bounds[s][0]:c.state_bounds[s][1]] for c in cycles]
        if power:
            m = _mean_over_cycles([_band_powers(x, sr) for x in segments])
            feats.update({f"Pow_{SHORT[s]}_{lo}_{hi}": v for (lo, hi), v in zip(BANDS_HZ, m)})
        if mfcc:
            m = _mean_over_cycles([_mfcc(x, sr) for x in segments])
            feats.update({f"MFCC_{SHORT[s]}_c{k}": v for k, v in enumerate(m)})
    return feats


# ------------------------------------------------------------- main entry
def extract_features(signal, cycles, sr=1000, min_cycles=2,
                     groups=("time", "power", "mfcc")):
    """Potes features for one recording.

    signal : 1-D preprocessed signal
    cycles : list of Cycle from data.segmentation (indices into `signal`)
    sr     : sampling rate of `signal` (Hz); must be at least 800 for the
             300-400 Hz band
    groups : which feature groups to compute (any of "time", "power", "mfcc");
             the default gives all 124
    Returns a pandas Series indexed by feature name (see FEATURE_NAMES).
    Raises NotEnoughCycles if fewer than min_cycles complete cycles exist.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1:
        raise ValueError("signal must be 1-D")
    if sr / 2 < BANDS_HZ[-1][1]:
        raise ValueError(f"sr={sr} Hz is too low for the {BANDS_HZ[-1][1]} Hz band")
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups {sorted(unknown)}")

    usable = [c for c in cycles
              if not getattr(c, "truncated", False) and 0 <= c.s1_start and c.end <= len(signal)]
    if len(usable) < min_cycles:
        raise NotEnoughCycles(f"{len(usable)} usable cycle(s); need at least {min_cycles}")

    feats = {}
    if "time" in groups:
        feats.update(_time_features(signal, usable, sr))
    if "power" in groups or "mfcc" in groups:
        feats.update(_spectral_features(signal, usable, sr,
                                        power="power" in groups, mfcc="mfcc" in groups))
    names = get_feature_names(groups)
    return pd.Series([feats[n] for n in names], index=names, name="features", dtype=float)
