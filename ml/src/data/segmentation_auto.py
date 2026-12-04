"""Automatic S1 / systole / S2 / diastole segmentation from the PCG alone.

The app has no ECG and no hand-corrected labels, but the Potes features need
cardiac cycles (``data.segmentation.Cycle``). This module produces the same
``Cycle`` objects from the preprocessed signal (1000 Hz, band-passed, as made by
``data.preprocessing.preprocess``), so ``data.features.extract_features`` works
unchanged::

    cycles = segment_auto(signal, sr=1000)
    features = extract_features(signal, cycles, sr=1000)

How it works (envelope method, no training, no labels):

  1. Envelope: normalised Shannon energy of the signal, smoothed (Liang et al.
     1997, the most used PCG envelope).
  2. Timing: the autocorrelation of the envelope gives the heart-cycle length
     (RR) and the systolic interval (S1 to S2 spacing), the same idea as
     Springer's heart-rate step.
  3. Candidates: peaks of the envelope.
  4. Labelling: a small dynamic program picks the subset of peaks that best
     forms the alternating sequence S1, S2, S1, S2 ... where S1 to S2 is about
     one systolic interval and S2 to S1 about one diastolic interval. Peaks that
     do not fit are skipped; a chain breaks where nothing fits.
  5. Boundaries: each sound starts/ends where its envelope falls below a
     fraction of the peak. Systole starts where S1 ends, diastole where S2 ends.
  6. Cycles: three consecutive labelled sounds S1, S2, S1' of one chain give one
     cycle (S1 start to the next S1 start).

Where the Potes paper is silent (it used Springer's code and, for the challenge
data, hand-corrected labels; it does not describe a label-free segmenter) every
number in ``AUTO_SETTINGS`` is my choice, not theirs. They are set from
physiology and the sound durations in Liu et al. 2016 Table 7 (S1 about 130 ms,
S2 about 105 ms) and were NOT tuned on the holdout database.

Known limits: no ECG means no independent check of which sound is S1; the
labelling relies on S1 to S2 being shorter than S2 to S1, which fails at high
heart rates and in some arrhythmias. Murmurs can hide the sounds. Expect
fewer usable cycles on noisy recordings than with hand labels.

UPGRADE PATH to Springer's HSMM (same output type, so nothing else changes):

  * Springer et al. 2015 (the paper the Challenge code is based on) replace steps
    3 and 4 with a hidden semi-Markov model over the four states. Its
    observations are four envelope-type features per sample: homomorphic
    envelope, Hilbert envelope, a 40-60 Hz power-spectral-density band and a
    wavelet-detail envelope, all resampled to 50 Hz.
  * A logistic-regression classifier per state turns each feature vector into an
    emission probability. It is TRAINED on labelled recordings, which you have
    (annotations/hand_corrected).
  * A duration-dependent Viterbi decoder uses the same RR and systole estimates
    as step 2 as state-duration priors, and returns a state for every sample.
  * Write it as ``segmentation_hsmm.py`` with
    ``segment_hsmm(signal, sr) -> list[Cycle]``, train on development databases
    only, and compare with ``run_segmentation_eval.py``. The repository linked
    in your Links.txt (JPLeRouzic/Physionet_2016) may already contain a Python
    port; I have not read it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.signal import find_peaks

from data.segmentation import CARDIAC_ORDER, Cycle, Segment

__all__ = ["AUTO_SETTINGS", "shannon_envelope", "estimate_timing", "segment_auto",
           "cycles_to_segments", "cycles_to_frame_labels", "STATE_CODES"]

AUTO_SETTINGS: dict[str, Any] = {
    "smooth_s": 0.020,           # envelope smoothing window (s)
    "hr_min_bpm": 40.0,          # slowest heart rate searched
    "hr_max_bpm": 160.0,         # fastest heart rate searched
    "octave_max_rr_s": 0.5,      # the octave check applies only to cycle lags shorter than this
                                 # (heart rates above 120 bpm are read as half rate: a known limit)
    "octave_ratio": 0.75,        # prefer 2x / 3x the best lag when it is at least this share as strong
    "sys_min_s": 0.15,           # shortest systolic interval searched (peak to peak)
    "min_peak_distance_s": 0.08, # candidate peaks closer than this are merged
    "peak_prominence": 0.10,     # candidate prominence, as a share of the 98th percentile
    "min_autocorr": 0.10,        # below this the recording is called aperiodic (white noise gives about 0.08)
    "sigma_sys": 0.25,           # timing spread (share of expected) of S1 -> S2
    "sigma_dia": 0.30,           # timing spread (share of expected) of S2 -> S1
    "max_gap_factor": 1.9,       # a sound farther than this x expected cannot follow
    "min_gap_factor": 0.45,      # ... or closer than this x expected
    "strength_weight": 1.5,      # reward for loud peaks in the labelling
    "skip_weight": 1.0,          # cost of ignoring a loud peak
    "break_cost": 6.0,           # cost of starting a new chain
    "lookback": 6,               # how many earlier peaks a sound may follow
    "edge_fraction": 0.08,       # sound edge where envelope falls below this x peak (matches S1 ~130 ms, S2 ~105 ms)
    "max_half_width_s": 0.12,    # sounds are never wider than twice this
    "max_cycle_s": 2.5,          # Potes: longest cycle in the data is 2.5 s
    "min_cycle_s": 0.30,
}

STATE_CODES = {"S1": 1, "systole": 2, "S2": 3, "diastole": 4}      # 0 = unlabelled


def _settings(overrides: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Defaults updated with ``overrides``; unknown keys are an error."""
    merged = dict(AUTO_SETTINGS)
    if overrides:
        unknown = set(overrides) - set(merged)
        if unknown:
            raise KeyError(f"unknown segmentation setting(s): {sorted(unknown)}")
        merged.update(overrides)
    return merged


# ------------------------------------------------------------------ envelope
def shannon_envelope(signal: np.ndarray, sr: float, smooth_s: float = 0.02) -> np.ndarray:
    """Normalised average Shannon energy envelope (Liang et al. 1997).

    Args:
        signal: 1-D preprocessed signal.
        sr: Sampling rate in Hz.
        smooth_s: Length of the moving-average window in seconds.

    Returns:
        An array of the same length, scaled so that its 98th percentile is 1
        (all zeros for a silent signal).

    Raises:
        ValueError: If the signal is not 1-D or contains NaN.
    """
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1:
        raise ValueError("signal must be 1-D")
    if not np.isfinite(x).all():
        raise ValueError("signal contains NaN or infinity")
    peak = np.max(np.abs(x)) if len(x) else 0.0
    if peak == 0:
        return np.zeros(len(x))
    x2 = (x / peak) ** 2
    energy = -x2 * np.log(x2 + 1e-12)
    n = max(1, int(round(smooth_s * sr)))
    smooth = np.convolve(energy, np.ones(n) / n, mode="same")
    scale = np.percentile(smooth, 98)
    return smooth / scale if scale > 0 else np.zeros(len(x))


# -------------------------------------------------------------------- timing
def estimate_timing(envelope: np.ndarray, sr: float,
                    settings: Optional[Mapping[str, Any]] = None
                    ) -> Optional[tuple[float, float, float]]:
    """Heart-cycle length and systolic interval from the envelope autocorrelation.

    Args:
        envelope: Output of ``shannon_envelope``.
        sr: Sampling rate in Hz.
        settings: Overrides for ``AUTO_SETTINGS``.

    Returns:
        ``(rr_s, sys_s, strength)``: heart-cycle length and peak-to-peak S1 to S2
        interval in seconds, and the normalised autocorrelation at the cycle
        lag (0 to 1). ``None`` if the signal is too short or not periodic.
    """
    cfg = _settings(settings)
    x = np.asarray(envelope, dtype=float)
    lag_min = int(round(60.0 / cfg["hr_max_bpm"] * sr))
    lag_max = int(round(60.0 / cfg["hr_min_bpm"] * sr))
    if len(x) < 3 * lag_max or not np.any(x):
        return None
    x = x - x.mean()
    nfft = 1 << (2 * len(x) - 1).bit_length()
    spectrum = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spectrum * np.conj(spectrum))[:lag_max + 1]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    rr_lag = lag_min + int(np.argmax(ac[lag_min:lag_max + 1]))
    # Octave check: the strongest lag can be the S1-to-S2 spacing or half a cycle.
    # Prefer a whole multiple of it when that lag is almost as strong.
    for k in (2, 3):
        if rr_lag / sr >= cfg["octave_max_rr_s"]:
            break                       # a plausible heart rate (<= 120 bpm): trust it
        centre = k * rr_lag
        lo, hi = int(centre * 0.93), min(lag_max, int(centre * 1.07))
        if hi <= lo:
            break
        cand = lo + int(np.argmax(ac[lo:hi + 1]))
        if ac[cand] >= cfg["octave_ratio"] * ac[rr_lag]:
            rr_lag = cand
            break
    strength = float(ac[rr_lag])
    if strength < cfg["min_autocorr"]:
        return None
    sys_lo = int(round(cfg["sys_min_s"] * sr))
    sys_hi = max(sys_lo + 1, int(round(0.5 * rr_lag)))
    sys_lag = sys_lo + int(np.argmax(ac[sys_lo:sys_hi]))
    return rr_lag / sr, sys_lag / sr, strength


# ----------------------------------------------------------------- labelling
def _label_peaks(times: np.ndarray, heights: np.ndarray, rr: float, sys: float,
                 cfg: Mapping[str, Any]) -> list[list[tuple[int, int]]]:
    """Chooses and labels peaks as alternating S1 (0) / S2 (1) sounds.

    A dynamic program (Viterbi) over the candidate peaks along ONE path of chosen
    peaks. Costs:

      * a chosen peak costs ``-strength_weight * height`` (loud peaks are cheap);
      * an ignored peak costs ``skip_weight * height``;
      * a "link" from one chosen sound to the next must alternate S1/S2 and costs
        the squared, scaled deviation of the gap from the expected systolic
        (S1 to S2) or diastolic (S2 to S1) interval;
      * a "break" (any gap, any labels) costs ``break_cost``; cycles are never
        built across a break.

    Args:
        times: Peak times in seconds.
        heights: Peak heights (envelope units).
        rr: Heart-cycle length in seconds.
        sys: Systolic interval (S1 to S2 peak spacing) in seconds.
        cfg: Settings (see ``AUTO_SETTINGS``).

    Returns:
        Chains of consecutive linked sounds; each chain is a list of
        ``(peak_index, state)`` with state 0 = S1, 1 = S2, strictly alternating.
    """
    n = len(times)
    dia = max(rr - sys, 0.05)
    expected = (sys, dia)                       # gap that FOLLOWS a sound of state 0 / 1
    sigma = (cfg["sigma_sys"] * sys, cfg["sigma_dia"] * dia)
    pre = np.concatenate([[0.0], np.cumsum(heights)])          # pre[i] = sum of heights[:i]
    skip = cfg["skip_weight"]
    inf = float("inf")
    best = np.full((n, 2), inf)
    back: list[list[Optional[tuple[int, int, bool]]]] = [[None, None] for _ in range(n)]
    for i in range(n):
        unary = -cfg["strength_weight"] * heights[i]
        for s in (0, 1):
            best[i, s] = skip * pre[i] + unary             # path starts here
        for j in range(i - 1, max(-1, i - 1 - int(cfg["lookback"])), -1):
            gap = times[i] - times[j]
            between = skip * (pre[i] - pre[j + 1])           # ignored peaks between j and i
            for s_prev in (0, 1):
                prev = best[j, s_prev]
                if not np.isfinite(prev):
                    continue
                exp = expected[s_prev]
                if cfg["min_gap_factor"] * exp <= gap <= cfg["max_gap_factor"] * exp:
                    cost = prev + between + unary + ((gap - exp) / sigma[s_prev]) ** 2
                    if cost < best[i, 1 - s_prev]:
                        best[i, 1 - s_prev], back[i][1 - s_prev] = cost, (j, s_prev, True)
                for s in (0, 1):                              # a break: any labels
                    cost = prev + between + unary + cfg["break_cost"]
                    if cost < best[i, s]:
                        best[i, s], back[i][s] = cost, (j, s_prev, False)
    totals = best + skip * (pre[n] - pre[1:])[:, None]       # ignored peaks after the path
    i, s = np.unravel_index(int(np.argmin(totals)), totals.shape)
    path: list[tuple[int, int, bool]] = []                   # (peak, state, linked-to-previous)
    node: Optional[tuple[int, int]] = (int(i), int(s))
    while node is not None:
        step = back[node[0]][node[1]]
        path.append((node[0], node[1], bool(step and step[2])))
        node = (step[0], step[1]) if step else None
    path.reverse()
    chains: list[list[tuple[int, int]]] = []
    for peak, state, linked in path:
        if linked and chains:
            chains[-1].append((peak, state))
        else:
            chains.append([(peak, state)])
    return chains


def _sound_extent(env: np.ndarray, peak: int, sr: float, cfg: Mapping[str, Any]
                  ) -> tuple[int, int]:
    """Start and end sample of the sound around an envelope peak."""
    limit = int(round(cfg["max_half_width_s"] * sr))
    level = cfg["edge_fraction"] * env[peak]
    lo = peak
    while lo > max(0, peak - limit) and env[lo] > level:
        lo -= 1
    hi = peak
    while hi < min(len(env) - 1, peak + limit) and env[hi] > level:
        hi += 1
    return lo, hi


def _resolve_overlap(env: np.ndarray, left_peak: int, right_peak: int, left_end: int,
                     right_start: int) -> tuple[int, int]:
    """Makes two neighbouring sounds touch without overlapping.

    If the end of the left sound is not before the start of the right sound,
    both are moved to the quietest point of the envelope between the two peaks.

    Args:
        env: Envelope.
        left_peak: Peak sample of the left sound.
        right_peak: Peak sample of the right sound.
        left_end: End sample of the left sound.
        right_start: Start sample of the right sound.

    Returns:
        ``(left_end, right_start)``, with ``left_end < right_start`` whenever the
        peaks are at least two samples apart.
    """
    if left_end < right_start:
        return left_end, right_start
    valley = left_peak + int(np.argmin(env[left_peak:right_peak + 1]))
    valley = min(max(valley, left_peak), right_peak - 1)
    return valley, valley + 1


def segment_auto(signal: np.ndarray, sr: float = 1000,
                 settings: Optional[Mapping[str, Any]] = None) -> list[Cycle]:
    """Finds the cardiac cycles of a preprocessed PCG without ECG or labels.

    Args:
        signal: 1-D preprocessed signal (see ``data.preprocessing.preprocess``).
        sr: Sampling rate of ``signal`` in Hz.
        settings: Overrides for ``AUTO_SETTINGS``.

    Returns:
        Complete (non-truncated) ``Cycle`` objects with sample indices into
        ``signal``, in time order. An empty list if the recording is too short,
        silent or not periodic; ``extract_features`` then raises
        ``NotEnoughCycles`` as it does for a bad hand-labelled recording.

    Raises:
        ValueError: If ``signal`` is not 1-D or contains NaN/infinity.
    """
    cfg = _settings(settings)
    env = shannon_envelope(signal, sr, cfg["smooth_s"])
    timing = estimate_timing(env, sr, cfg)
    if timing is None:
        return []
    rr, sys, _ = timing
    peaks, _ = find_peaks(env, distance=max(1, int(round(cfg["min_peak_distance_s"] * sr))),
                          prominence=cfg["peak_prominence"])
    if len(peaks) < 3:
        return []
    times = peaks / sr
    heights = np.minimum(env[peaks], 3.0)
    chains = _label_peaks(times, heights, rr, sys, cfg)

    cycles: list[Cycle] = []
    for chain in chains:
        sounds = [(peaks[i], s) for i, s in chain]
        for k in range(len(sounds) - 2):
            (p1, s1), (p2, s2), (p3, s3) = sounds[k:k + 3]
            if (s1, s2, s3) != (0, 1, 0):
                continue
            a, b = _sound_extent(env, int(p1), sr, cfg)
            c, d = _sound_extent(env, int(p2), sr, cfg)
            e, _ = _sound_extent(env, int(p3), sr, cfg)
            b, c = _resolve_overlap(env, int(p1), int(p2), b, c)
            d, e = _resolve_overlap(env, int(p2), int(p3), d, e)
            bounds = [a, b, c, d, e]
            length = (e - a) / sr
            if not all(x < y for x, y in zip(bounds, bounds[1:])):
                continue
            if not cfg["min_cycle_s"] <= length <= cfg["max_cycle_s"]:
                continue
            cycles.append(Cycle(a, b, c, d, e))
    # a sound belongs to one cycle only: keep non-overlapping cycles, earliest first
    cycles.sort(key=lambda cy: cy.s1_start)
    kept: list[Cycle] = []
    for cy in cycles:
        if not kept or cy.s1_start >= kept[-1].s1_start + int(0.5 * (kept[-1].end - kept[-1].s1_start)):
            kept.append(cy)
    return kept


# ---------------------------------------------------------- label conversion
def cycles_to_segments(cycles: Sequence[Cycle], sr: float) -> list[Segment]:
    """Converts cycles back to labelled stretches in seconds.

    Args:
        cycles: ``Cycle`` objects (sample indices).
        sr: Sampling rate those indices refer to.

    Returns:
        A time-sorted list of ``Segment`` (S1, systole, S2, diastole per cycle),
        the format of ``data.segmentation.load_segments``; useful for overlay
        plots and for comparing segmentations.
    """
    segments = []
    for cy in cycles:
        for state in CARDIAC_ORDER:
            start, end = cy.state_bounds[state]
            segments.append(Segment(state, start / sr, end / sr))
    return sorted(segments, key=lambda s: s.start)


def cycles_to_frame_labels(cycles: Sequence[Cycle], n_samples: int) -> np.ndarray:
    """Sample-by-sample state codes of a set of cycles.

    Args:
        cycles: ``Cycle`` objects (sample indices).
        n_samples: Length of the signal.

    Returns:
        ``int8`` array: 0 unlabelled, 1 S1, 2 systole, 3 S2, 4 diastole.
    """
    labels = np.zeros(n_samples, dtype=np.int8)
    for cy in cycles:
        for state, (start, end) in cy.state_bounds.items():
            labels[max(0, start):min(n_samples, end)] = STATE_CODES[state]
    return labels
