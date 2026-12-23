"""Heart-sound state annotations -> cardiac cycles.

Design (so it works with any dataset):
  1. A LOADER reads one annotation file in a dataset-specific format and
     returns Segments in SECONDS (state, start, end). Seconds do not depend on
     any sampling rate.
  2. segments_to_cycles() turns Segments into Cycles in SAMPLES at whatever
     rate you ask for (e.g. the 1000 Hz of the preprocessed signal).
  3. get_cycles(recording_id) does both for a recording listed in the master
     table, using the active dataset's settings from config.py.

A new dataset only needs an entry in config.DATASETS and, if its files have a
new format, one loader registered with register_loader().

A cycle is S1, systole, S2, diastole in that order, each touching the next.
A cycle is COMPLETE only if the next S1 follows its diastole directly. A
diastole cut short by a noise stretch or by the end of the recording makes the
cycle 'truncated'; truncated cycles are dropped unless drop_truncated=False.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

import config as cfg

CARDIAC_ORDER = ("S1", "systole", "S2", "diastole")
NOISE = "noise"


@dataclass(frozen=True)
class Segment:
    """One labelled stretch of the recording, in seconds."""
    state: str          # "S1", "systole", "S2", "diastole" or "noise"
    start: float
    end: float


@dataclass(frozen=True)
class Cycle:
    """One cardiac cycle, as sample indices into the signal. end is exclusive."""
    s1_start: int
    systole_start: int
    s2_start: int
    diastole_start: int
    end: int
    truncated: bool = False

    @property
    def length(self):
        """Cycle length in samples, from the S1 start to the end of the cycle."""
        return self.end - self.s1_start

    @property
    def state_bounds(self):
        """{state: (start, end)} in samples."""
        return {
            "S1": (self.s1_start, self.systole_start),
            "systole": (self.systole_start, self.s2_start),
            "S2": (self.s2_start, self.diastole_start),
            "diastole": (self.diastole_start, self.end),
        }


# ------------------------------------------------------------------ loaders
def _scalar(value):
    """Unwrap the nested arrays that scipy.io.loadmat produces."""
    while isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        if value.dtype.kind in "US" and value.size > 1:
            return "".join(map(str, value.flat))
        value = value.flat[0]
    return value


def _load_physionet2016_mat(path, annotation_sr=None, index_base=1,
                            duration_s=None, variable=None, **_):
    """PhysioNet/CinC 2016 .mat files: rows of (start sample, state name).

    Only start points are stored: a state ends where the next row starts, and
    the last state ends at duration_s (the recording length in seconds).
    '(N' marks the start of a noisy stretch and 'N)' its end.
    """
    from scipy.io import loadmat

    mat = loadmat(str(path))
    keys = [k for k in mat if not k.startswith("__")]
    if not keys:
        return []
    key = variable or ("state_ans" if "state_ans" in keys else keys[0])

    events = []
    for row in mat[key]:
        start, name = _scalar(row[0]), _scalar(row[1])
        if start is None or name is None:
            continue
        events.append(((float(start) - index_base) / annotation_sr, str(name).strip()))
    events.sort(key=lambda e: e[0])

    segments = []
    for i, (t, name) in enumerate(events):
        next_t = events[i + 1][0] if i + 1 < len(events) else duration_s
        if name in CARDIAC_ORDER:
            if next_t is not None and next_t > t:
                segments.append(Segment(name, t, next_t))
        elif name == "(N":
            end = next((tt for tt, nn in events[i + 1:] if nn == "N)"), duration_s)
            if end is not None and end > t:
                segments.append(Segment(NOISE, t, end))
        # 'N)' rows add nothing: the stretch after them stays unlabelled.
    return segments


_TSV_STATES = {1: "S1", 2: "systole", 3: "S2", 4: "diastole"}   # 0 = unannotated


def _load_tsv_seconds(path, state_map=None, **_):
    """Tab-separated files with columns: start (s), end (s), label (integer).

    Label 0 (or any label not in state_map) is left unlabelled.
    UNVERIFIED against real PhysioNet 2022 files: check with the overlay plot.
    """
    state_map = state_map or _TSV_STATES
    table = pd.read_csv(path, sep="\t", header=None, dtype=str)
    table = table.iloc[:, :3].apply(pd.to_numeric, errors="coerce").dropna()
    segments = []
    for start, end, label in table.itertuples(index=False):
        state = state_map.get(int(label))
        if state is not None and end > start:
            segments.append(Segment(state, float(start), float(end)))
    return segments


LOADERS = {
    "physionet2016_mat": _load_physionet2016_mat,
    "tsv_seconds": _load_tsv_seconds,
}


def register_loader(name, function):
    """Add a loader for a new annotation format.

    function(path, annotation_sr=None, index_base=0, duration_s=None) must
    return a list of Segment (times in seconds).
    """
    LOADERS[name] = function


def load_segments(path, annotation_format, annotation_sr=None, index_base=0,
                  duration_s=None):
    """Read one annotation file into a time-sorted list of Segments (seconds)."""
    if annotation_format not in LOADERS:
        raise ValueError(f"No loader for {annotation_format!r}. Known: {list(LOADERS)}")
    segments = LOADERS[annotation_format](
        path, annotation_sr=annotation_sr, index_base=index_base, duration_s=duration_s)
    return sorted(segments, key=lambda s: s.start)


# ------------------------------------------------------------------- cycles
def segments_to_cycles(segments, sr, n_samples=None, drop_truncated=True, tol_s=1e-3):
    """Build cardiac cycles from segments.

    sr           : sampling rate of the signal the cycles will index (Hz)
    n_samples    : length of that signal; boundaries are clipped to it
    drop_truncated : drop cycles whose diastole is cut by noise / recording end
    tol_s        : two segments 'touch' if the gap between them is below this

    Handles a recording that starts mid-cycle (leading states before the
    first S1 are skipped). No cycle can span a noise stretch or any other
    unlabelled gap, because its states would not touch.
    """
    cardiac = sorted((s for s in segments if s.state in CARDIAC_ORDER),
                     key=lambda s: s.start)

    def touches(a, b):
        """True if segment ``b`` starts where segment ``a`` ends, within the tolerance."""
        return abs(a.end - b.start) <= tol_s

    cycles, i = [], 0
    while i + 3 < len(cardiac):
        four = cardiac[i:i + 4]
        in_order = tuple(s.state for s in four) == CARDIAC_ORDER
        if not (in_order and all(touches(four[k], four[k + 1]) for k in range(3))):
            i += 1
            continue
        following = cardiac[i + 4] if i + 4 < len(cardiac) else None
        complete = (following is not None and following.state == "S1"
                    and touches(four[3], following))
        if complete or not drop_truncated:
            end_t = following.start if complete else four[3].end
            times = (four[0].start, four[1].start, four[2].start, four[3].start, end_t)
            bounds = [int(round(t * sr)) for t in times]
            if n_samples is not None:
                bounds = [min(b, n_samples) for b in bounds]
            if all(a < b for a, b in zip(bounds, bounds[1:])):
                cycles.append(Cycle(*bounds, truncated=not complete))
        i += 4      # the next cycle starts at the next S1
    return cycles


# ----------------------------------------------------- by recording ID
@lru_cache(maxsize=1)
def _master_table(path_text):
    """Reads the master table once (cached) and indexes it by ``recording_id``.

    Args:
        path_text: Path of ``master_table.csv`` as text (so it can be cached).

    Returns:
        The table.
    """
    return pd.read_csv(path_text).set_index("recording_id")


def _row(recording_id):
    """Master-table row of one recording.

    Args:
        recording_id: For example ``"a0001"``.

    Returns:
        The row (paths, sample rate, length ...).

    Raises:
        KeyError: If the recording is not in the master table.
    """
    table = _master_table(str(cfg.OUT_CSV_FILE))
    if recording_id not in table.index:
        raise KeyError(f"{recording_id!r} is not in {cfg.OUT_CSV_FILE}")
    return table.loc[recording_id]


def get_segments(recording_id):
    """Segments (seconds) of a recording listed in the master table."""
    row = _row(recording_id)
    if "annotation_path" not in row or pd.isna(row["annotation_path"]):
        raise FileNotFoundError(f"{recording_id!r} has no annotation file in the table")
    duration_s = None
    if {"n_samples", "sample_rate"} <= set(row.index):
        duration_s = float(row["n_samples"]) / float(row["sample_rate"])
    ds = cfg.DATASET_CONFIG
    return load_segments(
        cfg.resolve_path(row["annotation_path"]),
        annotation_format=ds["annotation_format"],
        annotation_sr=ds["annotation_sr"],
        index_base=ds["annotation_index_base"],
        duration_s=duration_s,
    )


def get_cycles(recording_id, sr=None, n_samples=None, drop_truncated=True):
    """The cardiac cycles of one recording, as sample indices at rate sr.

    sr        : rate of the signal you will cut (default: config.TARGET_SR)
    n_samples : length of that signal in samples (optional; clips boundaries)
    """
    sr = sr or cfg.TARGET_SR
    return segments_to_cycles(get_segments(recording_id), sr=sr,
                              n_samples=n_samples, drop_truncated=drop_truncated)
