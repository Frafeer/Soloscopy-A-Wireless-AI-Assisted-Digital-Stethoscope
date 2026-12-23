"""Check preprocessing and segmentation on real recordings.

Run from the repository root (after `pip install -e ml`):
    python ml/notebooks/preprocessing_check.py --n 6
    python ml/notebooks/preprocessing_check.py --ids a0001 e0010
    python ml/notebooks/preprocessing_check.py --groups b e --n 3 --play

It READS the dataset and WRITES only into the outputs folder (plots and
listening copies). It refuses to write anywhere inside the dataset folder.

For each recording it prints one line of numbers and saves a plot. Paste the
final table back into the chat.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch

import config as cfg
from data.preprocessing import bandpass, normalize_signal, remove_spikes, resample
from data.segmentation import NOISE, get_cycles, get_segments

SR = cfg.TARGET_SR
STATE_COLORS = {"S1": "tab:red", "systole": "tab:orange", "S2": "tab:blue",
                "diastole": "tab:green", NOISE: "gray"}


# ---------------------------------------------------------------- helpers
def safe_write(path, audio, sr):
    """Save a wav, refusing to write inside the dataset folder."""
    path = path.resolve()
    if cfg.DATA_DIR == path or cfg.DATA_DIR in path.parents:
        raise RuntimeError(f"Refusing to write inside the dataset: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sr)
    return path


def for_listening(signal, sr, seconds):
    """Cuts the first ``seconds`` of a signal and scales it to a comfortable listening level."""
    signal = signal[: int(seconds * sr)]
    return 0.9 * signal / (np.max(np.abs(signal)) + 1e-12)


def sound_contrast(signal, cycles, shift=0):
    """Average loudness inside S1+S2 divided by inside systole+diastole.

    Well-aligned labels give a value clearly above 1 (S1/S2 are the loud
    parts). A value near 1 means the labels do not sit on the sounds.
    `shift` moves every label by that many samples (used as a control).
    """
    env = np.abs(signal)
    loud, quiet = [], []
    for c in cycles:
        for name, (a, b) in c.state_bounds.items():
            a, b = max(a + shift, 0), min(b + shift, len(env))
            if b > a:
                (loud if name in ("S1", "S2") else quiet).append(env[a:b])
    if not loud or not quiet:
        return np.nan
    return np.concatenate(loud).mean() / (np.concatenate(quiet).mean() + 1e-12)


def pick_rows(table, args):
    """Chooses which master-table rows to check from the command-line options (ids, groups, count)."""
    if "has_annotation" in table:
        table = table[table["has_annotation"] == 1]
    if args.ids:
        return table[table["recording_id"].isin(args.ids)]
    if args.groups:
        parts = [g.sample(min(args.n, len(g)), random_state=0)
                 for _, g in table[table[args.group_col].isin(args.groups)]
                 .groupby(args.group_col)]
        return pd.concat(parts)
    return table.sample(min(args.n, len(table)), random_state=0)


# ------------------------------------------------------------ one recording
def check_one(row, args):
    """Preprocesses and segments one recording, saves its plot and listening copies, and returns one line of numbers."""
    rid = row["recording_id"]
    x, sr = sf.read(cfg.resolve_path(row["wav_path"]))     # read-only
    if x.ndim > 1:
        x = x[:, 0]
    if "sample_rate" in row and not pd.isna(row["sample_rate"]) and sr != row["sample_rate"]:
        return {"id": rid, "status": f"SKIP: file is {sr} Hz but table says "
                f"{int(row['sample_rate'])} Hz (file changed since the table was built)"}

    x_rs = resample(x, sr, SR)
    y_bp = bandpass(x_rs, SR, *cfg.BANDPASS_HZ)
    y_ds, n_spikes = remove_spikes(y_bp, SR, return_count=True)
    y = normalize_signal(y_ds, cfg.NORMALIZATION)

    out = {
        "id": rid,
        "dur_s": round(len(x) / sr, 1),
        "spikes": n_spikes,
        "changed_%": round(100 * np.mean(y_ds != y_bp), 2),
        "median": round(float(np.median(y)), 3),
        "iqr": round(float(np.subtract(*np.percentile(y, [75, 25]))), 3),
        "status": "ok",
    }

    # ---- segmentation
    try:
        segments = get_segments(rid)
        cycles = get_cycles(rid, sr=SR, n_samples=len(y))
    except Exception as exc:                      # no annotation, bad file ...
        segments, cycles = [], []
        out["status"] = f"no segmentation: {exc}"
    out["cycles"] = len(cycles)
    if not cycles and out["status"] == "ok":
        out["status"] = "no complete cycles (all noise, or too short)"
    if cycles:
        ms = lambda k: round(float(np.median([c.state_bounds[k][1] - c.state_bounds[k][0]
                                              for c in cycles])) * 1000 / SR)
        out.update({"S1_ms": ms("S1"), "sys_ms": ms("systole"),
                    "S2_ms": ms("S2"), "dia_ms": ms("diastole"),
                    "bpm": round(60 * SR / float(np.median([c.length for c in cycles]))),
                    "contrast": round(sound_contrast(y, cycles), 2),
                    "contrast_shifted": round(sound_contrast(y, cycles, shift=int(0.25 * SR)), 2)})

    # ---- listening copies (optional)
    if args.play:
        try:
            import winsound
        except ImportError:
            winsound = None
        for tag, sig, rate in (("1_original", x, sr), ("2_resampled", x_rs, SR),
                               ("3_preprocessed", y_ds, SR)):
            p = safe_write(cfg.output_path("audio_check", f"{rid}_{tag}.wav"),
                           for_listening(sig, rate, args.listen_seconds), rate)
            if winsound is not None:
                print(f"   {rid}: playing {tag}")
                winsound.PlaySound(str(p), winsound.SND_FILENAME)

    # ---- plot: labels over the signal + spectrum before/after band-pass
    n = int(args.seconds * SR)
    t = np.arange(len(y)) / SR
    fig, ax = plt.subplots(2, 1, figsize=(12, 7))
    ax[0].plot(t[:n], y[:n], color="black", lw=0.6)
    for seg in segments:
        if seg.start < args.seconds:
            ax[0].axvspan(seg.start, min(seg.end, args.seconds), alpha=0.25,
                          color=STATE_COLORS.get(seg.state, "gray"), lw=0)
    for c in cycles:
        if c.s1_start / SR < args.seconds:
            ax[0].axvline(c.s1_start / SR, color="red", lw=0.8, ls="--")
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, alpha=0.4) for col in STATE_COLORS.values()]
    ax[0].legend(handles, STATE_COLORS.keys(), loc="upper right", ncol=5, fontsize=8)
    ax[0].set_title(f"{rid}: preprocessed signal with labelled states "
                    f"(dashed line = start of each cycle)")
    ax[0].set_xlabel("time (s)")
    for sig, name in ((x_rs, "before band-pass"), (y_bp, "after band-pass")):
        f, p = welch(sig, fs=SR, nperseg=1024)
        ax[1].semilogy(f, p, label=name)
    ax[1].axvline(cfg.BANDPASS_HZ[0], color="gray", ls="--")
    ax[1].axvline(cfg.BANDPASS_HZ[1], color="gray", ls="--")
    ax[1].set_xlabel("frequency (Hz)")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(cfg.output_path("plots", f"{rid}_check.png"), dpi=120)
    if not args.show:
        plt.close(fig)
    return out


def main():
    """Parses the command line, checks the chosen recordings and prints the summary table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="recording ids to check")
    ap.add_argument("--groups", nargs="*", help="only these values of --group-col")
    ap.add_argument("--group-col", default="sub_db")
    ap.add_argument("--n", type=int, default=6, help="recordings (per group)")
    ap.add_argument("--seconds", type=float, default=6, help="seconds shown in the plot")
    ap.add_argument("--play", action="store_true", help="write and play listening copies")
    ap.add_argument("--listen-seconds", type=float, default=10)
    ap.add_argument("--show", action="store_true", help="open the plot windows")
    args = ap.parse_args()

    table = pd.read_csv(cfg.OUT_CSV_FILE)
    rows = [check_one(r, args) for _, r in pick_rows(table, args).iterrows()]
    report = pd.DataFrame(rows)
    print(f"\nDataset: {cfg.DATASET} | normalization: {cfg.NORMALIZATION} | plots in "
          f"{cfg.output_path('plots', 'x').parent}\n")
    print(report.to_string(index=False))
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
