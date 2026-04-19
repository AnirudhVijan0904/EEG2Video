"""
For every raw subject .npy under EEG/EEG, save verification figures:
  - <stem>_time.png  — raw vs bandpass vs z-score (block 0, ch 0, first 10 s)
  - <stem>_psd.png   — Welch PSD raw vs bandpassed
  - If processed/stage1/stage1_<stem>.npy exists, print max |saved - recomputed|

Run from eeg-data root:
  python scripts/plot_stage1_verify_all_subjects.py
  python scripts/plot_stage1_verify_all_subjects.py --only sub2.npy
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess.stage1 import (  # noqa: E402
    bandpass_filter,
    design_bandpass_sos,
    high_frequency_power_ratio,
    preprocess_session,
    zscore_per_channel,
)


def plot_subject(
    raw_path: Path,
    out_dir: Path,
    processed_dir: Path | None,
    *,
    block_idx: int,
    ch_plot: int,
    sfreq: float,
    n_show: int,
) -> dict:
    eeg = np.load(raw_path)
    stem = raw_path.stem
    if eeg.ndim != 3:
        raise ValueError(f"{raw_path.name}: expected 3D (blocks, ch, time), got {eeg.shape}")

    raw = np.asarray(eeg[block_idx], dtype=np.float64)
    sos = design_bandpass_sos(0.5, 45.0, sfreq)
    filtered = bandpass_filter(raw, sfreq, 0.5, 45.0, sos=sos)
    z = zscore_per_channel(filtered, axis=-1)

    r = raw[ch_plot]
    f = filtered[ch_plot]
    zc = z[ch_plot]

    t0 = time.perf_counter()
    windows, meta = preprocess_session(eeg, sfreq=sfreq)
    t_proc = time.perf_counter() - t0

    rms_raw = float(np.sqrt(np.mean(r**2)))
    rms_filt = float(np.sqrt(np.mean(f**2)))
    hf_raw = high_frequency_power_ratio(r, sfreq)
    hf_filt = high_frequency_power_ratio(f, sfreq)

    max_err = None
    if processed_dir is not None:
        cand = processed_dir / f"stage1_{stem}.npy"
        if cand.is_file():
            saved = np.load(cand)
            if saved.shape != windows.shape:
                max_err = float("nan")
            else:
                max_err = float(np.max(np.abs(saved.astype(np.float64) - windows)))

    n_show = min(n_show, r.size)
    t = np.arange(n_show) / sfreq

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(t, r[:n_show], lw=0.6, color="0.35")
    axes[0].set_ylabel("raw (file units)")
    title = f"{raw_path.name}  block {block_idx}  ch {ch_plot}"
    if max_err is not None and not np.isnan(max_err):
        title += f"  |saved−recomputed|_max={max_err:.3e}"
    axes[0].set_title(title)

    axes[1].plot(t, f[:n_show], lw=0.6, color="C0")
    axes[1].set_ylabel("after bandpass")

    axes[2].plot(t, zc[:n_show], lw=0.6, color="C1")
    axes[2].set_ylabel("after bandpass\n+ z-score")
    axes[2].set_xlabel("time (s)")
    fig.tight_layout()
    out_ts = out_dir / f"{stem}_time.png"
    fig.savefig(out_ts, dpi=150)
    plt.close(fig)

    nperseg = min(1024, r.size)
    fr, Pr = signal.welch(r, fs=sfreq, nperseg=nperseg)
    ff, Pf = signal.welch(f, fs=sfreq, nperseg=nperseg)

    fig2, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(fr, Pr + 1e-20, label="raw", alpha=0.85)
    ax.semilogy(ff, Pf + 1e-20, label="0.5–45 Hz bandpass", alpha=0.85)
    ax.axvspan(45, 100, color="0.85", label=">45 Hz (attenuated)")
    ax.set_xlim(0, min(100, 0.49 * sfreq))
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD (Welch)")
    ax.set_title(f"{raw_path.name} — spectral: raw vs bandpassed")
    ax.legend(loc="upper right")
    fig2.tight_layout()
    out_psd = out_dir / f"{stem}_psd.png"
    fig2.savefig(out_psd, dpi=150)
    plt.close(fig2)

    return {
        "stem": stem,
        "shape": eeg.shape,
        "windows_shape": windows.shape,
        "total_windows": meta["total_windows"],
        "rms_raw": rms_raw,
        "rms_filt": rms_filt,
        "hf_raw": hf_raw,
        "hf_filt": hf_filt,
        "z_mean": float(np.mean(zc)),
        "z_std": float(np.std(zc)),
        "max_saved_err": max_err,
        "preprocess_s": t_proc,
        "out_time": str(out_ts),
        "out_psd": str(out_psd),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Per-subject Stage 1 verification plots")
    p.add_argument("--input-dir", type=Path, default=ROOT / "EEG" / "EEG")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "plots" / "stage1_verify",
        help="Directory for *_time.png and *_psd.png",
    )
    p.add_argument(
        "--processed-dir",
        type=Path,
        default=ROOT / "processed" / "stage1",
        help="If stage1_<stem>.npy exists here, compare to fresh preprocess_session",
    )
    p.add_argument("--no-processed-check", action="store_true", help="Skip saved .npy check")
    p.add_argument("--only", type=str, default=None, help="Single filename, e.g. sub2.npy")
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--n-show", type=int, default=2000, help="Time samples to plot (default 2000 = 10 s)")
    args = p.parse_args()

    input_dir = args.input_dir.resolve()
    out_dir = args.output_dir.resolve()
    processed_dir = None if args.no_processed_check else args.processed_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.npy"))
    if args.only:
        files = [input_dir / args.only]
        if not files[0].is_file():
            raise FileNotFoundError(files[0])
    if not files:
        raise FileNotFoundError(f"No .npy in {input_dir}")

    print("Input:", input_dir)
    print("Plots:", out_dir)
    if processed_dir:
        print("Processed check:", processed_dir)
    print("Files:", len(files))

    rows = []
    for i, path in enumerate(files):
        try:
            row = plot_subject(
                path,
                out_dir,
                processed_dir,
                block_idx=args.block,
                ch_plot=args.channel,
                sfreq=200.0,
                n_show=args.n_show,
            )
            rows.append(row)
            err_s = (
                "n/a"
                if row["max_saved_err"] is None
                else (f"{row['max_saved_err']:.3e}" if not np.isnan(row["max_saved_err"]) else "shape_mismatch")
            )
            print(
                f"[{i + 1}/{len(files)}] {path.name}  windows={row['windows_shape']}  "
                f"HF_raw={row['hf_raw']:.4f} HF_filt={row['hf_filt']:.4f}  "
                f"|saved-ok|_max={err_s}  ({row['preprocess_s']:.1f}s)"
            )
        except Exception as e:
            print(f"[{i + 1}/{len(files)}] FAIL {path.name}: {e}")

    print("Done. Figures in:", out_dir)


if __name__ == "__main__":
    main()
