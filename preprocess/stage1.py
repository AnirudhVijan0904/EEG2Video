"""
Stage 1: EEG input and segmentation (per plan.prd).

Raw array shape from SEED-DV-style files: (n_blocks, n_channels, n_samples).
Processing:
  - Bandpass 0.5–45 Hz (zero-phase SOS Butterworth)
  - Z-score per channel along time (within each block, after filtering)
  - Non-overlapping windows of 100 samples (0.5 s at 200 Hz)

Output: (N, 62, 100) windows stacked over all blocks (and optionally subjects).
"""

from __future__ import annotations

import numpy as np
from scipy import signal


MAX_BANDPASS_ORDER = 5  # verify.prd: order must not exceed 5


def design_bandpass_sos(
    low_hz: float,
    high_hz: float,
    sfreq: float,
    order: int = 4,
) -> np.ndarray:
    if order > MAX_BANDPASS_ORDER:
        raise ValueError(f"bandpass order={order} exceeds verify.prd limit {MAX_BANDPASS_ORDER}")
    nyq = 0.5 * sfreq
    low = max(low_hz / nyq, 1e-6)
    high = min(high_hz / nyq, 1.0 - 1e-6)
    if low >= high:
        raise ValueError(f"Invalid band [{low_hz}, {high_hz}] Hz at sfreq={sfreq}")
    return signal.butter(order, [low, high], btype="band", output="sos")


def bandpass_filter(
    x: np.ndarray,
    sfreq: float,
    low_hz: float = 0.5,
    high_hz: float = 45.0,
    sos: np.ndarray | None = None,
) -> np.ndarray:
    """
    x: (n_channels, n_samples) or (n_samples,) float array.
    """
    x = np.asarray(x, dtype=np.float64)
    if sos is None:
        sos = design_bandpass_sos(low_hz, high_hz, sfreq)
    if x.ndim == 1:
        return signal.sosfiltfilt(sos, x)
    out = np.empty_like(x)
    for c in range(x.shape[0]):
        out[c] = signal.sosfiltfilt(sos, x[c])
    return out


def zscore_per_channel(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Per-channel z-score along `axis` (default: time)."""
    m = np.mean(x, axis=axis, keepdims=True)
    s = np.std(x, axis=axis, keepdims=True)
    return (x - m) / (s + eps)


def segment_nonoverlapping(
    x: np.ndarray,
    window_size: int,
    axis: int = -1,
) -> np.ndarray:
    """
    x: (n_channels, n_samples); returns (n_windows, n_channels, window_size).

    Truncates trailing samples if length is not divisible by window_size.
    """
    if axis != -1:
        raise NotImplementedError("only time-last layout supported")
    n_ch, n_t = x.shape
    n_win = n_t // window_size
    if n_win == 0:
        raise ValueError("signal shorter than one window")
    trimmed = x[:, : n_win * window_size]
    return trimmed.reshape(n_ch, n_win, window_size).swapaxes(0, 1)


def preprocess_block(
    eeg_block: np.ndarray,
    sfreq: float = 200.0,
    low_hz: float = 0.5,
    high_hz: float = 45.0,
    window_size: int = 100,
    sos: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """
    One block: (62, T) -> windows (n_win, 62, 100).

    Returns (windows, meta) where meta holds shapes for debugging.
    """
    eeg_block = np.asarray(eeg_block, dtype=np.float64)
    if eeg_block.ndim != 2:
        raise ValueError(f"expected (n_ch, n_t), got {eeg_block.shape}")

    filtered = bandpass_filter(eeg_block, sfreq, low_hz, high_hz, sos=sos)
    z = zscore_per_channel(filtered, axis=-1)
    windows = segment_nonoverlapping(z, window_size)

    meta = {
        "n_channels": eeg_block.shape[0],
        "n_samples_raw": eeg_block.shape[1],
        "n_windows": int(windows.shape[0]),
        "window_size": window_size,
    }
    return windows, meta


def preprocess_session(
    eeg: np.ndarray,
    sfreq: float = 200.0,
    low_hz: float = 0.5,
    high_hz: float = 45.0,
    window_size: int = 100,
) -> tuple[np.ndarray, dict]:
    """
    Full session array (n_blocks, 62, T) -> (N, 62, 100).

    Reuses one SOS design for all blocks for speed.
    """
    eeg = np.asarray(eeg, dtype=np.float64)
    if eeg.ndim != 3:
        raise ValueError(f"expected (blocks, ch, time), got {eeg.shape}")
    sos = design_bandpass_sos(low_hz, high_hz, sfreq)
    parts = []
    metas = []
    for b in range(eeg.shape[0]):
        w, m = preprocess_block(eeg[b], sfreq, low_hz, high_hz, window_size, sos=sos)
        parts.append(w)
        metas.append(m)
    stacked = np.concatenate(parts, axis=0)
    meta = {"per_block": metas, "total_windows": int(stacked.shape[0])}
    return stacked, meta


def high_frequency_power_ratio(
    x: np.ndarray,
    sfreq: float,
    band_keep: tuple[float, float] = (0.5, 45.0),
    band_high: tuple[float, float] = (45.0, 95.0),
    nperseg: int = 512,
) -> float:
    """
    Single-channel 1D signal: ratio of power in (45, min(95, Nyquist)] vs total.
    Useful to see how much >45 Hz energy exists before vs after filtering.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    f, pxx = signal.welch(x, fs=sfreq, nperseg=min(nperseg, x.size))
    df = float(f[1] - f[0]) if f.size > 1 else 1.0

    def band_power(lo, hi):
        mask = (f >= lo) & (f < hi)
        return float(np.sum(pxx[mask]) * df)
    nyq = 0.5 * sfreq
    hi_lo, hi_hi = band_high[0], min(band_high[1], nyq - 1e-3)
    p_high = band_power(hi_lo, hi_hi) if hi_hi > hi_lo else 0.0
    p_total = band_power(f[0], nyq)
    return p_high / (p_total + 1e-20)
