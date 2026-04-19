"""
Stage 2: temporal tokenisation (per plan.prd).

Input:  X in R^(N, 62, 100)  (Stage 1 windows)
Steps:
  1) Patch split: 100 -> 10 x 10 samples -> (N, 62, 10, 10)
  2) Linear projection: 10 -> 512 per patch (learned W, b; random init until training)
  3) Sinusoidal positional encoding on the 10 temporal tokens -> add to embeddings

Output: H0 in R^(N, 62, 10, 512)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_CHANNELS = 62
WINDOW_SAMPLES = 100
N_TEMPORAL_TOKENS = 10
PATCH_SAMPLES = 10
D_MODEL = 512


@dataclass(frozen=True)
class Stage2Projection:
    """Linear map patch_dim -> d_model (shared across channels and windows)."""

    weight: np.ndarray  # (PATCH_SAMPLES, D_MODEL)
    bias: np.ndarray  # (D_MODEL,)

    def __post_init__(self):
        w, b = self.weight, self.bias
        if w.shape != (PATCH_SAMPLES, D_MODEL):
            raise ValueError(f"weight must be {(PATCH_SAMPLES, D_MODEL)}, got {w.shape}")
        if b.shape != (D_MODEL,):
            raise ValueError(f"bias must be ({D_MODEL},), got {b.shape}")


def patch_split(x: np.ndarray) -> np.ndarray:
    """
    (N, 62, 100) -> (N, 62, 10, 10).

    Contiguous samples: patch i uses x[..., i*10:(i+1)*10].
    """
    x = np.asarray(x)
    if x.ndim != 3:
        raise ValueError(f"expected (N, 62, 100), got {x.shape}")
    if x.shape[1:] != (N_CHANNELS, WINDOW_SAMPLES):
        raise ValueError(f"expected (N, {N_CHANNELS}, {WINDOW_SAMPLES}), got {x.shape}")
    return x.reshape(x.shape[0], N_CHANNELS, N_TEMPORAL_TOKENS, PATCH_SAMPLES)


def sinusoidal_position_encoding(
    length: int = N_TEMPORAL_TOKENS,
    d_model: int = D_MODEL,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """
    Transformer-style fixed PE, shape (length, d_model).

    Vaswani et al.: PE(pos, 2i) = sin(pos/10000^(2i/d)), PE(pos, 2i+1) = cos(...).
    """
    if d_model % 2 != 0:
        raise ValueError("d_model must be even for sin/cos pairing")
    pe = np.zeros((length, d_model), dtype=dtype)
    position = np.arange(length, dtype=dtype)[:, None]
    div_term = np.exp(np.arange(0, d_model, 2, dtype=dtype) * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe


def linear_project_patches(patches: np.ndarray, proj: Stage2Projection) -> np.ndarray:
    """
    (N, 62, 10, 10) -> (N, 62, 10, 512).

    Same W,b applied to every patch (ViT-style patch embedding).
    """
    p = np.asarray(patches, dtype=np.float64)
    if p.shape[-2:] != (N_TEMPORAL_TOKENS, PATCH_SAMPLES):
        raise ValueError(f"expected ... x ({N_TEMPORAL_TOKENS}, {PATCH_SAMPLES}), got {p.shape}")
    # (..., 10) @ (10, 512) -> (..., 512)
    w, b = proj.weight.astype(np.float64), proj.bias.astype(np.float64)
    emb = p @ w + b
    return emb


def add_temporal_pe(emb: np.ndarray, pe: np.ndarray | None = None) -> np.ndarray:
    """emb (N, 62, 10, 512); pe (10, 512) broadcast on N and channels."""
    e = np.asarray(emb, dtype=np.float64)
    if pe is None:
        pe = sinusoidal_position_encoding()
    pe = np.asarray(pe, dtype=np.float64)
    if pe.shape != (N_TEMPORAL_TOKENS, D_MODEL):
        raise ValueError(f"pe must be ({N_TEMPORAL_TOKENS}, {D_MODEL}), got {pe.shape}")
    return e + pe[None, None, :, :]


def init_projection_glorot(
    seed: int = 42,
    dtype: np.dtype = np.float64,
) -> Stage2Projection:
    """Random W,b for forward pass until a trained checkpoint is wired in."""
    rng = np.random.default_rng(seed)
    fan_in, fan_out = PATCH_SAMPLES, D_MODEL
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    w = rng.uniform(-limit, limit, size=(PATCH_SAMPLES, D_MODEL)).astype(dtype)
    b = np.zeros(D_MODEL, dtype=dtype)
    return Stage2Projection(weight=w, bias=b)


def tokenize(
    x: np.ndarray,
    proj: Stage2Projection | None = None,
    pe: np.ndarray | None = None,
    *,
    apply_pe: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Full Stage 2: (N, 62, 100) -> (N, 62, 10, 512).

    If proj is None, uses init_projection_glorot(42).
    """
    if proj is None:
        proj = init_projection_glorot()
    patches = patch_split(x)
    emb = linear_project_patches(patches, proj)
    if apply_pe:
        h0 = add_temporal_pe(emb, pe)
    else:
        h0 = emb
    meta = {
        "patches_shape": tuple(patches.shape),
        "emb_shape": tuple(emb.shape),
        "out_shape": tuple(h0.shape),
    }
    return h0, meta


def save_projection(path: str | Path, proj: Stage2Projection) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, weight=proj.weight, bias=proj.bias)


def load_projection(path: str | Path) -> Stage2Projection:
    path = Path(path)
    z = np.load(path)
    return Stage2Projection(weight=z["weight"], bias=z["bias"])
