"""Memory-safe construction of the high-dimensional metric reference."""

from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np
from anndata import AnnData
from scipy import sparse
from sklearn.utils.sparsefuncs import mean_variance_axis

from .hvg import get_hvg_mask


DEFAULT_REFERENCE_MEAN_KEY = "scdrbench_reference_mean"
DEFAULT_REFERENCE_STD_KEY = "scdrbench_reference_std"


def _mask_fingerprint(mask: np.ndarray) -> str:
    packed = np.packbits(np.asarray(mask, dtype=np.uint8))
    return hashlib.sha1(packed.tobytes()).hexdigest()


def _get_layer_or_x(adata: AnnData, layer: Optional[str]):
    if layer in (None, "X"):
        if adata.X is None:
            raise KeyError("adata.X is None.")
        return adata.X
    if layer not in adata.layers:
        raise KeyError(f"adata.layers['{layer}'] is missing.")
    return adata.layers[layer]


def column_mean_std(X, ddof: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return per-column mean/std without zero-centering a sparse matrix."""
    if X.shape[0] == 0:
        raise ValueError("Cannot compute scaling statistics from zero cells.")
    if ddof < 0 or ddof >= X.shape[0]:
        raise ValueError(f"ddof={ddof} must be smaller than n_obs={X.shape[0]}.")

    if sparse.issparse(X):
        mean, variance = mean_variance_axis(X, axis=0)
        mean = np.asarray(mean, dtype=np.float64)
        variance = np.asarray(variance, dtype=np.float64)
    else:
        array = np.asarray(X)
        mean = np.asarray(array.mean(axis=0), dtype=np.float64)
        variance = np.asarray(array.var(axis=0, ddof=0), dtype=np.float64)

    if ddof:
        variance *= X.shape[0] / (X.shape[0] - ddof)
    np.maximum(variance, 0.0, out=variance)
    std = np.sqrt(variance)
    # Match scanpy.pp.scale: constant variables are retained and become zero
    # after centering, so a divisor of one is used for them.
    std[~np.isfinite(std) | (std == 0)] = 1.0
    return mean, std


def compute_reference_scale_stats(
    adata: AnnData,
    input_layer: str = "log1p",
    hvg_key: str = "highly_variable",
    mean_key: str = DEFAULT_REFERENCE_MEAN_KEY,
    std_key: str = DEFAULT_REFERENCE_STD_KEY,
    ddof: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute scaling statistics from all cells and sparse HVG expression.

    The statistics are stored in ``adata.var``. Non-HVG rows receive NaN so
    the main AnnData keeps every gene without creating a dense scaled layer.
    """
    hvg_mask = get_hvg_mask(adata, hvg_key=hvg_key, require=True)
    X_hvg = _get_layer_or_x(adata, input_layer)[:, hvg_mask]
    mean, std = column_mean_std(X_hvg, ddof=ddof)

    mean_full = np.full(adata.n_vars, np.nan, dtype=np.float64)
    std_full = np.full(adata.n_vars, np.nan, dtype=np.float64)
    mean_full[hvg_mask] = mean
    std_full[hvg_mask] = std
    adata.var[mean_key] = mean_full
    adata.var[std_key] = std_full

    adata.uns.setdefault("preprocessing", {})
    adata.uns["preprocessing"]["metric_reference"] = {
        "input_layer": input_layer,
        "hvg_key": hvg_key,
        "mean_key": mean_key,
        "std_key": std_key,
        "n_obs_fit": int(adata.n_obs),
        "n_hvg": int(hvg_mask.sum()),
        "hvg_fingerprint": _mask_fingerprint(hvg_mask),
        "ddof": int(ddof),
        "zero_center_materialized": False,
    }
    return mean, std


def get_reference_scale_stats(
    adata: AnnData,
    input_layer: str = "log1p",
    hvg_key: str = "highly_variable",
    mean_key: str = DEFAULT_REFERENCE_MEAN_KEY,
    std_key: str = DEFAULT_REFERENCE_STD_KEY,
    ddof: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return valid stored statistics, recomputing them when necessary."""
    hvg_mask = get_hvg_mask(adata, hvg_key=hvg_key, require=True)
    metadata = adata.uns.get("preprocessing", {}).get("metric_reference", {})
    valid = (
        mean_key in adata.var
        and std_key in adata.var
        and metadata.get("input_layer") == input_layer
        and metadata.get("hvg_key") == hvg_key
        and int(metadata.get("n_obs_fit", -1)) == adata.n_obs
        and int(metadata.get("n_hvg", -1)) == int(hvg_mask.sum())
        and metadata.get("hvg_fingerprint") == _mask_fingerprint(hvg_mask)
        and int(metadata.get("ddof", -1)) == ddof
    )
    if not valid:
        return compute_reference_scale_stats(
            adata,
            input_layer=input_layer,
            hvg_key=hvg_key,
            mean_key=mean_key,
            std_key=std_key,
            ddof=ddof,
        )

    mean = np.asarray(adata.var.loc[hvg_mask, mean_key], dtype=np.float64)
    std = np.asarray(adata.var.loc[hvg_mask, std_key], dtype=np.float64)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        return compute_reference_scale_stats(
            adata,
            input_layer=input_layer,
            hvg_key=hvg_key,
            mean_key=mean_key,
            std_key=std_key,
            ddof=ddof,
        )
    return mean, std


def build_sampled_scaled_hvg_reference(
    adata: AnnData,
    obs_mask: np.ndarray,
    input_layer: str = "log1p",
    hvg_key: str = "highly_variable",
    max_value: Optional[float] = 10.0,
    dtype=np.float32,
    ddof: int = 1,
) -> np.ndarray:
    """Subset cells/HVGs first, then densify and apply all-cell statistics."""
    obs_mask = np.asarray(obs_mask, dtype=bool)
    if obs_mask.shape != (adata.n_obs,):
        raise ValueError(f"obs_mask shape {obs_mask.shape} != ({adata.n_obs},).")
    if not obs_mask.any():
        raise ValueError("obs_mask selects zero cells.")

    hvg_mask = get_hvg_mask(adata, hvg_key=hvg_key, require=True)
    mean, std = get_reference_scale_stats(
        adata,
        input_layer=input_layer,
        hvg_key=hvg_key,
        ddof=ddof,
    )

    # Row/column selection happens while the matrix is sparse. Only the small
    # metric view (normally 1000 cells x 2000 HVGs) is materialized as dense.
    X_sample = _get_layer_or_x(adata, input_layer)[obs_mask][:, hvg_mask]
    if sparse.issparse(X_sample):
        X_sample = X_sample.toarray()
    target_dtype = np.dtype(np.float64 if dtype is None else dtype)
    X_sample = np.asarray(X_sample, dtype=target_dtype)
    mean = mean.astype(target_dtype, copy=False)
    std = std.astype(target_dtype, copy=False)
    X_sample -= mean
    X_sample /= std
    if max_value is not None:
        # scanpy.pp.scale(max_value=...) truncates values above max_value.
        np.minimum(X_sample, float(max_value), out=X_sample)
    if not np.isfinite(X_sample).all():
        raise ValueError("Standardized metric reference contains NaN or Inf values.")
    return X_sample
