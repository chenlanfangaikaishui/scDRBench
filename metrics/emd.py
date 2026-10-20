"""Earth Mover's Distance / Wasserstein metric for distance distributions."""

from __future__ import annotations

import numpy as np
from anndata import AnnData

try:
    from ot import wasserstein_1d
    USE_POT = True
except ImportError:  # pragma: no cover
    from scipy.stats import wasserstein_distance
    USE_POT = False

from .pairwise_distance_spearman import compute_pairwise_distance_spearman
from ._utils import metric_record


def emd_from_distance_vectors(d_high, d_low) -> float:
    """Compute EMD after min-max normalization of both distance vectors."""
    d_high = np.asarray(d_high, dtype=float)
    d_low = np.asarray(d_low, dtype=float)
    high_range = np.ptp(d_high)
    low_range = np.ptp(d_low)
    if high_range == 0 or low_range == 0:
        return float("nan")
    d_high_norm = (d_high - d_high.min()) / high_range
    d_low_norm = (d_low - d_low.min()) / low_range
    if USE_POT:
        return float(wasserstein_1d(d_high_norm, d_low_norm))
    return float(wasserstein_distance(d_high_norm, d_low_norm))


def compute_emd(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> dict:
    """Compute EMD between high-dimensional and low-dimensional distance distributions."""
    result = compute_pairwise_distance_spearman(
        adata,
        obsm_key,
        return_distances=True,
        **kwargs,
    )
    emd = emd_from_distance_vectors(result["d_high"], result["d_low"])
    result = {k: v for k, v in result.items() if k not in {"d_high", "d_low"}}
    result["EMD"] = emd
    result["distance_normalization"] = "min-max"
    result["emd_backend"] = "POT.wasserstein_1d" if USE_POT else "scipy.stats.wasserstein_distance"
    return result


def evaluate_emd_for_obsm(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> dict:
    result = compute_emd(adata, obsm_key, **kwargs)
    return metric_record(
        adata,
        obsm_key,
        "EMD",
        result["EMD"],
        {k: v for k, v in result.items() if k != "EMD"},
    )
