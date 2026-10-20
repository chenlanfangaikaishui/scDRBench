"""Backward-compatible aliases for the renamed pairwise-distance metric."""

from __future__ import annotations

import warnings

from anndata import AnnData

from ._utils import metric_record
from .pairwise_distance_spearman import (
    METRIC_NAME,
    compute_pairwise_distance_spearman,
)


def compute_distance_correlation(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> dict:
    """Deprecated compatibility wrapper; this is not Székely distance correlation."""
    warnings.warn(
        "compute_distance_correlation() computes pairwise-distance Spearman rho; "
        "use compute_pairwise_distance_spearman() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    result = compute_pairwise_distance_spearman(adata, obsm_key, **kwargs)
    result["distance_correlation"] = result[METRIC_NAME]
    result["p_value"] = result["naive_spearman_p_value"]
    return result


def evaluate_distance_correlation_for_obsm(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> dict:
    """Preserve the historical metric label for direct legacy callers."""
    result = compute_distance_correlation(adata, obsm_key, **kwargs)
    return metric_record(
        adata,
        obsm_key,
        "distance_correlation",
        result["distance_correlation"],
        {
            key: value
            for key, value in result.items()
            if key not in {"d_high", "d_low", METRIC_NAME, "distance_correlation"}
        },
    )


__all__ = ["compute_distance_correlation", "evaluate_distance_correlation_for_obsm"]
