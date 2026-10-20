"""Spearman correlation of matched high/low-dimensional pairwise distances."""

from __future__ import annotations

from typing import Optional

from anndata import AnnData
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from ._utils import get_embedding, get_metric_sample_mask, get_reference_matrix, metric_record


METRIC_NAME = "pairwise_distance_spearman"


def compute_pairwise_distance_spearman(
    adata: AnnData,
    obsm_key: str,
    reference_layer: str = "log1p",
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    reference_standardize: Optional[bool] = None,
    reference_max_value: Optional[float] = 10.0,
    sample_obs_key: str = "metric_sample_1000",
    n_sample: int = 1000,
    seed: int = 2025,
    require_sample_mask: bool = False,
    return_distances: bool = False,
) -> dict:
    """Compute Spearman rho between matched vectors of pairwise distances."""
    mask = get_metric_sample_mask(
        adata,
        obs_key=sample_obs_key,
        n_cells=n_sample,
        seed=seed,
        require_existing=require_sample_mask,
    )
    if int(mask.sum()) < 3:
        raise ValueError("Pairwise-distance Spearman requires at least three cells.")

    # The expensive high-dimensional matrix is subset while sparse and is only
    # then converted to a dense metric view.
    X = get_reference_matrix(
        adata,
        layer=reference_layer,
        hvg_only=hvg_only,
        hvg_key=hvg_key,
        obs_mask=mask,
        standardize=reference_standardize,
        max_value=reference_max_value,
        dense=True,
    )
    Z = get_embedding(adata, obsm_key)[mask]
    d_high = pdist(X, metric="euclidean")
    d_low = pdist(Z, metric="euclidean")
    corr, naive_p_value = spearmanr(d_low, d_high)

    standardize = reference_layer != "scaled" if reference_standardize is None else reference_standardize
    result = {
        METRIC_NAME: float(corr),
        # Pairwise distances share cells, so this ordinary Spearman p-value is
        # descriptive only and must not be treated as an inferential p-value.
        "naive_spearman_p_value": float(naive_p_value),
        "inferential_p_value_valid": False,
        "n_cells_eval": int(mask.sum()),
        "n_high_dims": int(X.shape[1]),
        "n_low_dims": int(Z.shape[1]),
        "reference_layer": reference_layer,
        "reference_standardize": bool(standardize),
        "reference_max_value": reference_max_value if standardize else None,
        "reference_scale_fit": "all_cells" if standardize else None,
        "hvg_only": bool(hvg_only),
        "hvg_key": hvg_key,
        "sample_obs_key": sample_obs_key if sample_obs_key in adata.obs else None,
        "n_sample": int(n_sample),
        "seed": int(seed),
        "correlation_method": "Spearman",
        "distance_metric": "euclidean",
    }
    if return_distances:
        result["d_high"] = d_high
        result["d_low"] = d_low
    return result


def evaluate_pairwise_distance_spearman_for_obsm(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> dict:
    result = compute_pairwise_distance_spearman(adata, obsm_key, **kwargs)
    return metric_record(
        adata,
        obsm_key,
        METRIC_NAME,
        result[METRIC_NAME],
        {
            key: value
            for key, value in result.items()
            if key not in {"d_high", "d_low", METRIC_NAME}
        },
    )
