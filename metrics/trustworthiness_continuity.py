"""Trustworthiness and continuity metrics."""

from __future__ import annotations

from typing import Optional

from anndata import AnnData
from sklearn.manifold import trustworthiness

from ._utils import get_embedding, get_metric_sample_mask, get_reference_matrix, metric_record


def compute_trustworthiness_continuity(
    adata: AnnData,
    obsm_key: str,
    reference_layer: str = "log1p",
    reference_obsm_key: Optional[str] = None,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    reference_standardize: Optional[bool] = None,
    reference_max_value: Optional[float] = 10.0,
    n_neighbors: int = 30,
    sample_obs_key: str = "metric_sample_1000",
    n_sample: int = 1000,
    seed: int = 2025,
) -> dict:
    """
    Compute trustworthiness and continuity.

    Continuity is approximated by reversing high/low inputs to sklearn's
    trustworthiness, matching your older script.
    """
    mask = get_metric_sample_mask(adata, obs_key=sample_obs_key, n_cells=n_sample, seed=seed)
    if reference_obsm_key is not None:
        X_ref = get_embedding(adata, reference_obsm_key)[mask]
        reference_name = reference_obsm_key
    else:
        X_ref = get_reference_matrix(
            adata,
            layer=reference_layer,
            hvg_only=hvg_only,
            hvg_key=hvg_key,
            obs_mask=mask,
            standardize=reference_standardize,
            max_value=reference_max_value,
            dense=True,
        )
        reference_name = reference_layer
    Z = get_embedding(adata, obsm_key)[mask]
    if not 0 < n_neighbors < X_ref.shape[0] / 2:
        raise ValueError(
            f"n_neighbors={n_neighbors} must be smaller than half the "
            f"evaluation sample size ({X_ref.shape[0]})."
        )
    tw = trustworthiness(X_ref, Z, n_neighbors=n_neighbors, metric="euclidean")
    ct = trustworthiness(Z, X_ref, n_neighbors=n_neighbors, metric="euclidean")
    return {
        "trustworthiness": float(tw),
        "continuity": float(ct),
        "reference": reference_name,
        "reference_standardize": bool(
            reference_layer != "scaled"
            if reference_standardize is None and reference_obsm_key is None
            else reference_standardize
        ) if reference_obsm_key is None else False,
        "reference_max_value": reference_max_value if reference_obsm_key is None else None,
        "n_neighbors": int(n_neighbors),
        "n_cells_eval": int(mask.sum()),
        "n_high_dims": int(X_ref.shape[1]),
        "n_low_dims": int(Z.shape[1]),
        "sample_obs_key": sample_obs_key if sample_obs_key in adata.obs else None,
        "n_sample": int(n_sample),
        "seed": int(seed),
    }


def evaluate_trustworthiness_continuity_for_obsm(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> list[dict]:
    result = compute_trustworthiness_continuity(adata, obsm_key, **kwargs)
    common = {k: v for k, v in result.items() if k not in {"trustworthiness", "continuity"}}
    return [
        metric_record(adata, obsm_key, "trustworthiness", result["trustworthiness"], common),
        metric_record(adata, obsm_key, "continuity", result["continuity"], common),
    ]
