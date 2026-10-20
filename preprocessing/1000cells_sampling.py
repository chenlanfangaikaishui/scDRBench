"""
Cell sampling utilities for scDRBench.

This module marks a fixed subset of cells for computationally expensive
metrics such as pairwise-distance Spearman, EMD, trustworthiness/continuity,
and silhouette.

The sampling result is stored in:
    adata.obs[obs_key]

For example:
    adata.obs["metric_sample_1000"]
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from anndata import AnnData


def mark_metric_sample(
    adata: AnnData,
    n_cells: int = 1000,
    seed: int = 2025,
    obs_key: str = "metric_sample_1000",
    replace: bool = False,    # False selects sampling without replacement.
) -> AnnData:
    """
    Randomly mark cells for expensive metric calculation.

    Parameters
    ----------
    adata
        AnnData object.
    n_cells
        Number of cells to sample.
    seed
        Random seed for reproducibility.
    obs_key
        Column name in adata.obs to store the sampling mask.
    replace
        Whether to sample with replacement. Usually should be False.

    Returns
    -------
    AnnData
        The same AnnData object with adata.obs[obs_key] added.
    """
    if n_cells <= 0:
        raise ValueError("n_cells must be positive.")

    n_obs = adata.n_obs

    if n_obs <= n_cells:
        mask = np.ones(n_obs, dtype=bool)
        selected_indices = np.arange(n_obs)
    else:
        rng = np.random.default_rng(seed)
        selected_indices = rng.choice(
            n_obs,
            size=n_cells,
            replace=replace,
        )

        # Preserve the original cell order to keep subsequent embeddings aligned.
        selected_indices = np.sort(selected_indices)

        mask = np.zeros(n_obs, dtype=bool)
        mask[selected_indices] = True

    adata.obs[obs_key] = mask

    adata.uns.setdefault("preprocessing", {})
    adata.uns["preprocessing"]["metric_sampling"] = {
        "obs_key": obs_key,
        "n_cells_requested": int(n_cells),
        "n_cells_selected": int(mask.sum()),
        "seed": int(seed),
        "replace": bool(replace),
    }

    return adata


def get_metric_sample_mask(
    adata: AnnData,
    obs_key: str = "metric_sample_1000",
    require: bool = True,
) -> np.ndarray:
    """
    Return the cell-sampling mask for expensive metrics.
    """
    if obs_key not in adata.obs:
        if require:
            raise KeyError(
                f"adata.obs['{obs_key}'] is missing. "
                "Run mark_metric_sample() first."
            )
        return np.ones(adata.n_obs, dtype=bool)

    mask = np.asarray(adata.obs[obs_key]).astype(bool)

    if mask.shape[0] != adata.n_obs:
        raise ValueError(
            f"Sampling mask length {mask.shape[0]} != adata.n_obs {adata.n_obs}."
        )

    if mask.sum() == 0:
        raise ValueError(f"adata.obs['{obs_key}'] contains zero selected cells.")

    return mask
