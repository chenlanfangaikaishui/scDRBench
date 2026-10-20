"""Regression checks for sampled metric references and metric-name migration."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.evaluate import evaluate_adata
from metrics.pairwise_distance_spearman import compute_pairwise_distance_spearman
from metrics.silhouette import compute_silhouette
from preprocessing.reference import (
    build_sampled_scaled_hvg_reference,
    compute_reference_scale_stats,
)


def _make_adata() -> AnnData:
    counts = np.array(
        [
            [8, 1, 0, 0, 2, 0],
            [7, 2, 0, 0, 1, 0],
            [6, 1, 1, 0, 2, 0],
            [8, 2, 0, 1, 1, 0],
            [0, 1, 7, 2, 0, 1],
            [0, 2, 8, 1, 0, 1],
            [1, 1, 6, 2, 0, 2],
            [0, 2, 7, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    log1p = np.log1p(counts)
    adata = AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(
            {"label": ["A"] * 4 + ["B"] * 4},
            index=[f"cell_{index}" for index in range(counts.shape[0])],
        ),
        var=pd.DataFrame(index=[f"gene_{index}" for index in range(counts.shape[1])]),
    )
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.layers["log1p"] = sparse.csr_matrix(log1p)
    adata.var["highly_variable"] = [True, True, True, True, False, False]
    adata.obs["metric_sample_4"] = [True, True, False, False, True, True, False, False]
    adata.obsm["X_test_2D"] = np.array(
        [[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1], [5, 5], [5.1, 5], [5, 5.1], [5.1, 5.1]],
        dtype=np.float32,
    )
    return adata


def test_sampled_reference_matches_full_scale_then_subset() -> None:
    adata = _make_adata()
    compute_reference_scale_stats(adata)
    assert "scaled" not in adata.layers
    assert sparse.issparse(adata.layers["counts"])
    assert sparse.issparse(adata.layers["log1p"])

    sample_mask = np.asarray(adata.obs["metric_sample_4"], dtype=bool)
    actual = build_sampled_scaled_hvg_reference(adata, sample_mask)

    hvg_mask = np.asarray(adata.var["highly_variable"], dtype=bool)
    full = adata.layers["log1p"][:, hvg_mask].toarray()
    mean = full.mean(axis=0)
    std = full.std(axis=0, ddof=1)
    std[std == 0] = 1.0
    expected = (full[sample_mask] - mean) / std
    np.minimum(expected, 10.0, out=expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert actual.shape == (4, 4)


def test_metric_name_alias_and_silhouette_sampling() -> None:
    adata = _make_adata()
    compute_reference_scale_stats(adata)

    result = compute_pairwise_distance_spearman(
        adata,
        "X_test_2D",
        sample_obs_key="metric_sample_4",
        n_sample=4,
    )
    assert "pairwise_distance_spearman" in result
    assert result["n_cells_eval"] == 4

    silhouette = compute_silhouette(
        adata,
        "X_test_2D",
        label_key="label",
        sample_obs_key="metric_sample_4",
        n_sample=4,
    )
    assert silhouette["n_cells_used"] == 4

    evaluated = evaluate_adata(
        adata,
        obsm_keys=["X_test_2D"],
        metrics=["distance_correlation"],
        sample_obs_key="metric_sample_4",
        n_sample=4,
    )
    assert evaluated.loc[0, "metric"] == "pairwise_distance_spearman"
    assert np.isfinite(evaluated.loc[0, "value"])

    evaluated_silhouette = evaluate_adata(
        adata,
        obsm_keys=["X_test_2D"],
        metrics=["silhouette"],
        label_key="label",
        sample_obs_key="metric_sample_4",
        n_sample=4,
        silhouette_sample_strategy="shared",
    )
    assert evaluated_silhouette.loc[0, "metric"] == "silhouette"
    assert evaluated_silhouette.loc[0, "sample_strategy"] == "shared"
    assert evaluated_silhouette.loc[0, "sample_obs_key"] == "metric_sample_4"


if __name__ == "__main__":
    test_sampled_reference_matches_full_scale_then_subset()
    test_metric_name_alias_and_silhouette_sampling()
    print("PASS: memory-safe metric reference and metric-name migration.")
