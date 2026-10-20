"""PCA adapter."""

from __future__ import annotations

import time
import numpy as np
from anndata import AnnData
from sklearn.decomposition import PCA

from ._utils import (
    as_float_array,
    ensure_finite_matrix,
    get_input_matrix,
    selected_gene_count,
    package_version,
    store_embedding,
)


def run_pca(
    adata: AnnData,
    input_layer: str = "log1p",
    n_components: int = 2,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_pca",
    seed: int = 2025,
    svd_solver: str = "auto",
    copy: bool = False,
) -> AnnData:
    """Run PCA and write the embedding to adata.obsm[obsm_key]."""
    out = adata.copy() if copy else adata
    X = get_input_matrix(out, layer=input_layer, hvg_only=hvg_only, hvg_key=hvg_key, dense=False)
    ensure_finite_matrix(X, name=input_layer)
    X = as_float_array(X, dtype=np.float32)

    start = time.time()
    model = PCA(n_components=n_components, random_state=seed, svd_solver=svd_solver)
    embedding = model.fit_transform(X)
    runtime = time.time() - start

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="PCA",
        runtime=runtime,
        expected_dims=n_components,
        params={
            "input_layer": input_layer,
            "n_components": n_components,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "seed": seed,
            "version": package_version("scikit-learn"),
            "compute_device": "CPU",
            "svd_solver": svd_solver,
            "explained_variance_ratio": np.asarray(model.explained_variance_ratio_).tolist(),
        },
    )
    return out
