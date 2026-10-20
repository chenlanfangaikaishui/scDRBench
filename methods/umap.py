"""UMAP adapter."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from anndata import AnnData

from ._utils import (
    ensure_finite_matrix,
    get_input_matrix,
    package_version,
    require_package,
    selected_gene_count,
    store_embedding,
)


def run_umap(
    adata: AnnData,
    input_layer: str = "log1p",
    n_components: int = 2,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_umap",
    seed: int = 2025,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    init: str = "spectral",
    spread: float = 1.0,
    n_epochs: Optional[int] = None,
    learning_rate: float = 1.0,
    low_memory: bool = True,
    verbose: bool = False,
    copy: bool = False,
    **kwargs,
) -> AnnData:
    """Run UMAP and write the embedding to adata.obsm[obsm_key]."""
    umap = require_package("umap", "umap-learn")
    out = adata.copy() if copy else adata
    X = get_input_matrix(out, layer=input_layer, hvg_only=hvg_only, hvg_key=hvg_key, dense=False)
    ensure_finite_matrix(X, name=input_layer)
    if not hasattr(X, "astype"):
        X = np.asarray(X)
    X = X.astype(np.float32)

    start = time.time()
    model = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric=metric,
        min_dist=min_dist,
        spread=spread,
        n_epochs=n_epochs,
        learning_rate=learning_rate,
        init=init,
        random_state=seed,
        low_memory=low_memory,
        verbose=verbose,
        **kwargs,
    )
    embedding = model.fit_transform(X)
    runtime = time.time() - start

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="UMAP",
        runtime=runtime,
        expected_dims=n_components,
        params={
            "input_layer": input_layer,
            "n_components": n_components,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "seed": seed,
            "version": package_version("umap-learn"),
            "compute_device": "CPU",
            "n_neighbors": n_neighbors,
            "min_dist": min_dist,
            "metric": metric,
            "init": init,
            "spread": spread,
            "n_epochs": n_epochs,
            "learning_rate": learning_rate,
            "low_memory": low_memory,
            **kwargs,
        },
    )
    return out
