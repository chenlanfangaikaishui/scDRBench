"""PHATE adapter."""

from __future__ import annotations

import time
from typing import Optional

from anndata import AnnData

from ._utils import (
    as_float_array,
    ensure_finite_matrix,
    get_input_matrix,
    package_version,
    require_package,
    selected_gene_count,
    store_embedding,
)


def run_phate(
    adata: AnnData,
    input_layer: str = "log1p",
    n_components: int = 2,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_phate",
    seed: int = 2025,
    knn: int = 36,
    decay: int = 15,
    n_pca: Optional[int] = None,
    n_jobs: int = -2,
    verbose: bool = False,
    copy: bool = False,
    **kwargs,
) -> AnnData:
    """Run PHATE and write the embedding to adata.obsm[obsm_key]."""
    phate = require_package("phate")
    out = adata.copy() if copy else adata
    X = get_input_matrix(out, layer=input_layer, hvg_only=hvg_only, hvg_key=hvg_key, dense=False)
    ensure_finite_matrix(X, name=input_layer)
    X = as_float_array(X)

    start = time.time()
    operator = phate.PHATE(
        n_components=n_components,
        knn=knn,
        decay=decay,
        n_pca=n_pca,
        n_jobs=n_jobs,
        random_state=seed,
        verbose=verbose,
        **kwargs,
    )
    embedding = operator.fit_transform(X)
    runtime = time.time() - start

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="PHATE",
        runtime=runtime,
        expected_dims=n_components,
        params={
            "input_layer": input_layer,
            "n_components": n_components,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "seed": seed,
            "version": package_version("phate"),
            "compute_device": "CPU",
            "knn": knn,
            "decay": decay,
            "n_pca": n_pca,
            "n_jobs": n_jobs,
            **kwargs,
        },
    )
    return out
