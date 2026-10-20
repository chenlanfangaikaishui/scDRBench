"""LocalPaCMAP/LocalMAP adapter."""

from __future__ import annotations

import time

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


def run_localpacmap(
    adata: AnnData,
    input_layer: str = "log1p",
    n_components: int = 2,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_localpacmap",
    seed: int = 2025,
    n_neighbors: int = 10,
    mn_ratio: float = 0.5,
    fp_ratio: float = 2.0,
    init: str = "random",
    apply_pca: bool = False,
    verbose: bool = False,
    copy: bool = False,
    **kwargs,
) -> AnnData:
    """Run LocalMAP from pacmap and write the embedding to adata.obsm[obsm_key]."""
    pacmap = require_package("pacmap")
    if not hasattr(pacmap, "LocalMAP"):
        raise ImportError("The installed pacmap package does not expose LocalMAP.")

    out = adata.copy() if copy else adata
    X = get_input_matrix(out, layer=input_layer, hvg_only=hvg_only, hvg_key=hvg_key, dense=True)
    ensure_finite_matrix(X, name=input_layer)
    X = np.asarray(X, dtype=np.float32, order="C")

    np.random.seed(seed)
    start = time.time()
    model = pacmap.LocalMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        MN_ratio=mn_ratio,
        FP_ratio=fp_ratio,
        apply_pca=apply_pca,
        verbose=verbose,
        **kwargs,
    )
    embedding = model.fit_transform(X, init=init)
    runtime = time.time() - start

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="LocalPaCMAP",
        runtime=runtime,
        expected_dims=n_components,
        params={
            "input_layer": input_layer,
            "n_components": n_components,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "seed": seed,
            "version": package_version("pacmap"),
            "compute_device": "CPU",
            "n_neighbors": n_neighbors,
            "MN_ratio": mn_ratio,
            "FP_ratio": fp_ratio,
            "init": init,
            "apply_pca": apply_pca,
            **kwargs,
        },
    )
    return out
