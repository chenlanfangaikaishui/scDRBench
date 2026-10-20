"""t-SNE adapter."""

from __future__ import annotations

import inspect
import time
from typing import Union

import numpy as np
from anndata import AnnData
from sklearn.manifold import TSNE

from ._utils import (
    as_float_array,
    ensure_finite_matrix,
    get_input_matrix,
    package_version,
    selected_gene_count,
    store_embedding,
)


def run_tsne(
    adata: AnnData,
    input_layer: str = "log1p",
    n_components: int = 2,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_tsne",
    seed: int = 2025,
    perplexity: float = 30.0,
    max_iter: int = 1000,
    learning_rate: Union[str, float] = "auto",
    init: str = "random",
    method: str = "barnes_hut",
    verbose: int = 0,
    copy: bool = False,
) -> AnnData:
    """Run t-SNE and write the embedding to adata.obsm[obsm_key]."""
    out = adata.copy() if copy else adata
    X = get_input_matrix(out, layer=input_layer, hvg_only=hvg_only, hvg_key=hvg_key, dense=False)
    ensure_finite_matrix(X, name=input_layer)
    X = as_float_array(X, dtype=np.float32)

    if X.shape[0] <= 1:
        raise ValueError("t-SNE requires at least two cells.")
    effective_perplexity = min(float(perplexity), max(1.0, (X.shape[0] - 1) / 3))

    effective_method = "exact" if n_components > 3 and method == "barnes_hut" else method
    tsne_kwargs = {
        "n_components": n_components,
        "perplexity": effective_perplexity,
        "learning_rate": learning_rate,
        "init": init,
        "random_state": seed,
        "method": effective_method,
        "verbose": verbose,
    }
    signature = inspect.signature(TSNE)
    if "max_iter" in signature.parameters:
        tsne_kwargs["max_iter"] = max_iter
    else:
        tsne_kwargs["n_iter"] = max_iter

    start = time.time()
    embedding = TSNE(**tsne_kwargs).fit_transform(X)
    runtime = time.time() - start

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="t-SNE",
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
            "perplexity": effective_perplexity,
            "requested_perplexity": perplexity,
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "init": init,
            "method": effective_method,
            "requested_method": method,
        },
    )
    return out
