"""Adjusted Rand Index on KMeans labels from embeddings."""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
from anndata import AnnData
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from ._utils import get_embedding, metric_record, resolve_label_key, valid_labeled_mask


def compute_ari(
    adata: AnnData,
    obsm_key: str,
    label_key: Optional[str] = None,
    dataset_name: Optional[str] = None,
    data_type: Optional[str] = None,
    realdata_label_map: Optional[Mapping[str, str]] = None,
    seed: int = 2025,
    n_init: int = 20,
) -> dict:
    """Cluster an embedding with KMeans and compute ARI against true labels."""
    label_key = resolve_label_key(
        adata,
        label_key=label_key,
        dataset_name=dataset_name,
        data_type=data_type,
        realdata_label_map=realdata_label_map,
    )
    mask, true_labels = valid_labeled_mask(adata, label_key)
    Z = get_embedding(adata, obsm_key)[mask]
    n_clusters = int(len(np.unique(true_labels)))
    labels_pred = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed).fit_predict(Z)
    ari = adjusted_rand_score(true_labels, labels_pred)
    return {
        "ARI": float(ari),
        "label_key": label_key,
        "n_cells_used": int(Z.shape[0]),
        "n_clusters": n_clusters,
        "n_dims": int(Z.shape[1]),
        "seed": int(seed),
        "n_init": int(n_init),
        "cluster_method": "KMeans",
    }


def evaluate_ari_for_obsm(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> dict:
    result = compute_ari(adata, obsm_key, **kwargs)
    return metric_record(adata, obsm_key, "ARI", result["ARI"], {k: v for k, v in result.items() if k != "ARI"})
