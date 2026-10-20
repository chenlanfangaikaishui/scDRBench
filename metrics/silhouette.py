"""Silhouette metrics for embeddings."""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
from anndata import AnnData
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from ._utils import (
    get_embedding,
    get_metric_sample_mask,
    get_stratified_sample_mask,
    metric_record,
    resolve_label_key,
    valid_labeled_mask,
)


def compute_silhouette(
    adata: AnnData,
    obsm_key: str,
    label_key: Optional[str] = None,
    dataset_name: Optional[str] = None,
    data_type: Optional[str] = None,
    realdata_label_map: Optional[Mapping[str, str]] = None,
    label_mode: str = "true",
    seed: int = 2025,
    n_init: int = 20,
    metric: str = "euclidean",
    sample_obs_key: str = "metric_sample_1000",
    n_sample: int = 1000,
    require_sample_mask: bool = False,
    sample_strategy: str = "stratified",
) -> dict:
    """
    Compute silhouette on an embedding.

    label_mode="true" uses biological/simulation labels.
    label_mode="kmeans" reproduces the older scripts that used KMeans labels.
    """
    label_key = resolve_label_key(
        adata,
        label_key=label_key,
        dataset_name=dataset_name,
        data_type=data_type,
        realdata_label_map=realdata_label_map,
    )
    labeled_mask, all_true_labels = valid_labeled_mask(adata, label_key)
    if sample_strategy == "stratified":
        eval_mask = get_stratified_sample_mask(
            adata,
            label_key=label_key,
            n_cells=n_sample,
            seed=seed,
            min_per_class=2,
        )
    elif sample_strategy == "shared":
        sample_mask = get_metric_sample_mask(
            adata,
            obs_key=sample_obs_key,
            n_cells=n_sample,
            seed=seed,
            require_existing=require_sample_mask,
        )
        eval_mask = labeled_mask & sample_mask
    else:
        raise ValueError("sample_strategy must be 'stratified' or 'shared'.")
    if int(eval_mask.sum()) < 3:
        raise ValueError("Silhouette requires at least three sampled labeled cells.")

    Z = get_embedding(adata, obsm_key)[eval_mask]
    true_labels = adata.obs.loc[eval_mask, label_key].astype(str).values
    sampled_n_clusters = int(len(np.unique(true_labels)))
    if sampled_n_clusters < 2:
        raise ValueError("The silhouette sample contains fewer than two classes.")
    n_clusters = int(len(np.unique(all_true_labels)))
    if label_mode == "true":
        labels = true_labels
    elif label_mode == "kmeans":
        labels = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed).fit_predict(Z)
    else:
        raise ValueError("label_mode must be 'true' or 'kmeans'.")

    sil = silhouette_score(Z, labels, metric=metric)
    return {
        "silhouette": float(sil),
        "label_key": label_key,
        "label_mode": label_mode,
        "n_cells_used": int(Z.shape[0]),
        "n_cells_labeled": int(labeled_mask.sum()),
        "n_clusters": int(len(np.unique(labels))),
        "n_clusters_total": n_clusters,
        "n_dims": int(Z.shape[1]),
        "seed": int(seed),
        "n_init": int(n_init),
        "metric_name": metric,
        "sample_strategy": sample_strategy,
        "sample_obs_key": (
            sample_obs_key
            if sample_strategy == "shared" and sample_obs_key in adata.obs
            else None
        ),
        "n_sample": int(n_sample),
    }


def evaluate_silhouette_for_obsm(
    adata: AnnData,
    obsm_key: str,
    **kwargs,
) -> dict:
    result = compute_silhouette(adata, obsm_key, **kwargs)
    return metric_record(
        adata,
        obsm_key,
        "silhouette",
        result["silhouette"],
        {k: v for k, v in result.items() if k != "silhouette"},
    )
