"""Batch evaluation helpers for h5ad files with embeddings in adata.obsm."""

from __future__ import annotations

import gc
import os
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd
import scanpy as sc
from anndata import AnnData

from ._utils import list_obsm_keys, resolve_label_key, save_records
from .ari import evaluate_ari_for_obsm
from .emd import evaluate_emd_for_obsm
from .pairwise_distance_spearman import evaluate_pairwise_distance_spearman_for_obsm
from .silhouette import evaluate_silhouette_for_obsm
from .trustworthiness_continuity import evaluate_trustworthiness_continuity_for_obsm


def evaluate_adata(
    adata: AnnData,
    dataset_name: Optional[str] = None,
    data_type: Optional[str] = None,
    obsm_keys: Optional[Sequence[str]] = None,
    metrics: Sequence[str] = ("pairwise_distance_spearman", "EMD", "ARI", "silhouette"),
    label_key: Optional[str] = None,
    realdata_label_map: Optional[Mapping[str, str]] = None,
    reference_layer: str = "log1p",
    hvg_key: str = "highly_variable",
    sample_obs_key: str = "metric_sample_1000",
    n_sample: int = 1000,
    seed: int = 2025,
    silhouette_label_mode: str = "true",
    silhouette_sample_strategy: str = "stratified",
) -> pd.DataFrame:
    """Evaluate selected adata.obsm embeddings and return a tidy DataFrame."""
    records: list[dict] = []
    keys = list_obsm_keys(adata, obsm_keys=obsm_keys)
    metric_aliases = {"distance_correlation": "pairwise_distance_spearman"}
    metrics_to_run = list(dict.fromkeys(metric_aliases.get(metric, metric) for metric in metrics))
    if any(metric in {"ARI", "silhouette"} for metric in metrics_to_run):
        try:
            label_key = resolve_label_key(
                adata,
                label_key=label_key,
                dataset_name=dataset_name,
                data_type=data_type,
                realdata_label_map=realdata_label_map,
            )
        except KeyError:
            metrics_to_run = [metric for metric in metrics_to_run if metric not in {"ARI", "silhouette"}]
    for obsm_key in keys:
        for metric in metrics_to_run:
            try:
                common = {
                    "dataset_name": dataset_name,
                    "data_type": data_type,
                }
                if metric == "pairwise_distance_spearman":
                    row = evaluate_pairwise_distance_spearman_for_obsm(
                        adata,
                        obsm_key,
                        reference_layer=reference_layer,
                        hvg_key=hvg_key,
                        sample_obs_key=sample_obs_key,
                        n_sample=n_sample,
                        seed=seed,
                    )
                    row.update(common)
                    records.append(row)
                elif metric == "EMD":
                    row = evaluate_emd_for_obsm(
                        adata,
                        obsm_key,
                        reference_layer=reference_layer,
                        hvg_key=hvg_key,
                        sample_obs_key=sample_obs_key,
                        n_sample=n_sample,
                        seed=seed,
                    )
                    row.update(common)
                    records.append(row)
                elif metric == "ARI":
                    row = evaluate_ari_for_obsm(
                        adata,
                        obsm_key,
                        label_key=label_key,
                        dataset_name=dataset_name,
                        data_type=data_type,
                        realdata_label_map=realdata_label_map,
                        seed=seed,
                    )
                    row.update(common)
                    records.append(row)
                elif metric == "silhouette":
                    row = evaluate_silhouette_for_obsm(
                        adata,
                        obsm_key,
                        label_key=label_key,
                        dataset_name=dataset_name,
                        data_type=data_type,
                        realdata_label_map=realdata_label_map,
                        label_mode=silhouette_label_mode,
                        sample_obs_key=sample_obs_key,
                        n_sample=n_sample,
                        sample_strategy=silhouette_sample_strategy,
                        seed=seed,
                    )
                    row.update(common)
                    records.append(row)
                elif metric in {"trustworthiness", "continuity", "trustworthiness_continuity"}:
                    rows = evaluate_trustworthiness_continuity_for_obsm(
                        adata,
                        obsm_key,
                        reference_layer=reference_layer,
                        hvg_key=hvg_key,
                        sample_obs_key=sample_obs_key,
                        n_sample=n_sample,
                        seed=seed,
                    )
                    for row in rows:
                        row.update(common)
                        records.append(row)
                else:
                    raise ValueError(f"Unknown metric: {metric}")
            except Exception as exc:
                records.append({
                    "dataset_name": dataset_name,
                    "data_type": data_type,
                    "method": obsm_key,
                    "metric": metric,
                    "value": float("nan"),
                    "error": str(exc),
                })
    return pd.DataFrame(records)


def evaluate_h5ad_dir(
    adata_dir: str,
    output_csv: str,
    data_type: Optional[str] = None,
    obsm_keys: Optional[Sequence[str]] = None,
    metrics: Sequence[str] = ("pairwise_distance_spearman", "EMD", "ARI", "silhouette"),
    label_key: Optional[str] = None,
    realdata_label_map: Optional[Mapping[str, str]] = None,
    reference_layer: str = "log1p",
    hvg_key: str = "highly_variable",
    sample_obs_key: str = "metric_sample_1000",
    n_sample: int = 1000,
    seed: int = 2025,
    silhouette_label_mode: str = "true",
    silhouette_sample_strategy: str = "stratified",
    temp_every_dataset: bool = True,
) -> pd.DataFrame:
    """Evaluate every .h5ad in a directory and save one CSV summary."""
    all_records: list[dict] = []
    files = sorted([fname for fname in os.listdir(adata_dir) if fname.endswith(".h5ad")])
    for fname in files:
        dataset_name = fname[:-5]
        path = os.path.join(adata_dir, fname)
        adata = sc.read_h5ad(path)
        df = evaluate_adata(
            adata,
            dataset_name=dataset_name,
            data_type=data_type,
            obsm_keys=obsm_keys,
            metrics=metrics,
            label_key=label_key,
            realdata_label_map=realdata_label_map,
            reference_layer=reference_layer,
            hvg_key=hvg_key,
            sample_obs_key=sample_obs_key,
            n_sample=n_sample,
            seed=seed,
            silhouette_label_mode=silhouette_label_mode,
            silhouette_sample_strategy=silhouette_sample_strategy,
        )
        all_records.extend(df.to_dict("records"))
        if temp_every_dataset:
            save_records(all_records, output_csv.replace(".csv", "_temp.csv"))
        del adata
        gc.collect()
    return save_records(all_records, output_csv)
