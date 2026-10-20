"""High-level plotting workflow for completed scDRBench results."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd

from benchmark.summarize import aggregate_ranks, rank_metrics
from metrics._utils import resolve_label_key
from .plot_embedding import plot_embedding_grid
from .plot_metrics import plot_metric_bar
from .rank_plot import plot_aggregate_rank, plot_rank_heatmap


def _close(fig) -> None:
    plt.close(fig)


def plot_results(
    h5ad_path: str,
    output_dir: str,
    metrics_csv: Optional[str] = None,
    label_key: Optional[str] = None,
    data_type: Optional[str] = None,
    obsm_keys: Optional[Sequence[str]] = None,
    n_cols: int = 3,
    point_size: float = 5,
) -> dict[str, str]:
    """Create embedding, metric, and rank plots from completed results."""
    os.makedirs(output_dir, exist_ok=True)
    adata = ad.read_h5ad(h5ad_path)
    dataset_name = Path(h5ad_path).stem

    keys = (
        [key for key in adata.obsm.keys() if str(key).startswith("X_")]
        if obsm_keys is None
        else list(obsm_keys)
    )
    missing = [key for key in keys if key not in adata.obsm]
    if missing:
        raise KeyError(f"Embedding keys not found in adata.obsm: {missing}")
    keys = [key for key in keys if getattr(adata.obsm[key], "shape", (0, 0))[1] >= 2]
    if not keys:
        raise ValueError("No embedding with at least two dimensions was found.")

    resolved_label = None
    if label_key is not None or data_type == "realdata":
        try:
            resolved_label = resolve_label_key(
                adata,
                label_key=label_key,
                data_type=data_type,
                dataset_name=dataset_name,
            )
        except KeyError:
            if label_key is not None:
                raise

    outputs: dict[str, str] = {}
    embedding_path = os.path.join(output_dir, "embedding_grid.png")
    fig = plot_embedding_grid(
        adata,
        obsm_keys=keys,
        color_key=resolved_label,
        output_path=embedding_path,
        n_cols=n_cols,
        point_size=point_size,
    )
    _close(fig)
    outputs["embedding_grid"] = embedding_path

    if metrics_csv is None:
        return outputs
    metrics = pd.read_csv(metrics_csv)
    required = {"metric", "method", "value"}
    if not required.issubset(metrics.columns):
        raise ValueError(f"metrics CSV must contain columns: {sorted(required)}")

    for metric in metrics["metric"].dropna().astype(str).unique():
        metric_path = os.path.join(output_dir, f"metric_{metric}_bar.png")
        fig = plot_metric_bar(metrics, metric=metric, output_path=metric_path)
        _close(fig)
        outputs[f"metric_{metric}"] = metric_path

    if "dataset_name" in metrics.columns:
        ranked = rank_metrics(metrics)
        if not ranked.empty:
            heatmap_path = os.path.join(output_dir, "rank_heatmap.png")
            fig = plot_rank_heatmap(ranked, output_path=heatmap_path)
            _close(fig)
            outputs["rank_heatmap"] = heatmap_path

            aggregate = aggregate_ranks(ranked)
            aggregate_path = os.path.join(output_dir, "aggregate_rank.png")
            fig = plot_aggregate_rank(aggregate, output_path=aggregate_path)
            _close(fig)
            outputs["aggregate_rank"] = aggregate_path

    return outputs
