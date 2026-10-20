"""Summarize benchmark metric tables and compute method rankings."""

from __future__ import annotations

import os
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd


DEFAULT_METRIC_DIRECTIONS = {
    "pairwise_distance_spearman": "higher",
    # Historical output name retained for old CSV files.
    "distance_correlation": "higher",
    "ARI": "higher",
    "silhouette": "higher",
    "trustworthiness": "higher",
    "continuity": "higher",
    "EMD": "lower",
}


def load_metrics(path: str) -> pd.DataFrame:
    """Load a metric CSV written by metrics.evaluate."""
    return pd.read_csv(path)


def summarize_metrics(
    metrics: pd.DataFrame,
    group_cols: Sequence[str] = ("metric", "method"),
    value_col: str = "value",
) -> pd.DataFrame:
    """Return mean/std/count for each metric-method group."""
    df = metrics.copy()
    return (
        df.groupby(list(group_cols), dropna=False)[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "value_mean", "std": "value_std", "count": "n"})
    )


def rank_metrics(
    metrics: pd.DataFrame,
    metric_directions: Optional[Mapping[str, str]] = None,
    dataset_col: str = "dataset_name",
    method_col: str = "method",
    metric_col: str = "metric",
    value_col: str = "value",
) -> pd.DataFrame:
    """
    Rank methods within each dataset and metric.

    Higher is better for pairwise-distance Spearman, ARI, silhouette,
    trustworthiness, and continuity;
    lower is better for EMD.
    """
    metric_directions = dict(DEFAULT_METRIC_DIRECTIONS if metric_directions is None else metric_directions)
    rows = []
    for (dataset, metric), sub in metrics.groupby([dataset_col, metric_col], dropna=False):
        direction = metric_directions.get(metric, "higher")
        ascending = direction == "lower"
        sub = sub.copy()
        sub["rank"] = sub[value_col].rank(method="average", ascending=ascending, na_option="bottom")
        sub["metric_direction"] = direction
        rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def aggregate_ranks(
    ranked: pd.DataFrame,
    method_col: str = "method",
    rank_col: str = "rank",
) -> pd.DataFrame:
    """Aggregate ranks across datasets/metrics."""
    if ranked.empty:
        return ranked
    return (
        ranked.groupby(method_col, dropna=False)[rank_col]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_rank", "std": "std_rank", "count": "n_ranked"})
        .sort_values("mean_rank", ascending=True)
    )


def summarize_file(
    metrics_csv: str,
    output_dir: str,
) -> dict[str, str]:
    """Create summary, ranked, and aggregate-rank CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    metrics = load_metrics(metrics_csv)
    summary = summarize_metrics(metrics)
    ranked = rank_metrics(metrics)
    agg = aggregate_ranks(ranked)
    paths = {
        "summary": os.path.join(output_dir, "metrics_summary.csv"),
        "ranked": os.path.join(output_dir, "metrics_ranked.csv"),
        "aggregate_rank": os.path.join(output_dir, "metrics_aggregate_rank.csv"),
    }
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    ranked.to_csv(paths["ranked"], index=False, encoding="utf-8-sig")
    agg.to_csv(paths["aggregate_rank"], index=False, encoding="utf-8-sig")
    return paths
