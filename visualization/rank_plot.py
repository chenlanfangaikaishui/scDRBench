"""Rank visualizations."""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def _load(df_or_path):
    return pd.read_csv(df_or_path) if isinstance(df_or_path, str) else df_or_path.copy()


def _save(fig, output_path: Optional[str]):
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_rank_heatmap(
    ranked,
    output_path: Optional[str] = None,
    method_col: str = "method",
    metric_col: str = "metric",
    rank_col: str = "rank",
):
    """Plot average rank heatmap with methods as rows and metrics as columns."""
    df = _load(ranked)
    pivot = df.pivot_table(index=method_col, columns=metric_col, values=rank_col, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * pivot.shape[1]), max(4, 0.35 * pivot.shape[0])))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    ax.set_title("Average rank by metric")
    fig.colorbar(im, ax=ax, label="Rank")
    fig.tight_layout()
    return _save(fig, output_path)


def plot_aggregate_rank(
    aggregate_rank,
    output_path: Optional[str] = None,
    method_col: str = "method",
    rank_col: str = "mean_rank",
):
    """Plot aggregate mean rank per method."""
    df = _load(aggregate_rank).sort_values(rank_col, ascending=True)
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(df)), 4.5))
    ax.bar(df[method_col].astype(str), df[rank_col], color="#59a14f")
    ax.set_ylabel("Mean rank")
    ax.set_xlabel("")
    ax.set_title("Aggregate method rank")
    ax.tick_params(axis="x", rotation=45)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, output_path)
