"""Metric summary plots."""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def _load(metrics):
    return pd.read_csv(metrics) if isinstance(metrics, str) else metrics.copy()


def _save(fig, output_path: Optional[str]):
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_metric_bar(
    metrics,
    metric: str,
    output_path: Optional[str] = None,
    method_col: str = "method",
    value_col: str = "value",
):
    """Plot mean metric value per method."""
    df = _load(metrics)
    sub = df[df["metric"] == metric]
    summary = sub.groupby(method_col)[value_col].mean().sort_values(ascending=(metric == "EMD"))
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(summary)), 4.5))
    summary.plot(kind="bar", ax=ax, color="#4c78a8")
    ax.set_ylabel(metric)
    ax.set_xlabel("")
    ax.set_title(f"{metric} by method")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_metric_box(
    metrics,
    metric: str,
    output_path: Optional[str] = None,
    method_col: str = "method",
    value_col: str = "value",
):
    """Plot metric distributions across datasets."""
    df = _load(metrics)
    sub = df[df["metric"] == metric]
    methods = sorted(sub[method_col].dropna().unique())
    values = [sub.loc[sub[method_col] == method, value_col].dropna().values for method in methods]
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(methods)), 4.5))
    ax.boxplot(values, labels=methods, showfliers=False)
    ax.set_ylabel(metric)
    ax.set_xlabel("")
    ax.set_title(f"{metric} distribution")
    ax.tick_params(axis="x", rotation=45)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, output_path)
