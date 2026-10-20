"""Embedding plots from adata.obsm."""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


def _save(fig, output_path: Optional[str]):
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_embedding(
    adata,
    obsm_key: str,
    color_key: Optional[str] = None,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
    point_size: float = 6,
    alpha: float = 0.85,
):
    """Plot the first two dimensions of one embedding."""
    if obsm_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{obsm_key}'] is missing.")
    emb = np.asarray(adata.obsm[obsm_key])
    if emb.ndim != 2 or emb.shape[1] < 2:
        raise ValueError(f"Embedding '{obsm_key}' must have at least two dimensions.")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    if color_key is not None:
        if color_key not in adata.obs:
            raise KeyError(f"adata.obs['{color_key}'] is missing.")
        labels = adata.obs[color_key].astype(str)
        categories = sorted(labels.unique())
        cmap = plt.get_cmap("tab20")
        for i, category in enumerate(categories):
            mask = labels.values == category
            ax.scatter(emb[mask, 0], emb[mask, 1], s=point_size, alpha=alpha, label=category, color=cmap(i % 20))
        ax.legend(markerscale=2, fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        ax.scatter(emb[:, 0], emb[:, 1], s=point_size, alpha=alpha, color="#2f6f9f")

    ax.set_title(title or obsm_key)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, output_path)


def plot_embedding_grid(
    adata,
    obsm_keys: Sequence[str],
    color_key: Optional[str] = None,
    output_path: Optional[str] = None,
    n_cols: int = 3,
    point_size: float = 5,
):
    """Plot multiple embeddings in a grid."""
    n = len(obsm_keys)
    n_cols = max(1, int(n_cols))
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.7 * n_rows), squeeze=False)
    for ax, key in zip(axes.ravel(), obsm_keys):
        emb = np.asarray(adata.obsm[key])
        if color_key and color_key in adata.obs:
            labels = adata.obs[color_key].astype(str)
            categories = sorted(labels.unique())
            cmap = plt.get_cmap("tab20")
            for i, category in enumerate(categories):
                mask = labels.values == category
                ax.scatter(emb[mask, 0], emb[mask, 1], s=point_size, alpha=0.85, color=cmap(i % 20))
        else:
            ax.scatter(emb[:, 0], emb[:, 1], s=point_size, alpha=0.85, color="#2f6f9f")
        ax.set_title(key)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, output_path)
