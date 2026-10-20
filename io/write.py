"""Write AnnData, metrics, params, and embeddings."""

from __future__ import annotations

import json
import os
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from anndata import AnnData


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def write_h5ad(adata: AnnData, path: str, compression: str | None = None) -> str:
    """Write AnnData to h5ad."""
    _ensure_parent(path)
    adata.write_h5ad(path, compression=compression)
    return path


def write_metrics(metrics, path: str, index: bool = False) -> str:
    """Write a metrics DataFrame or record list to CSV."""
    _ensure_parent(path)
    df = metrics if isinstance(metrics, pd.DataFrame) else pd.DataFrame(metrics)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def write_params(params: Mapping, path: str) -> str:
    """Write parameter metadata to JSON or CSV."""
    _ensure_parent(path)
    if path.lower().endswith(".json"):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(params, handle, indent=2, ensure_ascii=False)
    else:
        pd.DataFrame.from_dict(params, orient="index").to_csv(path, index_label="key", encoding="utf-8-sig")
    return path


def export_obsm(
    adata: AnnData,
    obsm_key: str,
    path: str,
    include_obs_names: bool = True,
) -> str:
    """Export one embedding from adata.obsm to CSV/TSV/NPY."""
    if obsm_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{obsm_key}'] is missing.")
    _ensure_parent(path)
    emb = np.asarray(adata.obsm[obsm_key])
    if path.lower().endswith(".npy"):
        np.save(path, emb)
        return path
    sep = "\t" if path.lower().endswith(".tsv") else ","
    index = adata.obs_names if include_obs_names else None
    df = pd.DataFrame(emb, index=index, columns=[f"{obsm_key}_{i + 1}" for i in range(emb.shape[1])])
    df.to_csv(path, sep=sep, index=include_obs_names)
    return path


def export_obsm_many(
    adata: AnnData,
    obsm_keys: Sequence[str],
    output_dir: str,
    suffix: str = ".csv",
) -> list[str]:
    """Export multiple embeddings into one directory."""
    os.makedirs(output_dir, exist_ok=True)
    return [export_obsm(adata, key, os.path.join(output_dir, f"{key}{suffix}")) for key in obsm_keys]
