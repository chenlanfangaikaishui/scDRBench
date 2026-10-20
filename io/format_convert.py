"""Format conversion helpers for method-specific inputs and outputs."""

from __future__ import annotations

import os
from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .read import read_count_matrix, dataframe_to_adata


def csv_to_h5ad(
    csv_path: str,
    output_h5ad: str,
    transpose: bool = False,
    counts_layer: str = "counts",
) -> str:
    """Convert a CSV/TSV expression matrix to h5ad."""
    df = read_count_matrix(csv_path, transpose=transpose)
    adata = dataframe_to_adata(df, counts_layer=counts_layer)
    os.makedirs(os.path.dirname(os.path.abspath(output_h5ad)), exist_ok=True)
    adata.write_h5ad(output_h5ad)
    return output_h5ad


def h5ad_to_csv(
    h5ad_path: str,
    output_csv: str,
    layer: Optional[str] = "counts",
    hvg_only: bool = False,
    hvg_key: str = "highly_variable",
    cells_as_rows: bool = True,
) -> str:
    """Export adata.X or one layer to CSV/TSV."""
    adata = ad.read_h5ad(h5ad_path)
    X = adata.X if layer in (None, "X") else adata.layers[layer]
    var_names = adata.var_names
    if hvg_only:
        if hvg_key not in adata.var:
            raise KeyError(f"adata.var['{hvg_key}'] is missing.")
        mask = np.asarray(adata.var[hvg_key]).astype(bool)
        X = X[:, mask]
        var_names = var_names[mask]
    if sparse.issparse(X):
        X = X.toarray()
    df = pd.DataFrame(np.asarray(X), index=adata.obs_names, columns=var_names)
    if not cells_as_rows:
        df = df.T
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    sep = "\t" if output_csv.lower().endswith(".tsv") else ","
    df.to_csv(output_csv, sep=sep)
    return output_csv


def export_method_matrix(
    adata,
    output_path: str,
    layer: str = "log1p",
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    dense: bool = True,
    dtype=np.float32,
) -> str:
    """Export a method input matrix as .npy or .csv."""
    X = adata.X if layer in (None, "X") else adata.layers[layer]
    var_names = adata.var_names
    if hvg_only:
        if hvg_key not in adata.var:
            raise KeyError(f"adata.var['{hvg_key}'] is missing.")
        mask = np.asarray(adata.var[hvg_key]).astype(bool)
        X = X[:, mask]
        var_names = var_names[mask]
    if dense and sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=dtype)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if output_path.lower().endswith(".npy"):
        np.save(output_path, X)
    else:
        pd.DataFrame(X, index=adata.obs_names, columns=var_names).to_csv(output_path)
    return output_path
