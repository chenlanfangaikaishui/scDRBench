"""Read h5ad and tabular expression inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import anndata as ad
import pandas as pd
import scanpy as sc
from scipy import io as scipy_io


def read_h5ad(path: str):
    """Read an AnnData h5ad file."""
    return sc.read_h5ad(path)


def read_count_matrix(
    path: str,
    sep: Optional[str] = None,
    index_col: int | str | None = 0,
    transpose: bool = False,
) -> pd.DataFrame:
    """
    Read a CSV/TSV/TXT count matrix as a DataFrame.

    By convention rows are cells and columns are genes unless transpose=True.
    """
    suffix = Path(path).suffix.lower()
    if sep is None:
        sep = "\t" if suffix in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, sep=sep, index_col=index_col)
    if transpose:
        df = df.T
    return df


def read_mtx(path: str):
    """Read a Matrix Market file."""
    return scipy_io.mmread(path)


def read_input(
    path: str,
    input_format: str = "auto",
    transpose: bool = False,
):
    """Read h5ad, csv/tsv, or mtx input."""
    suffix = Path(path).suffix.lower()
    fmt = input_format.lower()
    if fmt == "auto":
        if suffix == ".h5ad":
            fmt = "h5ad"
        elif suffix in {".csv", ".tsv", ".txt"}:
            fmt = "table"
        elif suffix == ".mtx":
            fmt = "mtx"
        else:
            raise ValueError(f"Cannot infer input format from suffix '{suffix}'.")

    if fmt == "h5ad":
        return read_h5ad(path)
    if fmt in {"csv", "tsv", "table"}:
        return read_count_matrix(path, transpose=transpose)
    if fmt == "mtx":
        return read_mtx(path)
    raise ValueError(f"Unknown input_format: {input_format}")


def dataframe_to_adata(
    df: pd.DataFrame,
    counts_layer: str = "counts",
):
    """Convert a cells x genes DataFrame to AnnData with a counts layer."""
    adata = ad.AnnData(X=df.values)
    adata.obs_names = df.index.astype(str)
    adata.var_names = df.columns.astype(str)
    adata.layers[counts_layer] = adata.X.copy()
    return adata
