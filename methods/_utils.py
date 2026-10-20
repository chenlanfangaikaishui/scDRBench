"""Shared helpers for scDRBench method adapters."""

from __future__ import annotations

import csv
from datetime import datetime
from importlib import metadata
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse


try:
    from scdrbench.preprocessing.normalize import get_matrix as _preprocess_get_matrix
except Exception:  # pragma: no cover - supports running adapters before packaging.
    try:
        from preprocessing.normalize import get_matrix as _preprocess_get_matrix
    except Exception:
        _preprocess_get_matrix = None

try:
    from scdrbench.preprocessing.check_data import check_embedding
except Exception:  # pragma: no cover
    try:
        from preprocessing.check_data import check_embedding
    except Exception:
        check_embedding = None


def require_package(import_name: str, package_name: Optional[str] = None) -> Any:
    """Import an optional dependency with a clear install-time error."""
    try:
        return __import__(import_name)
    except ImportError as exc:
        name = package_name or import_name
        raise ImportError(f"Running this method requires the optional package '{name}'.") from exc


def package_version(distribution_name: str, fallback: str = "unknown") -> str:
    """Return an installed package version without importing heavy dependencies."""
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return fallback


def get_input_matrix(
    adata: AnnData,
    layer: Optional[str] = "log1p",
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    dense: bool = False,
    dtype: Optional[Union[np.dtype, str]] = np.float32,
):
    """Return a method input matrix using preprocessing.normalize.get_matrix when available."""
    if _preprocess_get_matrix is not None:
        return _preprocess_get_matrix(
            adata,
            layer=layer,
            hvg_only=hvg_only,
            hvg_key=hvg_key,
            dense=dense,
            dtype=dtype,
        )

    X = adata.X if layer in (None, "X") else adata.layers[layer]
    if hvg_only:
        if hvg_key not in adata.var:
            raise KeyError(f"adata.var['{hvg_key}'] is missing. Run select_hvg() first.")
        mask = np.asarray(adata.var[hvg_key]).astype(bool)
        if mask.sum() == 0:
            raise ValueError(f"adata.var['{hvg_key}'] contains zero selected genes.")
        X = X[:, mask]
    if dense and sparse.issparse(X):
        X = X.toarray()
    if dense:
        X = np.asarray(X)
    if dtype is not None:
        X = X.astype(dtype)
    return X


def get_layer_matrix(adata: AnnData, layer: Optional[str] = "counts"):
    """Return adata.X or a named layer."""
    if layer in (None, "X"):
        if adata.X is None:
            raise KeyError("adata.X is None.")
        return adata.X
    if layer not in adata.layers:
        raise KeyError(f"adata.layers['{layer}'] is missing.")
    return adata.layers[layer]


def ensure_finite_matrix(X, name: str = "input") -> None:
    """Check NaN/Inf values without densifying sparse matrices."""
    values = X.data if sparse.issparse(X) else np.asarray(X)
    if values.size and not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or Inf values.")


def as_float_array(X, dtype: Union[np.dtype, str] = np.float32) -> np.ndarray:
    """Convert a dense/sparse matrix to a C-contiguous numpy array."""
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=dtype, order="C")


def selected_gene_count(adata: AnnData, hvg_key: str = "highly_variable", hvg_only: bool = True) -> int:
    if not hvg_only:
        return int(adata.n_vars)
    if hvg_key not in adata.var:
        return int(adata.n_vars)
    return int(np.asarray(adata.var[hvg_key]).astype(bool).sum())


def store_embedding(
    adata: AnnData,
    key: str,
    embedding,
    method: str,
    params: Mapping[str, Any],
    runtime: Optional[float] = None,
    expected_dims: Optional[int] = None,
) -> AnnData:
    """Write an embedding into adata.obsm and record reproducibility metadata."""
    emb = np.asarray(embedding, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"Embedding for {key} must be 2D, got shape {emb.shape}.")
    if emb.shape[0] != adata.n_obs:
        raise ValueError(f"Embedding for {key} has {emb.shape[0]} rows but adata has {adata.n_obs}.")
    if expected_dims is not None and emb.shape[1] != expected_dims:
        raise ValueError(f"Embedding for {key} has {emb.shape[1]} dimensions, expected {expected_dims}.")
    if not np.isfinite(emb).all():
        raise ValueError(f"Embedding for {key} contains NaN or Inf values.")

    adata.obsm[key] = emb
    if check_embedding is not None:
        check_embedding(adata, key, expected_dims=expected_dims)

    clean_params = _jsonable(dict(params))
    if runtime is not None:
        clean_params["runtime_seconds"] = float(runtime)
    clean_params["method"] = method
    clean_params["obsm_key"] = key
    clean_params["date"] = datetime.now().astimezone().isoformat(timespec="seconds")

    adata.uns.setdefault("dimred_params", {})
    adata.uns["dimred_params"][key] = clean_params
    return adata


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_counts_csv(
    adata: AnnData,
    output_path: Union[str, os.PathLike],
    layer: str = "counts",
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    cells_as_rows: bool = True,
) -> str:
    """Export a counts matrix with obs/var names for CLI methods."""
    X = get_input_matrix(
        adata,
        layer=layer,
        hvg_only=hvg_only,
        hvg_key=hvg_key,
        dense=True,
        dtype=np.float32,
    )
    var_names = adata.var_names
    if hvg_only and hvg_key in adata.var:
        var_names = var_names[np.asarray(adata.var[hvg_key]).astype(bool)]

    df = pd.DataFrame(X, index=adata.obs_names, columns=var_names)
    if not cells_as_rows:
        df = df.T

    output_path = str(output_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path)
    return output_path


def run_command(
    command: Sequence[str],
    cwd: Optional[str] = None,
    log_path: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> float:
    """Run an external command and optionally save combined stdout/stderr."""
    start = time.time()
    proc_env = os.environ.copy()
    if env:
        proc_env.update({str(key): str(value) for key, value in env.items()})
    proc = subprocess.run(
        list(command),
        cwd=cwd,
        env=proc_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.time() - start
    if log_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write(proc.stdout or "")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {proc.returncode}: {' '.join(command)}\n{proc.stdout}"
        )
    return elapsed


def load_embedding_file(path: Union[str, os.PathLike], expected_rows: Optional[int] = None) -> np.ndarray:
    """Load an embedding from npy/csv/tsv/txt."""
    path = str(path)
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        emb = np.load(path)
    else:
        sep = "\t" if suffix in {".tsv", ".txt"} else ","
        try:
            emb = pd.read_csv(path, index_col=0, sep=sep).values
        except Exception:
            emb = np.loadtxt(path, delimiter=sep)
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 1:
        emb = emb.reshape(-1, 1)
    if expected_rows is not None and emb.shape[0] != expected_rows:
        raise ValueError(f"Loaded embedding has {emb.shape[0]} rows, expected {expected_rows}.")
    return emb


def find_first_existing(paths: Iterable[Union[str, os.PathLike]]) -> Optional[str]:
    for path in paths:
        if path and os.path.exists(path):
            return str(path)
    return None


def write_runtime_row(path: Union[str, os.PathLike], row: Mapping[str, Any]) -> None:
    """Append a runtime row to a TSV file, creating the header if needed."""
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()), delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow(row)
