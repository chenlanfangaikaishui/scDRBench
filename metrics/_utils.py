"""Shared utilities for scDRBench metric modules."""

from __future__ import annotations

from datetime import datetime
import os
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from preprocessing.reference import (
    build_sampled_scaled_hvg_reference,
    column_mean_std,
)


REALDATA_LABEL_MAP = {
    "BacherTCell": "new_cluster_names",
    "ZeiselBrain": "level1class",
    "BunisHSPC": "labels",
    "ZilionisLung": "Major.cell.type",
}


def to_dense_array(X, dtype=np.float32) -> np.ndarray:
    """Convert dense/sparse matrices to a numpy array."""
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=dtype)


def get_layer_or_X(adata: AnnData, layer: Optional[str] = "log1p"):
    if layer in (None, "X"):
        if adata.X is None:
            raise KeyError("adata.X is None.")
        return adata.X
    if layer not in adata.layers:
        raise KeyError(f"adata.layers['{layer}'] is missing.")
    return adata.layers[layer]


def get_hvg_mask(
    adata: AnnData,
    hvg_key: str = "highly_variable",
    hvg_only: bool = True,
) -> np.ndarray:
    if not hvg_only:
        return np.ones(adata.n_vars, dtype=bool)
    if hvg_key not in adata.var:
        raise KeyError(f"adata.var['{hvg_key}'] is missing. Run select_hvg() first.")
    mask = np.asarray(adata.var[hvg_key]).astype(bool)
    if mask.sum() == 0:
        raise ValueError(f"adata.var['{hvg_key}'] contains zero selected genes.")
    return mask


def get_reference_matrix(
    adata: AnnData,
    layer: str = "log1p",
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obs_mask: Optional[np.ndarray] = None,
    standardize: Optional[bool] = None,
    max_value: Optional[float] = 10.0,
    ddof: int = 1,
    dense: bool = True,
    dtype=np.float32,
):
    """
    Build a sampled high-dimensional reference without densifying all cells.

    The new default derives all-cell mean/std from sparse log1p HVGs, selects
    cells/HVGs while sparse, and only then materializes a dense matrix. Passing
    ``layer='scaled'`` keeps compatibility with legacy h5ad files and disables
    a second standardization unless ``standardize=True`` is explicit.
    """
    if obs_mask is None:
        obs_mask = np.ones(adata.n_obs, dtype=bool)
    else:
        obs_mask = np.asarray(obs_mask, dtype=bool)
        if obs_mask.shape != (adata.n_obs,):
            raise ValueError(f"obs_mask shape {obs_mask.shape} != ({adata.n_obs},).")

    if standardize is None:
        standardize = layer != "scaled"
    if standardize and hvg_only:
        return build_sampled_scaled_hvg_reference(
            adata,
            obs_mask=obs_mask,
            input_layer=layer,
            hvg_key=hvg_key,
            max_value=max_value,
            dtype=dtype,
            ddof=ddof,
        )

    X = get_layer_or_X(adata, layer=layer)
    var_mask = get_hvg_mask(adata, hvg_key=hvg_key, hvg_only=hvg_only)
    if standardize:
        mean, std = column_mean_std(X[:, var_mask], ddof=ddof)
    # Subset rows and columns before any dense conversion.
    X = X[obs_mask][:, var_mask]
    if dense:
        X = to_dense_array(X, dtype=dtype)
    elif dtype is not None:
        X = X.astype(dtype)
    if standardize:
        if not dense:
            raise ValueError("standardize=True requires dense=True after sampling.")
        mean = mean.astype(dtype, copy=False)
        std = std.astype(dtype, copy=False)
        X -= mean
        X /= std
        if max_value is not None:
            np.minimum(X, float(max_value), out=X)
    return X


def get_embedding(adata: AnnData, obsm_key: str, dtype=np.float32) -> np.ndarray:
    """Return and validate a low-dimensional embedding from adata.obsm."""
    if obsm_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{obsm_key}'] is missing.")
    Z = np.asarray(adata.obsm[obsm_key], dtype=dtype)
    if Z.ndim != 2:
        raise ValueError(f"Embedding '{obsm_key}' must be 2D, got shape {Z.shape}.")
    if Z.shape[0] != adata.n_obs:
        raise ValueError(f"Embedding '{obsm_key}' has {Z.shape[0]} rows, expected {adata.n_obs}.")
    if not np.isfinite(Z).all():
        raise ValueError(f"Embedding '{obsm_key}' contains NaN or Inf values.")
    return Z


def get_metric_sample_mask(
    adata: AnnData,
    obs_key: str = "metric_sample_1000",
    n_cells: int = 1000,
    seed: int = 2025,
    require_existing: bool = False,
) -> np.ndarray:
    """
    Return a cell mask for expensive metrics.

    This is compatible with preprocessing/1000cells_sampling.py, which stores
    the selected cells in adata.obs["metric_sample_1000"]. If the mask is absent
    and require_existing=False, the same deterministic sampling rule is used
    without modifying adata.
    """
    if obs_key in adata.obs:
        mask = np.asarray(adata.obs[obs_key]).astype(bool)
        if mask.shape[0] != adata.n_obs:
            raise ValueError(f"Sampling mask length {mask.shape[0]} != adata.n_obs {adata.n_obs}.")
        if mask.sum() == 0:
            raise ValueError(f"adata.obs['{obs_key}'] contains zero selected cells.")
        return mask

    if require_existing:
        raise KeyError(f"adata.obs['{obs_key}'] is missing. Run mark_metric_sample() first.")

    n_cells = int(n_cells)
    if n_cells <= 0:
        raise ValueError("n_cells must be positive.")
    if adata.n_obs <= n_cells:
        return np.ones(adata.n_obs, dtype=bool)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(adata.n_obs, size=n_cells, replace=False))
    mask = np.zeros(adata.n_obs, dtype=bool)
    mask[idx] = True
    return mask


def get_stratified_sample_mask(
    adata: AnnData,
    label_key: str,
    n_cells: int = 1000,
    seed: int = 2025,
    min_per_class: int = 2,
) -> np.ndarray:
    """Create a deterministic label-stratified mask for supervised metrics."""
    if label_key not in adata.obs:
        raise KeyError(f"label_key='{label_key}' not found in adata.obs.")
    if n_cells <= 0:
        raise ValueError("n_cells must be positive.")

    labels = adata.obs[label_key]
    valid_mask = np.asarray(~pd.isna(labels), dtype=bool)
    valid_indices = np.flatnonzero(valid_mask)
    if valid_indices.size <= n_cells:
        return valid_mask

    y = labels.iloc[valid_indices].astype(str).to_numpy()
    classes, inverse = np.unique(y, return_inverse=True)
    if n_cells < len(classes):
        raise ValueError(
            f"n_sample={n_cells} is smaller than the number of classes ({len(classes)})."
        )

    groups = [valid_indices[inverse == class_index] for class_index in range(len(classes))]
    minimum = max(1, int(min_per_class))
    base = np.asarray([min(minimum, len(group)) for group in groups], dtype=int)
    if int(base.sum()) > n_cells:
        base[:] = 1

    capacities = np.asarray([len(group) for group in groups], dtype=int) - base
    remaining = int(n_cells - base.sum())
    extra = np.zeros(len(groups), dtype=int)
    if remaining > 0 and int(capacities.sum()) > 0:
        raw = remaining * capacities / capacities.sum()
        extra = np.minimum(np.floor(raw).astype(int), capacities)
        leftover = int(remaining - extra.sum())
        fractional_order = np.argsort(-(raw - np.floor(raw)), kind="stable")
        for class_index in fractional_order:
            if leftover == 0:
                break
            if extra[class_index] < capacities[class_index]:
                extra[class_index] += 1
                leftover -= 1
        if leftover:
            for class_index in np.flatnonzero(extra < capacities):
                take = min(leftover, capacities[class_index] - extra[class_index])
                extra[class_index] += take
                leftover -= take
                if leftover == 0:
                    break

    rng = np.random.default_rng(seed)
    selected = []
    for group, n_group in zip(groups, base + extra):
        selected.extend(rng.choice(group, size=int(n_group), replace=False).tolist())
    mask = np.zeros(adata.n_obs, dtype=bool)
    mask[np.sort(np.asarray(selected, dtype=int))] = True
    return mask


def resolve_label_key(
    adata: AnnData,
    label_key: Optional[str] = None,
    dataset_name: Optional[str] = None,
    data_type: Optional[str] = None,
    realdata_label_map: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve real/simulation label columns."""
    label_key = label_key.strip() if label_key is not None else None
    if label_key:
        if label_key not in adata.obs:
            raise KeyError(f"label_key='{label_key}' not found in adata.obs.")
        return label_key

    if data_type == "simulation" and "Group" in adata.obs:
        return "Group"

    label_map = dict(REALDATA_LABEL_MAP)
    if realdata_label_map is not None:
        label_map.update(realdata_label_map)
    # Accept dataset stems and Windows/Linux paths; prefer an exact custom mapping.
    name = str(dataset_name or "").replace("\\", "/").rsplit("/", 1)[-1]
    if name.endswith(".h5ad"):
        name = name[:-5]
    names = [str(dataset_name or ""), name]
    if name.endswith("_seurat"):
        names.append(name[:-7])
    for name in names:
        if name in label_map:
            key = label_map[name]
            if key not in adata.obs:
                raise KeyError(f"Dataset '{dataset_name}' requires label column '{key}', which is missing.")
            return key

    for candidate in ["cell_type", "celltype", "label", "labels", "Group", "Major.cell.type", "new_cluster_names"]:
        if candidate in adata.obs:
            return candidate

    raise KeyError("No label column found. Pass label_key explicitly.")


def valid_labeled_mask(adata: AnnData, label_key: str) -> tuple[np.ndarray, np.ndarray]:
    labels = adata.obs[label_key]
    mask = ~pd.isna(labels)
    y = labels[mask].astype(str).values
    if len(np.unique(y)) < 2:
        raise ValueError(f"label_key='{label_key}' has fewer than two classes.")
    return np.asarray(mask), y


def list_obsm_keys(
    adata: AnnData,
    obsm_keys: Optional[Sequence[str]] = None,
    prefix: str = "X_",
    exclude: Optional[Iterable[str]] = None,
) -> list[str]:
    exclude_set = set(exclude or [])
    if obsm_keys is not None:
        return [key for key in obsm_keys if key in adata.obsm and key not in exclude_set]
    return sorted([key for key in adata.obsm.keys() if key.startswith(prefix) and key not in exclude_set])


def metric_record(
    adata: AnnData,
    obsm_key: str,
    metric_name: str,
    value: float,
    extra: Optional[Mapping[str, object]] = None,
) -> dict:
    """Create a flat metric record and include method metadata when available."""
    record = {
        "metric": metric_name,
        "method": obsm_key,
        "value": value,
        "n_cells_total": int(adata.n_obs),
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if extra:
        record.update(dict(extra))
    params = adata.uns.get("dimred_params", {}).get(obsm_key, {})
    for key in ["method", "version", "seed", "input_layer", "counts_layer", "n_hvg", "runtime_seconds", "compute_device"]:
        if key in params:
            record[f"dimred_{key}"] = params[key]
    return record


def save_records(records: Sequence[Mapping[str, object]], output_path: str) -> pd.DataFrame:
    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df
