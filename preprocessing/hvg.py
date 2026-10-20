"""
HVG selection utilities for scDRBench preprocessing.

The benchmark should use a fixed HVG strategy so that differences between
methods are not caused by inconsistent gene selection.

Typical usage
-------------
    from scdrbench.preprocessing.hvg import select_hvg, subset_to_hvg

    adata = select_hvg(
        adata,
        n_top_genes=2000,
        counts_layer="counts",
        flavor="seurat_v3",
        batch_key=None,
    )

    adata_hvg = subset_to_hvg(adata, hvg_key="highly_variable")
"""

from __future__ import annotations

from typing import Optional, Sequence
import warnings

import numpy as np
import scanpy as sc
from anndata import AnnData


def _ensure_counts_available(adata: AnnData, counts_layer: str = "counts") -> None:
    if counts_layer not in adata.layers:
        raise KeyError(
            f"adata.layers['{counts_layer}'] is missing. "
            "HVG selection with flavor='seurat_v3' should use raw counts."
        )


def _copy_with_X_from_layer(
    adata: AnnData,
    layer: str,
    obs_columns: Optional[Sequence[str]] = None,
) -> AnnData:
    """Create a minimal AnnData containing only the selected matrix/metadata."""
    if layer == "X":
        if adata.X is None:
            raise KeyError("adata.X is None.")
        X = adata.X
    else:
        if layer not in adata.layers:
            raise KeyError(f"Layer '{layer}' not found in adata.layers.")
        X = adata.layers[layer]

    columns = list(obs_columns or [])
    missing = [column for column in columns if column not in adata.obs]
    if missing:
        raise KeyError(f"obs columns not found: {missing}")
    obs = adata.obs.loc[:, columns].copy() if columns else adata.obs.iloc[:, :0].copy()
    var = adata.var.iloc[:, :0].copy()
    return AnnData(X=X.copy(), obs=obs, var=var)


def select_hvg(
    adata: AnnData,
    n_top_genes: int = 2000,
    counts_layer: str = "counts",
    hvg_key: str = "highly_variable",
    flavor: str = "seurat_v3",
    batch_key: Optional[str] = None,
    subset: bool = False,
    inplace: bool = True,
) -> AnnData:
    """
    Select highly variable genes and store the HVG mask in adata.var[hvg_key].

    Parameters
    ----------
    adata
        AnnData object.
    n_top_genes
        Number of HVGs. For your current design, 2000 can be used as the
        main setting, while 1000/4000 can be used for sensitivity analyses.
    counts_layer
        Layer containing raw counts. Required for seurat_v3 HVG selection.
    hvg_key
        Name of the boolean HVG column to store in adata.var.
    flavor
        HVG method. Recommended: "seurat_v3" for raw counts.
        Fallback options include "seurat" or "cell_ranger".
    batch_key
        Optional batch column in adata.obs for batch-aware HVG selection.
    subset
        If True, return adata restricted to HVGs.
    inplace
        If True, write HVG information to the provided AnnData object.
        If False, operate on a copy.

    Returns
    -------
    AnnData
        AnnData with adata.var[hvg_key] and adata.uns["hvg"] updated.
    """
    if n_top_genes <= 0:
        raise ValueError("n_top_genes must be positive.")

    target = adata if inplace else adata.copy()

    if flavor == "seurat_v3":
        _ensure_counts_available(target, counts_layer=counts_layer)
        obs_columns = [batch_key] if batch_key is not None else None
        tmp = _copy_with_X_from_layer(target, counts_layer, obs_columns=obs_columns)

        try:
            sc.pp.highly_variable_genes(
                tmp,
                n_top_genes=n_top_genes,
                flavor="seurat_v3",
                batch_key=batch_key,
                subset=False,
                inplace=True,
            )
        except ImportError as exc:
            warnings.warn(
                "flavor='seurat_v3' requires scikit-misc. "
                "Falling back to log-normalized flavor='seurat'. "
                f"Original error: {exc}",
                RuntimeWarning,
            )
            tmp = _copy_with_X_from_layer(target, counts_layer, obs_columns=obs_columns)
            sc.pp.normalize_total(tmp, target_sum=1e4)
            sc.pp.log1p(tmp)
            sc.pp.highly_variable_genes(
                tmp,
                n_top_genes=n_top_genes,
                flavor="seurat",
                batch_key=batch_key,
                subset=False,
                inplace=True,
            )
    else:
        # For "seurat" or "cell_ranger", use log-normalized expression if available;
        # otherwise normalize/log1p counts temporarily.
        if "log1p" in target.layers:
            tmp = _copy_with_X_from_layer(
                target,
                "log1p",
                obs_columns=[batch_key] if batch_key is not None else None,
            )
        else:
            _ensure_counts_available(target, counts_layer=counts_layer)
            tmp = _copy_with_X_from_layer(
                target,
                counts_layer,
                obs_columns=[batch_key] if batch_key is not None else None,
            )
            sc.pp.normalize_total(tmp, target_sum=1e4)
            sc.pp.log1p(tmp)

        sc.pp.highly_variable_genes(
            tmp,
            n_top_genes=n_top_genes,
            flavor=flavor,
            batch_key=batch_key,
            subset=False,
            inplace=True,
        )

    if "highly_variable" not in tmp.var:
        raise RuntimeError("scanpy did not create tmp.var['highly_variable'].")

    hvg_mask = np.asarray(tmp.var["highly_variable"]).astype(bool)
    target.var[hvg_key] = hvg_mask

    # Copy useful HVG statistics if present.
    for col in [
        "highly_variable_rank",
        "means",
        "variances",
        "variances_norm",
        "dispersions",
        "dispersions_norm",
    ]:
        if col in tmp.var:
            target.var[col] = tmp.var[col].values

    target.uns.setdefault("preprocessing", {})
    target.uns["preprocessing"]["hvg"] = {
        "n_top_genes": int(n_top_genes),
        "n_selected": int(hvg_mask.sum()),
        "counts_layer": counts_layer,
        "hvg_key": hvg_key,
        "flavor": flavor,
        "batch_key": batch_key,
    }

    if int(hvg_mask.sum()) == 0:
        raise ValueError("No HVGs were selected.")
    if int(hvg_mask.sum()) < min(n_top_genes, target.n_vars):
        warnings.warn(
            f"Selected {int(hvg_mask.sum())} HVGs, fewer than requested {n_top_genes}.",
            RuntimeWarning,
        )

    if subset:
        return target[:, hvg_mask].copy()

    return target


def get_hvg_mask(
    adata: AnnData,
    hvg_key: str = "highly_variable",
    require: bool = True,
) -> np.ndarray:
    """
    Return the HVG mask from adata.var.

    Parameters
    ----------
    require
        If True, raise an error when hvg_key is missing.
        If False, return an all-True mask.
    """
    if hvg_key not in adata.var:
        if require:
            raise KeyError(
                f"adata.var['{hvg_key}'] is missing. Run select_hvg() first."
            )
        return np.ones(adata.n_vars, dtype=bool)

    mask = np.asarray(adata.var[hvg_key]).astype(bool)
    if mask.shape[0] != adata.n_vars:
        raise ValueError(f"HVG mask length {mask.shape[0]} != adata.n_vars {adata.n_vars}.")
    if mask.sum() == 0:
        raise ValueError(f"adata.var['{hvg_key}'] contains zero selected genes.")
    return mask


def subset_to_hvg(
    adata: AnnData,
    hvg_key: str = "highly_variable",
    copy: bool = True,
) -> AnnData:
    """
    Subset AnnData to highly variable genes.

    This is useful when creating method-specific input files such as .npy or .csv.
    """
    mask = get_hvg_mask(adata, hvg_key=hvg_key, require=True)
    out = adata[:, mask]
    return out.copy() if copy else out


def summarize_hvg(
    adata: AnnData,
    hvg_key: str = "highly_variable",
) -> dict:
    """Return a small summary of HVG selection."""
    mask = get_hvg_mask(adata, hvg_key=hvg_key, require=True)
    return {
        "hvg_key": hvg_key,
        "n_genes_total": int(adata.n_vars),
        "n_hvg": int(mask.sum()),
        "hvg_fraction": float(mask.mean()),
    }
