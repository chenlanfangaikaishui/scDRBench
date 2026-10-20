"""Output-dimension policy shared by the CLI and benchmark runner."""

from __future__ import annotations

from typing import Any, Optional, Sequence


# These values are used only when the caller leaves ``dimensions`` empty.
# PCA follows the Scanpy single-cell convention (50 PCs); for small data,
# ``default_dimension`` reduces this to min(n_obs, n_features) - 1.
DEFAULT_METHOD_DIMENSIONS = {
    "pca": 50,
    "tsne": 2,
    "phate": 2,
    "umap": 2,
    "pacmap": 2,
    "localpacmap": 2,
    "localmap": 2,
    "scvi": 10,
    "ldvae": 10,
    "linearscvi": 10,
    "cellvgae": 50,
    "scgnn": 128,
    # DCA is retained for backwards compatibility with this repository's
    # PCA-based DCA adapter, although it is not part of the ten-method panel.
    "dca": 2,
}


def phate_n_pca_for_mode(mode: str) -> Optional[int]:
    """Return the task-specific PHATE preprocessing policy."""
    if mode == "benchmark":
        return None
    if mode == "tool":
        return 100
    raise ValueError("mode must be either 'benchmark' or 'tool'.")


def validate_embedding_dimension(
    method: str,
    actual_dimension: int,
    expected_dimension: int,
) -> None:
    """Reject an embedding whose actual width differs from the requested width."""
    actual_dimension = int(actual_dimension)
    expected_dimension = int(expected_dimension)
    if actual_dimension != expected_dimension:
        raise ValueError(
            f"{method} returned {actual_dimension} dimensions, "
            f"but {expected_dimension} dimensions were requested."
        )


def normalize_dimensions(
    dimensions: Optional[Sequence[int]],
) -> Optional[tuple[int, ...]]:
    """Return positive, de-duplicated dimensions or None for method defaults."""
    if dimensions is None:
        return None

    normalized = []
    for value in dimensions:
        if isinstance(value, str) and not value.strip():
            continue
        dim = int(value)
        if dim <= 0:
            raise ValueError("All output dimensions must be positive integers.")
        if dim not in normalized:
            normalized.append(dim)
    return tuple(normalized) or None


def default_dimension(
    method: str,
    adata: Optional[Any] = None,
    hvg_key: str = "highly_variable",
) -> int:
    """Resolve one method's default output dimension."""
    method = method.lower()
    if method not in DEFAULT_METHOD_DIMENSIONS:
        raise ValueError(f"Unknown method: {method}")

    if method == "pca" and adata is not None:
        n_features = adata.n_vars
        if hvg_key in adata.var:
            n_hvg = int(adata.var[hvg_key].fillna(False).astype(bool).sum())
            if n_hvg > 0:
                n_features = n_hvg
        min_dim = min(int(adata.n_obs), int(n_features))
        if min_dim <= 1:
            raise ValueError("PCA requires at least two cells and two selected features.")
        return 50 if min_dim > 50 else min_dim - 1

    return DEFAULT_METHOD_DIMENSIONS[method]


def resolve_method_dimensions(
    methods: Sequence[str],
    dimensions: Optional[Sequence[int]] = None,
    adata: Optional[Any] = None,
    hvg_key: str = "highly_variable",
) -> dict[str, tuple[int, ...]]:
    """
    Resolve output dimensions for every selected method.

    An explicit non-empty dimensions list is applied to every method, matching
    the historical benchmark behavior. None or an empty list selects each
    method's own default output dimension.
    """
    methods = [method.lower() for method in methods]
    explicit_dimensions = normalize_dimensions(dimensions)
    if explicit_dimensions is not None:
        return {method: explicit_dimensions for method in methods}
    return {
        method: (default_dimension(method, adata=adata, hvg_key=hvg_key),)
        for method in methods
    }


def validate_method_dimension(method: str, dimension: int) -> None:
    """Reject dimensions that the unmodified official method cannot produce."""
    if method.lower() == "scgnn" and int(dimension) != 128:
        raise ValueError(
            "The official scGNN AE path has a fixed 128D embedding. "
            "Use dimensions=None/[] or explicitly request 128; scDRBench "
            "does not modify scGNN source code or post-process its embedding."
        )
