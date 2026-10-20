"""Validation and loading of method-specific benchmark parameters.

The normal benchmark keeps using the adapters' existing defaults.  This
module is used only when a caller explicitly supplies ``method_params`` (for
example from ``--method-params-file`` or the sensitivity runner).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


METHOD_ALIASES = {
    "localmap": "localpacmap",
    "linearscvi": "ldvae",
}


# Keep this deliberately small.  It prevents a misspelled parameter from
# being silently swallowed by adapters that accept **kwargs and prevents an
# experiment plan from overriding paths or benchmark-wide controls.
ALLOWED_METHOD_PARAMS = {
    "tsne": {"perplexity"},
    "umap": {"n_neighbors", "min_dist"},
    "phate": {"knn", "decay"},
    "pacmap": {"n_neighbors", "fp_ratio"},
    "localpacmap": {"n_neighbors", "low_dist_thres"},
    "scvi": {"n_layers", "dropout_rate"},
    "ldvae": {"lr", "max_epochs"},
    "cellvgae": {"k", "epochs"},
    # Preserve historical studies; regu_epochs directly controls AE training
    # for the native 128D representation used with quickmode.
    "scgnn": {"em_iteration", "k", "regu_epochs"},
}


RESERVED_METHOD_PARAMS = {
    "n_components",
    "n_latent",
    "latent_dim",
    "obsm_key",
    "output_dir",
    "input_h5ad_path",
    "python_executable",
    "scgnn_dir",
    "hvg_key",
    "hvg_only",
    "seed",
}


def _numeric(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}.")
    return float(value)


def _positive(value: Any, name: str) -> None:
    if _numeric(value, name) <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value!r}.")


def _positive_integer(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _validate_parameter_values(method: str, params: Mapping[str, Any]) -> None:
    """Validate ranges early so invalid plans fail before expensive runs."""
    for name, value in params.items():
        qualified = f"{method}.{name}"
        if name in {"perplexity", "decay", "fp_ratio", "lr", "low_dist_thres"}:
            _positive(value, qualified)
        elif name in {
            "n_neighbors",
            "knn",
            "n_layers",
            "max_epochs",
            "k",
            "epochs",
            "em_iteration",
            "regu_epochs",
        }:
            _positive_integer(value, qualified)
        elif name == "min_dist":
            if _numeric(value, qualified) < 0:
                raise ValueError(f"{qualified} must be non-negative, got {value!r}.")
        elif name == "dropout_rate":
            number = _numeric(value, qualified)
            if not 0 <= number < 1:
                raise ValueError(f"{qualified} must be in [0, 1), got {value!r}.")


def canonical_method_name(method: str) -> str:
    """Return the canonical adapter name used by the parameter registry."""
    name = str(method).strip().lower()
    return METHOD_ALIASES.get(name, name)


def load_method_params(path: Optional[str]) -> dict[str, dict[str, Any]]:
    """Load a method-parameter JSON mapping, returning an empty mapping for None."""
    if path is None:
        return {}
    parameter_path = Path(path).expanduser()
    if not parameter_path.exists():
        raise FileNotFoundError(f"Method-parameter file does not exist: {parameter_path}")
    with parameter_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("Method-parameter JSON must contain one top-level object.")
    return value


def validate_method_params(
    method_params: Optional[Mapping[str, Mapping[str, Any]]],
    methods: Optional[Sequence[str]] = None,
) -> dict[str, dict[str, Any]]:
    """Validate, canonicalize, and copy explicit method parameters."""
    selected = None
    if methods is not None:
        selected = {canonical_method_name(method) for method in methods}

    normalized: dict[str, dict[str, Any]] = {}
    for raw_method, raw_params in dict(method_params or {}).items():
        method = canonical_method_name(raw_method)
        if method not in ALLOWED_METHOD_PARAMS:
            raise ValueError(
                f"Method '{raw_method}' has no sensitivity-parameter registry entry. "
                f"Allowed methods: {sorted(ALLOWED_METHOD_PARAMS)}"
            )
        if selected is not None and method not in selected:
            raise ValueError(
                f"Parameters were supplied for '{raw_method}', but that method is not selected."
            )
        if not isinstance(raw_params, Mapping):
            raise ValueError(f"Parameters for '{raw_method}' must be a JSON object.")

        params = dict(raw_params)
        reserved = sorted(set(params) & RESERVED_METHOD_PARAMS)
        if reserved:
            raise ValueError(
                f"Parameters for '{raw_method}' attempt to override benchmark controls: {reserved}"
            )
        unknown = sorted(set(params) - ALLOWED_METHOD_PARAMS[method])
        if unknown:
            raise ValueError(
                f"Unsupported sensitivity parameters for '{raw_method}': {unknown}. "
                f"Allowed: {sorted(ALLOWED_METHOD_PARAMS[method])}"
            )
        _validate_parameter_values(method, params)
        normalized[method] = params
    return normalized
