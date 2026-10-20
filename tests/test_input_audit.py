"""Tests for strict input auditing before preprocessing."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECK_DATA_PATH = PROJECT_ROOT / "preprocessing" / "check_data.py"


def _load_check_data_module():
    fake_anndata = False
    fake_scipy = False
    if "anndata" not in sys.modules:
        module = ModuleType("anndata")
        module.AnnData = object
        sys.modules["anndata"] = module
        fake_anndata = True
    try:
        import scipy  # noqa: F401
    except ModuleNotFoundError:
        scipy_module = ModuleType("scipy")
        sparse_module = ModuleType("scipy.sparse")
        sparse_module.spmatrix = object
        sparse_module.issparse = lambda value: False
        scipy_module.sparse = sparse_module
        sys.modules["scipy"] = scipy_module
        sys.modules["scipy.sparse"] = sparse_module
        fake_scipy = True
    try:
        spec = importlib.util.spec_from_file_location("scdrbench_check_data_test", CHECK_DATA_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load {CHECK_DATA_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if fake_anndata:
            del sys.modules["anndata"]
        if fake_scipy:
            del sys.modules["scipy.sparse"]
            del sys.modules["scipy"]


CHECK_DATA = _load_check_data_module()


def _adata_like(X):
    X = np.asarray(X, dtype=float)
    n_obs, n_vars = X.shape
    return SimpleNamespace(
        X=X,
        n_obs=n_obs,
        n_vars=n_vars,
        layers={},
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(n_vars)]),
        obs_names=pd.Index([f"cell_{i}" for i in range(n_obs)]),
        var_names=pd.Index([f"gene_{i}" for i in range(n_vars)]),
    )


class StrictInputAuditTests(unittest.TestCase):
    def test_integer_x_is_valid_counts_source_before_preprocessing(self):
        adata = _adata_like([[0, 1, 2], [3, 0, 4]])
        result = CHECK_DATA.check_required_structure(
            adata,
            required_layers=(),
            optional_layers=(),
            counts_source_layer="X",
            warn_missing_hvg=False,
            strict=True,
        )
        self.assertTrue(result.passed)
        self.assertEqual("X", result.summary["counts_audit_source"])
        self.assertTrue(result.summary["counts_like"])

    def test_normalized_x_is_rejected_as_counts_source(self):
        adata = _adata_like([[0.0, 0.25], [1.5, 2.0]])
        result = CHECK_DATA.check_required_structure(
            adata,
            required_layers=(),
            optional_layers=(),
            counts_source_layer="X",
            warn_missing_hvg=False,
            strict=True,
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("does not look integer-like" in error for error in result.errors))

    def test_missing_required_counts_layer_is_rejected(self):
        adata = _adata_like([[0, 1], [2, 3]])
        result = CHECK_DATA.check_required_structure(
            adata,
            required_layers=("counts",),
            optional_layers=(),
            warn_missing_hvg=False,
            strict=True,
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("Required layer" in error for error in result.errors))

    def test_existing_optional_layer_is_checked_without_being_required(self):
        adata = _adata_like([[0, 1], [2, 3]])
        adata.layers["log1p"] = np.array([[0.0, np.nan], [1.0, 2.0]])
        result = CHECK_DATA.check_required_structure(
            adata,
            required_layers=(),
            optional_layers=("log1p",),
            counts_source_layer="X",
            warn_missing_hvg=False,
            strict=True,
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("contains NaN or Inf" in error for error in result.errors))


if __name__ == "__main__":
    unittest.main()
