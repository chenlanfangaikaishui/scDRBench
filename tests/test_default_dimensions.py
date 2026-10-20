"""Regression tests for method-specific default output dimensions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cli import _split_ints, build_parser
from dimension_policy import (
    phate_n_pca_for_mode,
    resolve_method_dimensions,
    validate_embedding_dimension,
    validate_method_dimension,
)


class DefaultDimensionTests(unittest.TestCase):
    def test_cli_omitted_or_empty_dims_select_method_defaults(self):
        args = build_parser().parse_args(
            ["run", "--input", "input.h5ad", "--output", "results"]
        )
        self.assertIsNone(args.dims)
        self.assertIsNone(_split_ints(None))
        self.assertIsNone(_split_ints(""))
        self.assertIsNone(_split_ints(" , "))
        self.assertEqual([20, 32, 50], _split_ints("20, 32 50"))

    def test_method_default_dimension_map(self):
        methods = [
            "pca",
            "tsne",
            "umap",
            "phate",
            "pacmap",
            "localmap",
            "scvi",
            "ldvae",
            "cellvgae",
            "scgnn",
        ]
        resolved = resolve_method_dimensions(methods, dimensions=None)
        self.assertEqual(
            {
                "pca": (50,),
                "tsne": (2,),
                "umap": (2,),
                "phate": (2,),
                "pacmap": (2,),
                "localmap": (2,),
                "scvi": (10,),
                "ldvae": (10,),
                "cellvgae": (50,),
                "scgnn": (128,),
            },
            resolved,
        )

    def test_explicit_dimensions_still_apply_to_every_method(self):
        resolved = resolve_method_dimensions(
            ["pca", "umap", "scvi"],
            dimensions=[20, 32, 20],
        )
        self.assertEqual(
            {"pca": (20, 32), "umap": (20, 32), "scvi": (20, 32)},
            resolved,
        )

    def test_small_data_pca_default_matches_scanpy_guard(self):
        adata = SimpleNamespace(
            n_obs=48,
            n_vars=36,
            var=pd.DataFrame({"highly_variable": [True] * 36}),
        )
        self.assertEqual(
            {"pca": (35,)},
            resolve_method_dimensions(["pca"], dimensions=[], adata=adata),
        )

    def test_non_positive_dimension_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integers"):
            resolve_method_dimensions(["umap"], dimensions=[0])

    def test_scgnn_cannot_be_mislabeled_as_20d(self):
        with self.assertRaisesRegex(ValueError, "fixed 128D"):
            validate_method_dimension("scgnn", 20)

    def test_phate_n_pca_depends_on_mode(self):
        self.assertIsNone(phate_n_pca_for_mode("benchmark"))
        self.assertEqual(100, phate_n_pca_for_mode("tool"))
        with self.assertRaisesRegex(ValueError, "benchmark.*tool"):
            phate_n_pca_for_mode("unknown")

    def test_embedding_dimension_mismatch_is_rejected(self):
        validate_embedding_dimension("CellVGAE", 20, 20)
        with self.assertRaisesRegex(ValueError, "returned 50 dimensions"):
            validate_embedding_dimension("CellVGAE", 50, 20)


if __name__ == "__main__":
    unittest.main()
