"""Regression checks for scientific-parameter whitelisting."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.method_params import validate_method_params


def main() -> int:
    value = validate_method_params(
        {"localmap": {"n_neighbors": 10, "low_dist_thres": 5}},
        methods=["localpacmap"],
    )
    assert value == {"localpacmap": {"n_neighbors": 10, "low_dist_thres": 5}}

    for invalid in (
        {"umap": {"n_components": 20}},
        {"umap": {"n_neighbors": 0}},
        {"scvi": {"dropout_rate": 1.0}},
        {"scgnn": {"latent_dim": 20}},
        {"tsne": {"not_a_parameter": 1}},
    ):
        try:
            validate_method_params(invalid, methods=list(invalid))
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid parameters were accepted: {invalid}")
    print("PASS: parameter whitelist protects dimensions and benchmark controls.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
