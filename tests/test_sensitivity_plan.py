"""Regression checks for the prespecified OFAT experiment expansion."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.sensitivity import (
    expand_sensitivity_plan,
    load_sensitivity_plan,
    validate_sensitivity_plan,
)


def main() -> int:
    plan_path = PROJECT_ROOT / "configs" / "hyperparameter_sensitivity.example.json"
    plan, resolved_path = load_sensitivity_plan(plan_path)
    runs = expand_sensitivity_plan(plan, resolved_path.parent, input_dir="/data")
    assert len(runs) == 230
    assert {run.dataset_id for run in runs} == {
        "DE_0.1",
        "DE_0.01",
        "Dropout_0.8",
        "Cell_types_23",
        "Zeisel",
    }
    assert all(run.dimension == 128 for run in runs if run.method == "scgnn")
    assert all(run.dimension == 2 for run in runs if run.method == "phate")
    assert {run.dimension for run in runs if run.method == "umap"} == {2, 20}

    first_dataset = [run for run in runs if run.dataset_id == "DE_0.1"]
    assert len(first_dataset) == 46
    reference_ids = [run.config_id for run in first_dataset if run.is_reference]
    assert len(reference_ids) == 10

    umap_neighbors = next(
        run
        for run in first_dataset
        if run.config_id == "umap_20D_n_neighbors_5"
    )
    assert umap_neighbors.parameter_values == {"n_neighbors": 5, "min_dist": 0.1}
    invalid = {
        "datasets": [{"id": "d", "file": "d.h5ad"}],
        "experiments": [
            {
                "method": "phate",
                "dimensions": [20],
                "parameters": [
                    {"name": "knn", "levels": [5, 36, 50], "reference": 36}
                ],
            }
        ],
    }
    try:
        validate_sensitivity_plan(invalid)
    except ValueError as exc:
        assert "separate analysis" in str(exc)
    else:
        raise AssertionError("PHATE 20D was accepted into the 2D sensitivity study.")
    print("PASS: sensitivity plan expands to 46 OFAT configurations per dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
