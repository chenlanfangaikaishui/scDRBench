"""Small end-to-end regression test for the stable in-process pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from anndata import AnnData, read_h5ad
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.run_benchmark import run_benchmark


def main() -> int:
    rng = np.random.default_rng(2025)
    counts = rng.poisson(lam=2.0, size=(48, 36)).astype(np.float32)
    labels = np.repeat(["A", "B", "C"], 16)
    counts[labels == "B", :8] += 3
    counts[labels == "C", 8:16] += 3

    adata = AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame({"label": labels}, index=[f"cell_{i}" for i in range(48)]),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(36)]),
    )

    with tempfile.TemporaryDirectory(prefix="scdrbench_smoke_") as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "synthetic.h5ad"
        output_dir = tmp_path / "output"
        adata.write_h5ad(input_path)
        outputs = run_benchmark(
            input_h5ad=str(input_path),
            output_dir=str(output_dir),
            methods=["pca"],
            dimensions=None,
            label_key="label",
            data_type="simulation",
            n_hvg=20,
            metrics=["ARI", "silhouette"],
            metric_sample_n=24,
            seed=2025,
            create_counts_if_missing=True,
        )
        expected = [
            outputs.h5ad_path,
            outputs.metrics_path,
            outputs.params_path,
            outputs.method_resources_path,
        ]
        missing = [path for path in expected if not Path(path).is_file()]
        if missing:
            raise AssertionError(f"Smoke test outputs are missing: {missing}")

        completed = read_h5ad(outputs.h5ad_path)
        if "X_pca_19D" not in completed.obsm:
            raise AssertionError(
                "Empty dimensions did not use the small-data Scanpy-style PCA default (19D)."
            )
        if "scaled" in completed.layers:
            raise AssertionError("The benchmark should not create a full scaled layer by default.")
        if not sparse.issparse(completed.layers["counts"]) or not sparse.issparse(completed.layers["log1p"]):
            raise AssertionError("counts and log1p must remain sparse.")
        audit = completed.uns.get("scdrbench", {}).get("input_audit", {})
        if not audit.get("passed", False):
            raise AssertionError("Strict pre-preprocessing input audit was not saved as passed.")

        params = pd.read_csv(outputs.params_path)
        if "input_audit_passed" not in params or not bool(params.loc[0, "input_audit_passed"]):
            raise AssertionError("Method parameter CSV is missing the input-audit summary.")

        resources = pd.read_csv(outputs.method_resources_path, sep="\t")
        if resources.shape[0] != 1:
            raise AssertionError("Expected one method-stage resource row for the PCA smoke test.")
        if resources.loc[0, "method"] != "pca" or resources.loc[0, "status"] != "success":
            raise AssertionError("Method-stage resource log did not record the successful PCA run.")

        metrics = pd.read_csv(outputs.metrics_path)
        silhouette = metrics.loc[metrics["metric"] == "silhouette"]
        if silhouette.empty or int(silhouette.iloc[0]["n_cells_used"]) != 24:
            raise AssertionError("Silhouette did not use the fixed metric sample.")

    print("PASS: method-default PCA preprocessing/benchmark/metric pipeline completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
