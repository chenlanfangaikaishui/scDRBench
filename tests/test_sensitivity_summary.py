"""Regression checks for reference-relative metric aggregation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.sensitivity import (
    add_reference_deltas,
    summarize_sensitivity,
    summarize_sensitivity_by_metric,
    summarize_sensitivity_overall,
    save_sensitivity_summary,
)


def main() -> int:
    records = []
    for metric, reference, changed in (
        ("ARI", 0.50, 0.60),
        ("silhouette", -0.20, 0.20),
        ("trustworthiness", 0.80, 0.75),
        ("continuity", 0.70, 0.72),
        ("pairwise_distance_spearman", 0.60, 0.61),
        ("EMD", 0.30, 0.20),
    ):
        common = {
            "dataset_id": "d1",
            "condition": "reference",
            "method": "umap",
            "dimension": 20,
            "metric": metric,
        }
        records.append(
            {
                **common,
                "value": reference,
                "is_reference": True,
                "varied_parameter": "reference",
                "varied_value": "reference",
            }
        )
        records.append(
            {
                **common,
                "value": changed,
                "is_reference": False,
                "varied_parameter": "n_neighbors",
                "varied_value": 5,
            }
        )
    deltas = add_reference_deltas(pd.DataFrame(records))
    emd = deltas.loc[(deltas["metric"] == "EMD") & (~deltas["is_reference"])].iloc[0]
    assert abs(emd["oriented_delta"] - 0.10) < 1e-12
    silhouette = deltas.loc[
        (deltas["metric"] == "silhouette") & (~deltas["is_reference"])
    ].iloc[0]
    assert abs(silhouette["absolute_delta"] - 0.40) < 1e-12
    assert abs(silhouette["analysis_absolute_delta"] - 0.20) < 1e-12
    summary = summarize_sensitivity(deltas)
    assert summary.shape[0] == 1
    assert int(summary.iloc[0]["n_metric_level_observations"]) == 5
    assert int(summary.iloc[0]["n_total_levels"]) == 2
    assert summarize_sensitivity_by_metric(deltas).shape[0] == 5
    assert summarize_sensitivity_overall(deltas).shape[0] == 1

    with tempfile.TemporaryDirectory(prefix="scdrbench_sensitivity_summary_") as tmp:
        root = Path(tmp)
        for config_id, is_reference, value, varied_parameter, varied_value in (
            ("umap_20D_reference", True, 0.5, "reference", "reference"),
            ("umap_20D_n_neighbors_5", False, 0.6, "n_neighbors", 5),
        ):
            run_dir = root / "d1" / config_id
            run_dir.mkdir(parents=True)
            metadata = {
                "dataset_id": "d1",
                "condition": "reference",
                "method": "umap",
                "dimension": 20,
                "config_id": config_id,
                "is_reference": is_reference,
                "varied_parameter": varied_parameter,
                "varied_value": varied_value,
                "parameter_values": {"n_neighbors": 15 if is_reference else 5},
                "metrics_requested": ["ARI", "silhouette"],
            }
            (run_dir / "experiment_config.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            (run_dir / "run_status.json").write_text(
                json.dumps({"status": "success"}), encoding="utf-8"
            )
            pd.DataFrame(
                [
                    {"metric": "ARI", "value": value},
                    {"metric": "silhouette", "value": value - 0.2},
                ]
            ).to_csv(run_dir / "d1_metrics.csv", index=False)
        paths = save_sensitivity_summary(root)
        saved = pd.read_csv(paths["metrics"])
        assert saved.shape[0] == 4
        assert saved["metrics_requested"].str.startswith("[").all()
        assert paths["overall_summary"].is_file()
        assert pd.read_csv(paths["metric_errors"]).empty
    print("PASS: reference deltas, metric direction, and silhouette scaling are correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
