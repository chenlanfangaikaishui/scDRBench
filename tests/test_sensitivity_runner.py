"""Regression checks for runner controls and scientifically safe resume behavior."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.sensitivity import SensitivityRun
from run_hyperparameter_sensitivity import (
    _build_command,
    _is_completed,
    _run_metadata,
)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="scdrbench_sensitivity_runner_") as tmp:
        root = Path(tmp)
        input_path = root / "input.h5ad"
        input_path.write_bytes(b"fixture")
        run = SensitivityRun(
            dataset_id="d1",
            input_file=str(input_path),
            label_key="cell_type",
            batch_key=None,
            data_type="simulation",
            condition="reference",
            method="scgnn",
            dimension=128,
            config_id="scgnn_128D_reference",
            is_reference=True,
            varied_parameter="reference",
            varied_value="reference",
            parameter_values={"em_iteration": 2},
        )
        run_dir = root / "run"
        params_path = run_dir / "method_params.json"
        command = _build_command(
            run,
            run_dir,
            params_path,
            study={"seed": 2025, "hvg": 2000, "metric_sample": 1000},
            mode="benchmark",
            compute_mode="auto",
            external_config=None,
            save_h5ad=False,
        )
        assert command[command.index("--dims") + 1] == "128"
        assert "--no-save-h5ad" in command
        assert command[command.index("--label-key") + 1] == "cell_type"

        metadata = _run_metadata(
            run,
            PROJECT_ROOT / "config.json",
            {"seed": 2025, "hvg": 2000, "metric_sample": 1000},
            "benchmark",
            "auto",
            False,
            None,
            None,
        )
        run_dir.mkdir()
        (run_dir / "experiment_config.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        (run_dir / "run_status.json").write_text(
            json.dumps({"status": "success"}), encoding="utf-8"
        )
        (run_dir / "input_metrics.csv").write_text("metric,value\nARI,0.5\n", encoding="utf-8")
        assert _is_completed(run_dir, metadata)
        changed = dict(metadata)
        changed["seed"] = 2026
        assert not _is_completed(run_dir, changed)
        cell_run = replace(run, method="cellvgae", dimension=20,
                           config_id="cellvgae_reference", parameter_values={"k": 10})
        cell_metadata = _run_metadata(
            cell_run, PROJECT_ROOT / "config.json", {},
            "benchmark", "auto", False, None, None)
        assert cell_metadata["cellvgae_execution_sha256"]
        old_cell_metadata = dict(cell_metadata)
        old_cell_metadata.pop("cellvgae_execution_sha256")
        (run_dir / "experiment_config.json").write_text(json.dumps(old_cell_metadata))
        assert not _is_completed(run_dir, cell_metadata)
        (run_dir / "experiment_config.json").write_text(json.dumps(cell_metadata))
        assert _is_completed(run_dir, cell_metadata)
        changed_cell_metadata = dict(cell_metadata, cellvgae_execution_sha256="different-code")
        assert not _is_completed(run_dir, changed_cell_metadata)
    print("PASS: runner controls dimensions, disk use, and safe resume matching.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
