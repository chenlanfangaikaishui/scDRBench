"""Run a controlled OFAT hyperparameter-sensitivity study for scDRBench."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from benchmark.sensitivity import (
    SensitivityRun,
    expand_sensitivity_plan,
    load_sensitivity_plan,
    save_sensitivity_summary,
    write_run_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_STUDY_METRICS = [
    "pairwise_distance_spearman",
    "EMD",
    "ARI",
    "silhouette",
    "trustworthiness_continuity",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run reference-controlled, one-factor-at-a-time hyperparameter "
            "sensitivity experiments."
        )
    )
    parser.add_argument("--config", required=True, help="Sensitivity-plan JSON file.")
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Optional base directory for relative dataset file names in the plan.",
    )
    parser.add_argument("--output-root", required=True, help="Study output root.")
    parser.add_argument(
        "--external-config",
        default=None,
        help="External-tools JSON used by scVI, LDVAE, CellVGAE, and scGNN.",
    )
    parser.add_argument(
        "--mode",
        choices=["benchmark", "tool"],
        default=None,
        help="Override study.mode from the plan.",
    )
    parser.add_argument(
        "--compute-mode",
        choices=["cpu", "auto"],
        default=None,
        help="Override study.compute_mode from the plan.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip configurations already marked successful with a metrics CSV.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and write the manifest without starting any method.",
    )
    parser.add_argument(
        "--save-h5ad",
        action="store_true",
        help=(
            "Also save a completed h5ad for every configuration. Off by default "
            "because sensitivity studies create many large files."
        ),
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failed configuration instead of recording and continuing.",
    )
    parser.add_argument(
        "--only-methods",
        default=None,
        help="Optional space/comma-separated subset, e.g. 'umap scvi'.",
    )
    parser.add_argument(
        "--only-datasets",
        default=None,
        help="Optional space/comma-separated dataset-id subset.",
    )
    return parser


def _split(value: str | None) -> set[str] | None:
    if value is None:
        return None
    values = {item.strip().lower() for item in value.replace(",", " ").split() if item.strip()}
    return values or None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _csv_data_row_count(path: Path) -> int:
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _run_dir(output_root: Path, run: SensitivityRun) -> Path:
    return output_root / run.dataset_id / run.method / f"{run.dimension}D" / run.config_id


RESUME_MATCH_KEYS = {
    "dataset_id",
    "input_file",
    "input_size_bytes",
    "input_mtime_ns",
    "label_key",
    "batch_key",
    "data_type",
    "method",
    "dimension",
    "config_id",
    "is_reference",
    "varied_parameter",
    "varied_value",
    "parameter_values",
    "seed",
    "hvg",
    "metric_sample",
    "metrics_requested",
    "mode",
    "compute_mode",
    "create_counts_if_missing",
    "save_h5ad",
    "external_config_path",
    "external_config_sha256",
    "cellvgae_execution_sha256",
}


def _is_completed(run_dir: Path, expected_metadata: dict[str, Any]) -> bool:
    status_path = run_dir / "run_status.json"
    config_path = run_dir / "experiment_config.json"
    metrics_files = list(run_dir.glob("*_metrics.csv"))
    if not status_path.is_file() or not config_path.is_file() or not metrics_files:
        return False
    try:
        if _load_json(status_path).get("status") != "success":
            return False
        previous_metadata = _load_json(config_path)
        return all(
            previous_metadata.get(key) == expected_metadata.get(key)
            for key in RESUME_MATCH_KEYS
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _study_value(study: dict[str, Any], name: str, default: Any) -> Any:
    value = study.get(name, default)
    return default if value is None else value


def _build_command(
    run: SensitivityRun,
    run_dir: Path,
    params_path: Path,
    study: dict[str, Any],
    mode: str,
    compute_mode: str,
    external_config: str | None,
    save_h5ad: bool,
) -> list[str]:
    metrics = _study_value(
        study,
        "metrics",
        DEFAULT_STUDY_METRICS,
    )
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("study.metrics must be a non-empty JSON list.")
    command = [
        sys.executable,
        str(PROJECT_ROOT / "cli.py"),
        "run",
        "--input",
        run.input_file,
        "--output",
        str(run_dir),
        "--methods",
        run.method,
        "--dims",
        str(run.dimension),
        "--hvg",
        str(int(_study_value(study, "hvg", 2000))),
        "--mode",
        mode,
        "--compute-mode",
        compute_mode,
        "--metrics",
        " ".join(str(metric) for metric in metrics),
        "--seed",
        str(int(_study_value(study, "seed", 2025))),
        "--metric-sample",
        str(int(_study_value(study, "metric_sample", 1000))),
        "--method-params-file",
        str(params_path),
    ]
    if run.label_key:
        command.extend(["--label-key", run.label_key])
    if run.data_type:
        command.extend(["--data-type", run.data_type])
    if run.batch_key:
        command.extend(["--batch-key", run.batch_key])
    if bool(_study_value(study, "create_counts_if_missing", False)):
        command.append("--create-counts-if-missing")
    if external_config:
        command.extend(["--external-config", external_config])
    if not save_h5ad:
        command.append("--no-save-h5ad")
    return command


def _run_metadata(
    run: SensitivityRun,
    plan_path: Path,
    study: dict[str, Any],
    mode: str,
    compute_mode: str,
    save_h5ad: bool,
    external_config: str | None,
    external_config_sha256: str | None,
) -> dict[str, Any]:
    value = run.to_dict()
    input_stat = Path(run.input_file).stat()
    value["input_size_bytes"] = int(input_stat.st_size)
    value["input_mtime_ns"] = int(input_stat.st_mtime_ns)
    value["plan_file"] = str(plan_path)
    value["study_design"] = "one_factor_at_a_time"
    value["fixed_seed_across_configurations"] = True
    value["seed"] = int(_study_value(study, "seed", 2025))
    value["hvg"] = int(_study_value(study, "hvg", 2000))
    value["metric_sample"] = int(_study_value(study, "metric_sample", 1000))
    value["metrics_requested"] = list(
        _study_value(study, "metrics", DEFAULT_STUDY_METRICS)
    )
    value["mode"] = mode
    value["compute_mode"] = compute_mode
    value["create_counts_if_missing"] = bool(
        _study_value(study, "create_counts_if_missing", False)
    )
    value["save_h5ad"] = bool(save_h5ad)
    value["external_config_path"] = external_config
    value["external_config_sha256"] = external_config_sha256
    if run.method.lower() == "cellvgae":
        # Old successful runs used a different graph implementation. Do not
        # silently reuse them when --resume is requested after this correction.
        digest = hashlib.sha256()
        for filename in ("cellvgae.py", "_run_cellvgae_seeded.py", "_cellvgae_graph_fix.py"):
            path = PROJECT_ROOT / "methods" / filename
            digest.update(filename.encode("utf-8"))
            digest.update(path.read_bytes())
        value["cellvgae_execution_sha256"] = digest.hexdigest()
    return value


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan, plan_path = load_sensitivity_plan(args.config)
    runs = expand_sensitivity_plan(plan, plan_path.parent, input_dir=args.input_dir)
    selected_methods = _split(args.only_methods)
    selected_datasets = _split(args.only_datasets)
    if selected_methods is not None:
        runs = [run for run in runs if run.method.lower() in selected_methods]
    if selected_datasets is not None:
        runs = [run for run in runs if run.dataset_id.lower() in selected_datasets]
    if not runs:
        raise ValueError("The requested method/dataset filters selected zero configurations.")

    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    write_run_manifest(runs, output_root / "sensitivity_run_manifest.csv")
    _write_json(output_root / "sensitivity_plan_resolved.json", plan)

    missing_inputs = sorted({run.input_file for run in runs if not Path(run.input_file).is_file()})
    if missing_inputs:
        preview = "\n".join(f"  - {path}" for path in missing_inputs[:10])
        raise FileNotFoundError(
            "Dataset files are missing. Correct --input-dir or the plan's file fields:\n"
            f"{preview}"
        )

    study = dict(plan.get("study", {}))
    mode = args.mode or str(_study_value(study, "mode", "benchmark"))
    compute_mode = args.compute_mode or str(_study_value(study, "compute_mode", "auto"))
    external_config = args.external_config
    external_config_sha256 = None
    if external_config is not None:
        external_config = str(Path(external_config).expanduser().resolve())
        if not Path(external_config).is_file():
            raise FileNotFoundError(f"External-tools config does not exist: {external_config}")
        external_config_sha256 = hashlib.sha256(Path(external_config).read_bytes()).hexdigest()

    print(f"Validated configurations: {len(runs)}")
    print(f"Study mode: {mode}; compute mode: {compute_mode}")
    print(f"Manifest: {output_root / 'sensitivity_run_manifest.csv'}")
    if args.dry_run:
        print("Dry run completed; no dimensionality-reduction method was started.")
        return 0

    failures = 0
    skipped = 0
    for index, run in enumerate(runs, start=1):
        run_dir = _run_dir(output_root, run)
        metadata = _run_metadata(
            run,
            plan_path,
            study,
            mode,
            compute_mode,
            args.save_h5ad,
            external_config,
            external_config_sha256,
        )
        if args.resume and _is_completed(run_dir, metadata):
            skipped += 1
            print(f"[{index}/{len(runs)}] SKIP {run.dataset_id} {run.config_id}")
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "experiment_config.json"
        params_path = run_dir / "method_params.json"
        status_path = run_dir / "run_status.json"
        log_path = run_dir / "run.log"
        _write_json(config_path, metadata)
        _write_json(params_path, {run.method: run.parameter_values})
        command = _build_command(
            run,
            run_dir,
            params_path,
            study,
            mode,
            compute_mode,
            external_config,
            args.save_h5ad,
        )
        _write_json(run_dir / "command.json", command)

        start_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        start = time.perf_counter()
        print(f"[{index}/{len(runs)}] RUN  {run.dataset_id} {run.config_id}")
        with log_path.open("w", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed = time.perf_counter() - start
        status = "success" if completed.returncode == 0 else "failed"
        _write_json(
            status_path,
            {
                "status": status,
                "return_code": int(completed.returncode),
                "start_time": start_iso,
                "end_time": datetime.now().astimezone().isoformat(timespec="seconds"),
                "end_to_end_elapsed_sec": round(elapsed, 6),
                "log_file": str(log_path),
            },
        )
        print(f"[{index}/{len(runs)}] {status.upper()} ({elapsed:.1f}s)")
        if completed.returncode != 0:
            failures += 1
            if args.stop_on_error:
                break

    paths = save_sensitivity_summary(output_root)
    metric_errors = _csv_data_row_count(paths["metric_errors"])
    print(f"Completed summary: {paths['summary']}")
    print(
        f"Failures: {failures}; metric errors: {metric_errors}; "
        f"skipped successful runs: {skipped}"
    )
    return 1 if failures or metric_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
