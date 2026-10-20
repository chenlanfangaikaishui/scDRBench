"""Planning and aggregation utilities for hyperparameter sensitivity studies.

The study design is one-factor-at-a-time (OFAT): for a method/dimension pair,
all parameters are held at their declared reference values while one parameter
is varied.  This keeps output dimension and the remaining settings controlled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional

import pandas as pd

from benchmark.method_params import canonical_method_name, validate_method_params
from dimension_policy import validate_method_dimension


CORE_SENSITIVITY_METRICS = (
    "pairwise_distance_spearman",
    "ARI",
    "silhouette",
    "trustworthiness",
    "continuity",
)

LOWER_IS_BETTER_METRICS = {"EMD"}

# Prespecified task/dimension pairs for this paper's hyperparameter study.
# Dimension sensitivity (20/32/50D) is a separate analysis and must not be
# introduced here because it would confound two experimental factors.
SENSITIVITY_ALLOWED_DIMENSIONS = {
    "tsne": {2},
    "umap": {2, 20},
    "phate": {2},
    "pacmap": {2},
    "localpacmap": {2},
    "scvi": {20},
    "ldvae": {20},
    "cellvgae": {20},
    "scgnn": {128},
}


def _expected_metric_names(requested: Iterable[str]) -> set[str]:
    expected: set[str] = set()
    for raw_name in requested:
        name = "pairwise_distance_spearman" if raw_name == "distance_correlation" else raw_name
        if name == "trustworthiness_continuity":
            expected.update({"trustworthiness", "continuity"})
        else:
            expected.add(name)
    return expected


@dataclass(frozen=True)
class SensitivityRun:
    """One executable dataset/method/dimension/parameter configuration."""

    dataset_id: str
    input_file: str
    label_key: Optional[str]
    batch_key: Optional[str]
    data_type: Optional[str]
    condition: str
    method: str
    dimension: int
    config_id: str
    is_reference: bool
    varied_parameter: str
    varied_value: Any
    parameter_values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_sensitivity_plan(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Read and validate a sensitivity-plan JSON file."""
    plan_path = Path(path).expanduser().resolve()
    if not plan_path.is_file():
        raise FileNotFoundError(f"Sensitivity plan does not exist: {plan_path}")
    with plan_path.open("r", encoding="utf-8") as handle:
        plan = json.load(handle)
    validate_sensitivity_plan(plan)
    return plan, plan_path


def _require_nonempty_string(value: Any, description: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{description} must be a non-empty string.")
    return value.strip()


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    return left == right


def validate_sensitivity_plan(plan: Mapping[str, Any]) -> None:
    """Reject incomplete, non-OFAT, or method-incompatible experiment plans."""
    if not isinstance(plan, Mapping):
        raise ValueError("Sensitivity plan must contain one top-level JSON object.")

    datasets = plan.get("datasets")
    experiments = plan.get("experiments")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Sensitivity plan requires a non-empty 'datasets' list.")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("Sensitivity plan requires a non-empty 'experiments' list.")

    dataset_ids: set[str] = set()
    for index, dataset in enumerate(datasets):
        if not isinstance(dataset, Mapping):
            raise ValueError(f"datasets[{index}] must be a JSON object.")
        dataset_id = _require_nonempty_string(dataset.get("id"), f"datasets[{index}].id")
        _require_nonempty_string(dataset.get("file"), f"datasets[{index}].file")
        if dataset_id in dataset_ids:
            raise ValueError(f"Duplicate dataset id: {dataset_id}")
        dataset_ids.add(dataset_id)
        if dataset.get("data_type") not in {None, "realdata", "simulation"}:
            raise ValueError(
                f"datasets[{index}].data_type must be realdata, simulation, or null."
            )
        for optional_key in ("label_key", "batch_key"):
            optional_value = dataset.get(optional_key)
            if optional_value is not None and (
                not isinstance(optional_value, str) or not optional_value.strip()
            ):
                raise ValueError(
                    f"datasets[{index}].{optional_key} must be a non-empty string or null."
                )

    experiment_keys: set[tuple[str, tuple[int, ...]]] = set()
    for index, experiment in enumerate(experiments):
        if not isinstance(experiment, Mapping):
            raise ValueError(f"experiments[{index}] must be a JSON object.")
        method = canonical_method_name(
            _require_nonempty_string(experiment.get("method"), f"experiments[{index}].method")
        )
        dimensions = experiment.get("dimensions")
        if not isinstance(dimensions, list) or not dimensions:
            raise ValueError(f"experiments[{index}].dimensions must be a non-empty list.")
        normalized_dimensions = tuple(int(value) for value in dimensions)
        if any(value <= 0 for value in normalized_dimensions):
            raise ValueError(f"experiments[{index}] contains a non-positive dimension.")
        if len(normalized_dimensions) != len(set(normalized_dimensions)):
            raise ValueError(f"experiments[{index}] contains duplicate dimensions.")
        for dimension in normalized_dimensions:
            validate_method_dimension(method, dimension)
            allowed_dimensions = SENSITIVITY_ALLOWED_DIMENSIONS.get(method)
            if allowed_dimensions is None:
                raise ValueError(
                    f"Method '{method}' is not part of the prespecified sensitivity study."
                )
            if dimension not in allowed_dimensions:
                raise ValueError(
                    f"The prespecified sensitivity dimensions for '{method}' are "
                    f"{sorted(allowed_dimensions)}, not {dimension}. Dimension-sensitivity "
                    "experiments must be run as a separate analysis."
                )
        experiment_key = (method, normalized_dimensions)
        if experiment_key in experiment_keys:
            raise ValueError(f"Duplicate experiment entry for {method} {normalized_dimensions}.")
        experiment_keys.add(experiment_key)

        parameters = experiment.get("parameters")
        if not isinstance(parameters, list) or not parameters:
            raise ValueError(f"experiments[{index}].parameters must be a non-empty list.")
        parameter_names: set[str] = set()
        reference_params: dict[str, Any] = {}
        for param_index, parameter in enumerate(parameters):
            if not isinstance(parameter, Mapping):
                raise ValueError(
                    f"experiments[{index}].parameters[{param_index}] must be an object."
                )
            name = _require_nonempty_string(
                parameter.get("name"),
                f"experiments[{index}].parameters[{param_index}].name",
            )
            if name in parameter_names:
                raise ValueError(f"Duplicate parameter '{name}' for method '{method}'.")
            parameter_names.add(name)
            levels = parameter.get("levels")
            if not isinstance(levels, list) or len(levels) < 2:
                raise ValueError(
                    f"Parameter '{method}.{name}' requires at least two levels."
                )
            if "reference" not in parameter:
                raise ValueError(f"Parameter '{method}.{name}' is missing 'reference'.")
            reference = parameter["reference"]
            if not any(_same_value(reference, level) for level in levels):
                raise ValueError(
                    f"Reference for '{method}.{name}' must be one of its levels."
                )
            for level_index, level in enumerate(levels):
                if any(_same_value(level, earlier) for earlier in levels[:level_index]):
                    raise ValueError(f"Parameter '{method}.{name}' contains duplicate levels.")
            validate_method_params({method: {name: reference}}, methods=[method])
            for level in levels:
                validate_method_params({method: {name: level}}, methods=[method])
            reference_params[name] = reference
        validate_method_params({method: reference_params}, methods=[method])

    study = plan.get("study", {})
    if not isinstance(study, Mapping):
        raise ValueError("'study' must be a JSON object.")
    if study.get("mode", "benchmark") not in {"benchmark", "tool"}:
        raise ValueError("study.mode must be 'benchmark' or 'tool'.")
    if study.get("compute_mode", "auto") not in {"cpu", "auto"}:
        raise ValueError("study.compute_mode must be 'cpu' or 'auto'.")
    for name, default in (("seed", 2025), ("hvg", 2000), ("metric_sample", 1000)):
        value = study.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"study.{name} must be an integer.")
        if name != "seed" and value <= 0:
            raise ValueError(f"study.{name} must be positive.")
    metrics = study.get("metrics")
    if metrics is not None and (
        not isinstance(metrics, list)
        or not metrics
        or not all(isinstance(metric, str) and metric.strip() for metric in metrics)
    ):
        raise ValueError("study.metrics must be a non-empty list of metric names.")


def _slug(value: Any) -> str:
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, float):
        text = format(value, ".12g")
    else:
        text = str(value)
    text = text.replace("-", "m").replace(".", "p")
    return re.sub(r"[^A-Za-z0-9_]+", "-", text).strip("-") or "value"


def _resolve_input_file(
    value: str,
    plan_dir: Path,
    input_dir: Optional[str | Path],
) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    if input_dir is not None:
        return Path(input_dir).expanduser().resolve() / path
    return plan_dir / path


def expand_sensitivity_plan(
    plan: Mapping[str, Any],
    plan_dir: str | Path,
    input_dir: Optional[str | Path] = None,
) -> list[SensitivityRun]:
    """Expand a validated plan into reference and one-factor-at-a-time runs."""
    validate_sensitivity_plan(plan)
    plan_dir = Path(plan_dir).expanduser().resolve()
    runs: list[SensitivityRun] = []

    for dataset in plan["datasets"]:
        input_file = _resolve_input_file(dataset["file"], plan_dir, input_dir)
        for experiment in plan["experiments"]:
            method = canonical_method_name(experiment["method"])
            references = {
                parameter["name"]: parameter["reference"]
                for parameter in experiment["parameters"]
            }
            validate_method_params({method: references}, methods=[method])
            for dimension_value in experiment["dimensions"]:
                dimension = int(dimension_value)
                prefix = f"{method}_{dimension}D"
                common = {
                    "dataset_id": dataset["id"],
                    "input_file": str(input_file),
                    "label_key": dataset.get("label_key"),
                    "batch_key": dataset.get("batch_key"),
                    "data_type": dataset.get("data_type"),
                    "condition": str(dataset.get("condition", "")),
                    "method": method,
                    "dimension": dimension,
                }
                runs.append(
                    SensitivityRun(
                        **common,
                        config_id=f"{prefix}_reference",
                        is_reference=True,
                        varied_parameter="reference",
                        varied_value="reference",
                        parameter_values=dict(references),
                    )
                )
                for parameter in experiment["parameters"]:
                    name = parameter["name"]
                    reference = parameter["reference"]
                    for level in parameter["levels"]:
                        if _same_value(level, reference):
                            continue
                        values = dict(references)
                        values[name] = level
                        validate_method_params({method: values}, methods=[method])
                        runs.append(
                            SensitivityRun(
                                **common,
                                config_id=f"{prefix}_{name}_{_slug(level)}",
                                is_reference=False,
                                varied_parameter=name,
                                varied_value=level,
                                parameter_values=values,
                            )
                        )
    config_ids = [(run.dataset_id, run.config_id) for run in runs]
    if len(config_ids) != len(set(config_ids)):
        raise ValueError("The expanded plan produced duplicate dataset/config identifiers.")
    return runs


def write_run_manifest(runs: Iterable[SensitivityRun], path: str | Path) -> Path:
    """Write an analysis-ready manifest before any expensive method is run."""
    records = []
    for run in runs:
        record = run.to_dict()
        record["parameter_values"] = json.dumps(
            run.parameter_values, ensure_ascii=False, sort_keys=True
        )
        records.append(record)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metadata_from_config(path: Path) -> dict[str, Any]:
    metadata = _read_json(path)
    metadata["experiment_dir"] = str(path.parent)
    metadata["parameter_values_json"] = json.dumps(
        metadata.get("parameter_values", {}), ensure_ascii=False, sort_keys=True
    )
    for key, value in list(metadata.items()):
        if key != "parameter_values" and isinstance(value, (dict, list)):
            metadata[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return metadata


def collect_sensitivity_results(output_root: str | Path) -> dict[str, pd.DataFrame]:
    """Collect metrics, statuses, and method-stage resources from completed runs."""
    output_root = Path(output_root).expanduser().resolve()
    metric_frames: list[pd.DataFrame] = []
    resource_frames: list[pd.DataFrame] = []
    status_records: list[dict[str, Any]] = []

    for config_path in sorted(output_root.glob("**/experiment_config.json")):
        metadata = _metadata_from_config(config_path)
        run_dir = config_path.parent
        status_path = run_dir / "run_status.json"
        status = _read_json(status_path) if status_path.is_file() else {"status": "missing"}
        status_records.append({**metadata, **status})

        metrics_files = sorted(run_dir.glob("*_metrics.csv"))
        if metrics_files:
            frame = pd.read_csv(metrics_files[0])
            for key, value in metadata.items():
                if key == "parameter_values":
                    continue
                frame[key] = value
            metric_frames.append(frame)

        resource_path = run_dir / "method_resource_usage.tsv"
        if resource_path.is_file():
            frame = pd.read_csv(resource_path, sep="\t")
            for key, value in metadata.items():
                if key == "parameter_values":
                    continue
                frame[key] = value
            resource_frames.append(frame)

    metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    resources = (
        pd.concat(resource_frames, ignore_index=True) if resource_frames else pd.DataFrame()
    )
    statuses = pd.DataFrame(status_records)
    return {"metrics": metrics, "resources": resources, "statuses": statuses}


def add_reference_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    """Attach reference scores and direction-aware changes to every metric row."""
    if metrics.empty:
        return metrics.copy()
    required = {
        "dataset_id",
        "method",
        "dimension",
        "metric",
        "value",
        "is_reference",
    }
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(f"Metrics table is missing sensitivity columns: {missing}")

    result = metrics.copy()
    result["value"] = pd.to_numeric(result["value"], errors="coerce")
    if result["is_reference"].dtype != bool:
        result["is_reference"] = result["is_reference"].astype(str).str.lower().map(
            {"true": True, "false": False}
        )
    if result["is_reference"].isna().any():
        raise ValueError("is_reference must contain only true/false values.")

    # The core metrics are approximately [0, 1] except silhouette, whose raw
    # range is [-1, 1].  Map silhouette to [0, 1] only for the cross-metric
    # robustness summary, while retaining all raw values and raw deltas.
    result["analysis_value"] = result["value"]
    silhouette_mask = result["metric"].eq("silhouette")
    result.loc[silhouette_mask, "analysis_value"] = (
        result.loc[silhouette_mask, "value"] + 1.0
    ) / 2.0
    join_keys = ["dataset_id", "method", "dimension", "metric"]
    references = result.loc[
        result["is_reference"] == True,  # noqa: E712
        join_keys + ["value", "analysis_value"],
    ].copy()
    duplicate_references = references.duplicated(join_keys, keep=False)
    if duplicate_references.any():
        duplicated = references.loc[duplicate_references, join_keys].drop_duplicates()
        raise ValueError(
            "Multiple reference rows found for the same dataset/method/dimension/metric: "
            f"{duplicated.to_dict('records')[:5]}"
        )
    references = references.rename(
        columns={
            "value": "reference_value",
            "analysis_value": "reference_analysis_value",
        }
    )
    result = result.merge(references, on=join_keys, how="left", validate="many_to_one")
    result["raw_delta"] = result["value"] - result["reference_value"]
    result["analysis_delta"] = (
        result["analysis_value"] - result["reference_analysis_value"]
    )
    lower_mask = result["metric"].isin(LOWER_IS_BETTER_METRICS)
    result["oriented_delta"] = result["raw_delta"].where(
        ~lower_mask, -result["raw_delta"]
    )
    result["absolute_delta"] = result["raw_delta"].abs()
    result["analysis_oriented_delta"] = result["analysis_delta"].where(
        ~lower_mask, -result["analysis_delta"]
    )
    result["analysis_absolute_delta"] = result["analysis_delta"].abs()
    return result


def summarize_sensitivity(metrics_with_deltas: pd.DataFrame) -> pd.DataFrame:
    """Summarize non-reference changes across the five prespecified core metrics."""
    if metrics_with_deltas.empty:
        return pd.DataFrame()
    reference_flags = metrics_with_deltas["is_reference"]
    if reference_flags.dtype != bool:
        reference_flags = reference_flags.astype(str).str.lower().map(
            {"true": True, "false": False}
        )
    data = metrics_with_deltas.loc[
        (~reference_flags.fillna(False))
        & metrics_with_deltas["metric"].isin(CORE_SENSITIVITY_METRICS)
    ].copy()
    if data.empty:
        return pd.DataFrame()
    group_keys = [
        "dataset_id",
        "condition",
        "method",
        "dimension",
        "varied_parameter",
    ]
    summary = (
        data.groupby(group_keys, dropna=False)
        .agg(
            median_absolute_delta=("analysis_absolute_delta", "median"),
            max_absolute_delta=("analysis_absolute_delta", "max"),
            median_oriented_delta=("analysis_oriented_delta", "median"),
            min_oriented_delta=("analysis_oriented_delta", "min"),
            n_metric_level_observations=("value", "count"),
            n_nonreference_levels=("varied_value", "nunique"),
        )
        .reset_index()
        .sort_values(["method", "dimension", "varied_parameter", "dataset_id"])
    )
    summary["n_total_levels"] = summary["n_nonreference_levels"] + 1
    return summary


def summarize_sensitivity_by_metric(metrics_with_deltas: pd.DataFrame) -> pd.DataFrame:
    """Summarize each core metric separately for transparent interpretation."""
    if metrics_with_deltas.empty:
        return pd.DataFrame()
    flags = metrics_with_deltas["is_reference"]
    if flags.dtype != bool:
        flags = flags.astype(str).str.lower().map({"true": True, "false": False})
    data = metrics_with_deltas.loc[
        (~flags.fillna(False))
        & metrics_with_deltas["metric"].isin(CORE_SENSITIVITY_METRICS)
    ].copy()
    if data.empty:
        return pd.DataFrame()
    group_keys = [
        "dataset_id",
        "condition",
        "method",
        "dimension",
        "varied_parameter",
        "metric",
    ]
    summary = (
        data.groupby(group_keys, dropna=False)
        .agg(
            median_absolute_delta=("analysis_absolute_delta", "median"),
            max_absolute_delta=("analysis_absolute_delta", "max"),
            median_oriented_delta=("analysis_oriented_delta", "median"),
            worst_oriented_delta=("analysis_oriented_delta", "min"),
            best_oriented_delta=("analysis_oriented_delta", "max"),
            n_nonreference_levels=("varied_value", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["method", "dimension", "varied_parameter", "metric", "dataset_id"]
        )
    )
    summary["n_total_levels"] = summary["n_nonreference_levels"] + 1
    return summary


def summarize_sensitivity_overall(metrics_with_deltas: pd.DataFrame) -> pd.DataFrame:
    """Aggregate prespecified core-metric changes across all dataset conditions."""
    if metrics_with_deltas.empty:
        return pd.DataFrame()
    flags = metrics_with_deltas["is_reference"]
    if flags.dtype != bool:
        flags = flags.astype(str).str.lower().map({"true": True, "false": False})
    data = metrics_with_deltas.loc[
        (~flags.fillna(False))
        & metrics_with_deltas["metric"].isin(CORE_SENSITIVITY_METRICS)
    ].copy()
    if data.empty:
        return pd.DataFrame()
    group_keys = ["method", "dimension", "varied_parameter"]
    return (
        data.groupby(group_keys, dropna=False)
        .agg(
            median_absolute_delta=("analysis_absolute_delta", "median"),
            max_absolute_delta=("analysis_absolute_delta", "max"),
            median_oriented_delta=("analysis_oriented_delta", "median"),
            worst_oriented_delta=("analysis_oriented_delta", "min"),
            n_datasets=("dataset_id", "nunique"),
            n_metric_level_observations=("value", "count"),
        )
        .reset_index()
        .sort_values(["median_absolute_delta", "method"], ascending=[False, True])
    )


def save_sensitivity_summary(output_root: str | Path) -> dict[str, Path]:
    """Collect all runs and save tidy, failure, resource, and summary tables."""
    output_root = Path(output_root).expanduser().resolve()
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    collected = collect_sensitivity_results(output_root)
    metrics = add_reference_deltas(collected["metrics"])
    summary = summarize_sensitivity(metrics)
    metric_summary = summarize_sensitivity_by_metric(metrics)
    overall_summary = summarize_sensitivity_overall(metrics)

    paths = {
        "metrics": summary_dir / "sensitivity_metrics_long.csv",
        "summary": summary_dir / "sensitivity_parameter_summary.csv",
        "metric_summary": summary_dir / "sensitivity_metric_summary.csv",
        "overall_summary": summary_dir / "sensitivity_overall_summary.csv",
        "resources": summary_dir / "sensitivity_method_resources.csv",
        "statuses": summary_dir / "sensitivity_run_status.csv",
        "failures": summary_dir / "sensitivity_failures.csv",
        "metric_errors": summary_dir / "sensitivity_metric_errors.csv",
    }
    metrics.to_csv(paths["metrics"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    metric_summary.to_csv(paths["metric_summary"], index=False, encoding="utf-8-sig")
    overall_summary.to_csv(paths["overall_summary"], index=False, encoding="utf-8-sig")
    collected["resources"].to_csv(paths["resources"], index=False, encoding="utf-8-sig")
    collected["statuses"].to_csv(paths["statuses"], index=False, encoding="utf-8-sig")
    statuses = collected["statuses"]
    if statuses.empty:
        failures = statuses
    elif "status" not in statuses:
        failures = statuses.copy()
    else:
        failures = statuses.loc[statuses["status"].ne("success")]
    failures.to_csv(paths["failures"], index=False, encoding="utf-8-sig")
    if metrics.empty:
        metric_errors = metrics.copy()
    else:
        error_mask = metrics["value"].isna()
        if "error" in metrics:
            error_text = metrics["error"].fillna("").astype(str).str.strip()
            error_mask = error_mask | error_text.ne("")
        metric_errors = metrics.loc[error_mask].copy()
    missing_metric_records: list[dict[str, Any]] = []
    statuses = collected["statuses"]
    if not statuses.empty and "status" in statuses:
        for status_row in statuses.loc[statuses["status"].eq("success")].to_dict("records"):
            raw_requested = status_row.get("metrics_requested", "[]")
            try:
                requested = (
                    json.loads(raw_requested)
                    if isinstance(raw_requested, str)
                    else list(raw_requested or [])
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                requested = []
            expected = _expected_metric_names(requested)
            if metrics.empty or "experiment_dir" not in metrics:
                actual: set[str] = set()
            else:
                actual = set(
                    metrics.loc[
                        metrics["experiment_dir"].eq(status_row.get("experiment_dir")),
                        "metric",
                    ].dropna()
                )
            for missing_metric in sorted(expected - actual):
                missing_metric_records.append(
                    {
                        **status_row,
                        "metric": missing_metric,
                        "value": float("nan"),
                        "error": "Requested metric is missing from the completed metrics table.",
                    }
                )
    if missing_metric_records:
        metric_errors = pd.concat(
            [metric_errors, pd.DataFrame(missing_metric_records)],
            ignore_index=True,
            sort=False,
        )
    metric_errors.to_csv(paths["metric_errors"], index=False, encoding="utf-8-sig")
    return paths
