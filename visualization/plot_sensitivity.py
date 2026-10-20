"""Publication-oriented plots for the controlled sensitivity workflow."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark.sensitivity import CORE_SENSITIVITY_METRICS


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def _parameter_value(parameter_values_json: str, parameter: str):
    try:
        return json.loads(parameter_values_json)[parameter]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return np.nan


def _level_sort_frame(frame: pd.DataFrame) -> pd.DataFrame:
    values = pd.to_numeric(frame["level"], errors="coerce")
    if values.notna().all():
        return frame.assign(_sort=values).sort_values("_sort")
    return frame.assign(_sort=frame["level"].astype(str)).sort_values("_sort")


def plot_sensitivity_heatmap(summary_csv: str | Path, output_dir: str | Path) -> Path:
    """Plot median absolute default-relative changes; lower means more robust."""
    data = pd.read_csv(summary_csv)
    required = {
        "dataset_id",
        "method",
        "dimension",
        "varied_parameter",
        "median_absolute_delta",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Sensitivity summary is missing columns: {missing}")
    data["method_parameter"] = (
        data["method"].astype(str)
        + " ("
        + data["dimension"].astype(str)
        + "D) · "
        + data["varied_parameter"].astype(str)
    )
    matrix = data.pivot_table(
        index="method_parameter",
        columns="dataset_id",
        values="median_absolute_delta",
        aggfunc="median",
    )
    matrix = matrix.sort_index()
    if matrix.empty:
        raise ValueError("Sensitivity summary contains no plottable rows.")

    width = max(7.0, 1.25 * len(matrix.columns) + 3.0)
    height = max(5.0, 0.38 * len(matrix.index) + 2.0)
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(np.arange(len(matrix.columns)), labels=matrix.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(matrix.index)), labels=matrix.index)
    ax.set_xlabel("Dataset condition")
    ax.set_ylabel("Method, representation dimension, and parameter")
    ax.set_title("Hyperparameter sensitivity (median absolute change from reference)")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iat[row, column]
            if pd.notna(value):
                ax.text(column, row, f"{value:.3f}", ha="center", va="center", fontsize=7)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Median normalized |Δ metric| (lower = more robust)")
    fig.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "sensitivity_overview_heatmap.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _parameter_response_data(
    metrics: pd.DataFrame,
    method: str,
    dimension: int,
    parameter: str,
    metric: str,
) -> pd.DataFrame:
    subset = metrics.loc[
        (metrics["method"] == method)
        & (pd.to_numeric(metrics["dimension"], errors="coerce") == int(dimension))
        & (metrics["metric"] == metric)
    ].copy()
    if subset.empty:
        return subset
    is_reference = _as_bool(subset["is_reference"])
    varied = subset.loc[(~is_reference) & (subset["varied_parameter"] == parameter)].copy()
    varied["level"] = varied["varied_value"]

    reference = subset.loc[is_reference].copy()
    reference["level"] = reference["parameter_values_json"].map(
        lambda value: _parameter_value(value, parameter)
    )
    return pd.concat([reference, varied], ignore_index=True)


def plot_response_curves(
    metrics_csv: str | Path,
    output_dir: str | Path,
    metrics_to_plot: Optional[Iterable[str]] = None,
) -> list[Path]:
    """Plot parameter-response curves with one line per prespecified dataset."""
    data = pd.read_csv(metrics_csv)
    required = {
        "dataset_id",
        "method",
        "dimension",
        "metric",
        "value",
        "is_reference",
        "varied_parameter",
        "varied_value",
        "parameter_values_json",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Sensitivity metrics are missing columns: {missing}")
    selected_metrics = set(metrics_to_plot or CORE_SENSITIVITY_METRICS)
    data = data.loc[data["metric"].isin(selected_metrics)].copy()
    non_reference = data.loc[~_as_bool(data["is_reference"])]
    combinations = (
        non_reference[["method", "dimension", "varied_parameter", "metric"]]
        .drop_duplicates()
        .sort_values(["method", "dimension", "varied_parameter", "metric"])
    )
    output_dir = Path(output_dir) / "response_curves"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for row in combinations.itertuples(index=False):
        response = _parameter_response_data(
            data,
            method=row.method,
            dimension=int(row.dimension),
            parameter=row.varied_parameter,
            metric=row.metric,
        )
        response["value"] = pd.to_numeric(response["value"], errors="coerce")
        response = response.dropna(subset=["value", "level"])
        if response.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        for dataset_id, dataset_frame in response.groupby("dataset_id", sort=True):
            dataset_frame = _level_sort_frame(dataset_frame)
            ax.plot(
                dataset_frame["level"].astype(str),
                dataset_frame["value"],
                marker="o",
                linewidth=1.5,
                markersize=4,
                label=str(dataset_id),
            )
        ax.set_xlabel(row.varied_parameter)
        ax.set_ylabel(row.metric)
        ax.set_title(f"{row.method} {int(row.dimension)}D: {row.varied_parameter}")
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.legend(frameon=False, fontsize=8, title="Dataset")
        fig.tight_layout()
        stem = _slug(
            f"{row.method}_{int(row.dimension)}D_{row.varied_parameter}_{row.metric}"
        )
        path = output_dir / f"{stem}.pdf"
        fig.savefig(path, bbox_inches="tight")
        fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_sensitivity_results(
    metrics_csv: str | Path,
    summary_csv: str | Path,
    output_dir: str | Path,
    metrics_to_plot: Optional[Iterable[str]] = None,
) -> dict[str, object]:
    """Create the main heatmap and all metric-specific response curves."""
    return {
        "overview_heatmap": plot_sensitivity_heatmap(summary_csv, output_dir),
        "response_curves": plot_response_curves(
            metrics_csv, output_dir, metrics_to_plot=metrics_to_plot
        ),
    }
