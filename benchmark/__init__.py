"""Benchmark pipeline for scDRBench.

Public functions are imported lazily so lightweight plan validation does not
need to import Scanpy and AnnData before a benchmark is actually requested.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "run_benchmark",
    "run_methods",
    "run_preprocessing",
    "summarize_file",
    "summarize_metrics",
    "rank_metrics",
    "aggregate_ranks",
]


def __getattr__(name: str) -> Any:
    if name in {"run_benchmark", "run_methods", "run_preprocessing"}:
        run_module = import_module(".run_benchmark", __name__)
        value = getattr(run_module, name)
        globals()[name] = value
        return value
    if name in {"summarize_file", "summarize_metrics", "rank_metrics", "aggregate_ranks"}:
        summarize_module = import_module(".summarize", __name__)
        value = getattr(summarize_module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
