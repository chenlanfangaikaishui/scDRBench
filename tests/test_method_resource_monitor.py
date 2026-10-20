"""Tests for method-stage resource logging."""

from __future__ import annotations

from pathlib import Path
import importlib.util
import sys
import tempfile
import unittest

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESOURCE_MONITOR_PATH = PROJECT_ROOT / "benchmark" / "resource_monitor.py"
SPEC = importlib.util.spec_from_file_location("scdrbench_resource_monitor", RESOURCE_MONITOR_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Unable to load {RESOURCE_MONITOR_PATH}")
RESOURCE_MONITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RESOURCE_MONITOR)

METHOD_RESOURCE_COLUMNS = RESOURCE_MONITOR.METHOD_RESOURCE_COLUMNS
append_method_resource_row = RESOURCE_MONITOR.append_method_resource_row
initialize_method_resource_log = RESOURCE_MONITOR.initialize_method_resource_log


class MethodResourceLogTests(unittest.TestCase):
    def test_log_has_stable_header_and_sanitized_values(self):
        with tempfile.TemporaryDirectory(prefix="scdrbench_method_resources_") as tmp:
            path = Path(tmp) / "method_resource_usage.tsv"
            initialize_method_resource_log(str(path))
            append_method_resource_row(
                str(path),
                {
                    "dataset": "example",
                    "n_cells": 12,
                    "n_genes": 20,
                    "n_hvg": 10,
                    "method": "pca",
                    "dim": 2,
                    "status": "success",
                    "method_elapsed_sec": 0.25,
                    "method_start_tree_rss_mb": 100.0,
                    "method_peak_tree_rss_mb": 110.0,
                    "method_peak_tree_rss_increment_mb": 10.0,
                    "monitor_scope": "test",
                    "sample_interval_sec": 0.2,
                },
            )
            frame = pd.read_csv(path, sep="\t")
            self.assertEqual(list(METHOD_RESOURCE_COLUMNS), frame.columns.tolist())
            self.assertEqual(1, frame.shape[0])
            self.assertEqual("pca", frame.loc[0, "method"])
            self.assertEqual("success", frame.loc[0, "status"])


if __name__ == "__main__":
    unittest.main()
