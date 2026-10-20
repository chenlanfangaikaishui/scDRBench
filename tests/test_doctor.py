"""Standard-library regression tests for the dependency doctor."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import doctor


class DoctorTests(unittest.TestCase):
    def test_api_contracts_are_complete(self):
        checks = doctor._api_contract_checks()
        failures = [item for item in checks if item["status"] == "FAIL"]
        self.assertEqual([], failures)

    def test_example_config_is_valid_json(self):
        path = PROJECT_ROOT / "external_tools.example.json"
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        self.assertEqual(
            {"scgnn", "scvi", "ldvae", "dca", "cellvgae"},
            {key for key in config if not key.startswith("_")},
        )

    def test_missing_explicit_config_is_reported(self):
        missing = PROJECT_ROOT / "does-not-exist.json"
        _, selected_path, error = doctor._load_external_config(str(missing))
        self.assertEqual(missing, selected_path)
        self.assertIn("does not exist", error)


if __name__ == "__main__":
    unittest.main()
