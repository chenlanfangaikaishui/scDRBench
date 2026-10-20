"""Regression checks for scGNN AE-epoch sensitivity and legacy parameters."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.method_params import validate_method_params


def main() -> int:
    for value in [25, 50, 100]:
        assert validate_method_params({"scgnn": {"regu_epochs": value}}) == {
            "scgnn": {"regu_epochs": value}
        }
    for value in [0, -1, True, 1.5, "50"]:
        try:
            validate_method_params({"scgnn": {"regu_epochs": value}})
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid regu_epochs accepted: {value!r}")
    assert validate_method_params(
        {"scgnn": {"k": 10}}, methods=["scgnn"]
    ) == {"scgnn": {"k": 10}}
    # Preserve compatibility with the already completed em_iteration study.
    assert validate_method_params(
        {"scgnn": {"em_iteration": 2}}, methods=["scgnn"]
    ) == {"scgnn": {"em_iteration": 2}}
    try:
        validate_method_params({"scgnn": {"k": 0}}, methods=["scgnn"])
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid scGNN k=0 was accepted.")

    path = ROOT / "methods" / "scgnn.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_scgnn"
    )
    defaults = dict(zip(
        [arg.arg for arg in function.args.args][-len(function.args.defaults):],
        function.args.defaults,
    ))
    assert ast.literal_eval(defaults["k"]) == 10
    function_source = ast.get_source_segment(source, function)
    assert '"--k"' in function_source and 'str(k)' in function_source
    assert '"k": k' in function_source
    assert ast.literal_eval(defaults["regu_epochs"]) == 50
    assert '"--Regu-epochs"' in function_source and 'str(regu_epochs)' in function_source
    assert '"regu_epochs": regu_epochs' in function_source

    plan = json.loads(
        (ROOT / "configs" / "hyperparameter_sensitivity.example.json")
        .read_text(encoding="utf-8-sig")
    )
    experiment = next(item for item in plan["experiments"] if item["method"] == "scgnn")
    assert experiment["dimensions"] == [128]
    assert experiment["parameters"] == [
        {"name": "regu_epochs", "levels": [25, 50, 100], "reference": 50}
    ]
    official = ROOT / "scGNN-master" / "scGNN.py"
    if official.is_file():
        official_text = official.read_text(encoding="utf-8")
        assert "scDRBench fix: early stopping" not in official_text
    print("PASS: regu_epochs sensitivity and legacy scGNN parameters validated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
