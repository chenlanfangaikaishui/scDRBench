"""Dependency and adapter diagnostics for scDRBench.

This module intentionally uses only the Python standard library.  It remains
runnable when NumPy, Scanpy, or another main-environment dependency is broken.
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Iterable, Mapping, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent
VALID_EXTERNAL_METHODS = ("scvi", "ldvae", "dca", "cellvgae", "scgnn")

API_CONTRACTS = {
    "benchmark/run_benchmark.py": {"run_benchmark", "run_preprocessing", "run_methods"},
    "methods/_utils.py": {
        "get_input_matrix",
        "get_layer_matrix",
        "load_embedding_file",
        "package_version",
        "require_package",
        "run_command",
        "selected_gene_count",
        "store_embedding",
        "write_counts_csv",
    },
    "methods/scgnn.py": {"run_scgnn"},
    "methods/scvi.py": {"run_scvi"},
    "methods/ldvae.py": {"run_ldvae"},
    "methods/dca.py": {"run_dca"},
    "methods/cellvgae.py": {"run_cellvgae"},
    "methods/_run_cellvgae_seeded.py": {"main"},
    "methods/_cellvgae_graph_fix.py": {"main_body", "corrected_scanpy_graph", "install_runtime_fix"},
    "metrics/evaluate.py": {"evaluate_adata", "evaluate_h5ad_dir"},
}


def _check(status: str, name: str, message: str, **details: Any) -> dict[str, Any]:
    item = {"status": status, "name": name, "message": message}
    if details:
        item["details"] = details
    return item


def _canonical_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_requirements(path: Path) -> list[tuple[str, Optional[str]]]:
    requirements = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-r", "--")):
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)(?:\[.*?\])?(?:==([^;\s]+))?", line)
        if match:
            requirements.append((_canonical_distribution(match.group(1)), match.group(2)))
    return requirements


def _main_environment_checks() -> list[dict[str, Any]]:
    checks = []
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info[:2] == (3, 10):
        checks.append(_check("PASS", "main.python", f"Python {version}"))
    else:
        checks.append(
            _check(
                "WARN",
                "main.python",
                f"Python {version}; the reproducible main environment targets Python 3.10.",
            )
        )

    requirements_path = PROJECT_ROOT / "requirements.txt"
    if not requirements_path.exists():
        checks.append(_check("FAIL", "main.requirements", "requirements.txt is missing."))
        return checks

    missing = []
    mismatched = []
    installed = []
    for distribution, expected in _parse_requirements(requirements_path):
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            missing.append(distribution)
            continue
        installed.append(f"{distribution}=={actual}")
        if expected is not None and actual != expected:
            mismatched.append(f"{distribution}: installed {actual}, expected {expected}")

    if missing:
        checks.append(
            _check(
                "FAIL",
                "main.packages",
                f"Missing {len(missing)} required distributions: {', '.join(missing)}",
                missing=missing,
            )
        )
    elif mismatched:
        checks.append(
            _check(
                "FAIL",
                "main.packages",
                "Installed package versions do not match requirements.txt.",
                mismatched=mismatched,
            )
        )
    else:
        checks.append(
            _check(
                "PASS",
                "main.packages",
                f"All {len(installed)} pinned main-environment distributions match.",
            )
        )
    return checks


def _api_contract_checks() -> list[dict[str, Any]]:
    checks = []
    for relative_path, expected_names in API_CONTRACTS.items():
        path = PROJECT_ROOT / relative_path
        if not path.exists():
            checks.append(_check("FAIL", f"api.{relative_path}", "Required source file is missing."))
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (OSError, SyntaxError) as exc:
            checks.append(_check("FAIL", f"api.{relative_path}", f"Cannot parse source: {exc}"))
            continue
        defined = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        missing = sorted(expected_names - defined)
        if missing:
            checks.append(
                _check(
                    "FAIL",
                    f"api.{relative_path}",
                    f"Missing required functions: {', '.join(missing)}",
                    missing=missing,
                )
            )
        else:
            checks.append(
                _check(
                    "PASS",
                    f"api.{relative_path}",
                    f"All {len(expected_names)} required functions are present.",
                )
            )
    return checks


def _expand_config(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    if isinstance(value, list):
        return [_expand_config(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_config(item) for key, item in value.items()}
    return value


def _load_external_config(config_path: Optional[str]) -> tuple[dict[str, Any], Optional[Path], Optional[str]]:
    candidates = []
    if config_path:
        explicit_path = Path(os.path.expandvars(config_path)).expanduser()
        if not explicit_path.exists():
            return {}, explicit_path, "The explicitly selected config file does not exist."
        candidates.append(explicit_path)
    env_path = os.environ.get("SCDRBENCH_EXTERNAL_CONFIG")
    if env_path:
        configured_path = Path(os.path.expandvars(env_path)).expanduser()
        if not configured_path.exists():
            return {}, configured_path, "SCDRBENCH_EXTERNAL_CONFIG points to a missing file."
        candidates.append(configured_path)
    candidates.extend(
        [
            PROJECT_ROOT / "external_tools.local.json",
            Path.cwd() / "external_tools.local.json",
            PROJECT_ROOT / "external_tools.json",
            Path.cwd() / "external_tools.json",
        ]
    )

    seen = set()
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        if not candidate.exists():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            return {}, candidate, str(exc)
        if not isinstance(data, dict):
            return {}, candidate, "The top-level JSON value must be an object."
        return _expand_config(data), candidate, None
    return {}, None, None


def _method_value(config: Mapping[str, Any], method: str, key: str) -> Any:
    section = config.get(method, {})
    return section.get(key) if isinstance(section, Mapping) else None


def _resolve_executable(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = str(value)
    expanded = os.path.expanduser(os.path.expandvars(value))
    if Path(expanded).is_file():
        return str(Path(expanded).resolve())
    return shutil.which(expanded)


def _probe_python(executable: str, imports: Iterable[str], timeout: int = 30) -> tuple[bool, str]:
    modules = list(imports)
    code = "; ".join([f"import {module}" for module in modules] + ["print('probe-ok')"])
    try:
        process = subprocess.run(
            [executable, "-c", code],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    output = (process.stdout or "").strip()
    if process.returncode != 0:
        return False, output[-1200:]
    return True, output


def _probe_cellvgae(executable: str, timeout: int = 60) -> tuple[bool, str]:
    """Validate the same installed CLI and runtime patch used during training."""
    try:
        process = subprocess.run(
            [executable, str(PROJECT_ROOT / "methods" / "_run_cellvgae_seeded.py"), "--check"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    output = (process.stdout or "").strip()
    return process.returncode == 0, output[-2000:]


def _configured_python(
    config: Mapping[str, Any], method: str, env_names: Sequence[str]
) -> Optional[str]:
    value = _method_value(config, method, "python")
    if value:
        return str(value)
    for name in env_names:
        if os.environ.get(name):
            return os.environ[name]
    return None


def _external_checks(
    methods: Sequence[str], config: Mapping[str, Any], probe_external: bool
) -> list[dict[str, Any]]:
    checks = []
    selected = []
    for method in methods:
        normalized = method.lower()
        if normalized not in VALID_EXTERNAL_METHODS:
            checks.append(_check("WARN", f"external.{method}", "Unknown external method name."))
        elif normalized not in selected:
            selected.append(normalized)

    python_specs = {
        "scvi": (("SCDRBENCH_SCVI_PYTHON",), ("scvi", "anndata")),
        "ldvae": (("SCDRBENCH_LDVAE_PYTHON", "SCDRBENCH_SCVI_PYTHON"), ("scvi", "anndata")),
        "cellvgae": (("SCDRBENCH_CELLVGAE_PYTHON",), ("cellvgae",)),
    }
    for method in selected:
        if method in python_specs:
            env_names, imports = python_specs[method]
            configured = _configured_python(config, method, env_names)
            if method == "ldvae" and not configured:
                configured = _configured_python(config, "scvi", ("SCDRBENCH_SCVI_PYTHON",))
            if not configured:
                checks.append(
                    _check(
                        "WARN",
                        f"external.{method}",
                        "No external Python configured; this method will depend on the active main environment.",
                    )
                )
                continue
            executable = _resolve_executable(configured)
            if executable is None:
                checks.append(
                    _check(
                        "FAIL",
                        f"external.{method}",
                        f"Configured Python cannot be found: {configured}",
                    )
                )
                continue
            if probe_external:
                if method == "cellvgae":
                    ok, output = _probe_cellvgae(executable)
                else:
                    ok, output = _probe_python(executable, imports)
                status = "PASS" if ok else "FAIL"
                message = f"External Python and imports are usable: {executable}" if ok else f"External import probe failed: {output}"
                if method == "cellvgae":
                    message = (f"CellVGAE CLI and automatic graph fix are compatible: {executable}"
                               if ok else f"CellVGAE graph-fix compatibility check failed: {output}")
                checks.append(_check(status, f"external.{method}", message))
            else:
                checks.append(_check("PASS", f"external.{method}", f"External Python exists: {executable}"))

        elif method == "scgnn":
            scgnn_dir = _method_value(config, "scgnn", "dir") or os.environ.get("SCDRBENCH_SCGNN_DIR")
            scgnn_python = _configured_python(config, "scgnn", ("SCDRBENCH_SCGNN_PYTHON",))
            if not scgnn_dir:
                checks.append(_check("WARN", "external.scgnn.source", "scGNN source directory is not configured."))
            else:
                entrypoint = Path(str(scgnn_dir)) / "scGNN.py"
                if entrypoint.is_file():
                    checks.append(_check("PASS", "external.scgnn.source", f"Found {entrypoint}"))
                else:
                    checks.append(_check("FAIL", "external.scgnn.source", f"Missing scGNN.py: {entrypoint}"))
            if not scgnn_python:
                checks.append(_check("WARN", "external.scgnn.python", "scGNN Python is not configured."))
            else:
                executable = _resolve_executable(scgnn_python)
                if executable is None:
                    checks.append(_check("FAIL", "external.scgnn.python", f"Configured Python cannot be found: {scgnn_python}"))
                elif probe_external:
                    ok, output = _probe_python(executable, ("numpy", "scipy", "pandas", "sklearn", "networkx", "torch"))
                    checks.append(
                        _check(
                            "PASS" if ok else "FAIL",
                            "external.scgnn.python",
                            f"Legacy scGNN imports are usable: {executable}" if ok else f"scGNN import probe failed: {output}",
                        )
                    )
                else:
                    checks.append(_check("PASS", "external.scgnn.python", f"External Python exists: {executable}"))

        elif method == "dca":
            command = _method_value(config, "dca", "command") or os.environ.get("SCDRBENCH_DCA_COMMAND")
            dca_python = _method_value(config, "dca", "python") or os.environ.get("SCDRBENCH_DCA_PYTHON")
            if command:
                if isinstance(command, list):
                    executable_value = str(command[0]) if command else ""
                else:
                    command_text = str(command)
                    executable_value = command_text if Path(command_text).is_file() else shlex.split(command_text)[0]
                executable = _resolve_executable(executable_value)
                if executable:
                    checks.append(_check("PASS", "external.dca", f"DCA command exists: {executable}"))
                else:
                    checks.append(_check("FAIL", "external.dca", f"Configured DCA command cannot be found: {command}"))
            elif dca_python:
                executable = _resolve_executable(str(dca_python))
                if executable is None:
                    checks.append(_check("FAIL", "external.dca", f"Configured Python cannot be found: {dca_python}"))
                elif probe_external:
                    ok, output = _probe_python(executable, ("dca",))
                    checks.append(_check("PASS" if ok else "FAIL", "external.dca", f"DCA import is usable: {executable}" if ok else f"DCA import probe failed: {output}"))
                else:
                    checks.append(_check("PASS", "external.dca", f"External Python exists: {executable}"))
            else:
                executable = shutil.which("dca")
                if executable:
                    checks.append(_check("PASS", "external.dca", f"DCA is available on PATH: {executable}"))
                else:
                    checks.append(_check("WARN", "external.dca", "DCA is not configured and was not found on PATH."))
    return checks


def run_doctor(
    methods: Sequence[str] = VALID_EXTERNAL_METHODS,
    external_config: Optional[str] = None,
    probe_external: bool = True,
) -> dict[str, Any]:
    """Return a structured diagnostic report without importing project dependencies."""
    checks = []
    checks.extend(_main_environment_checks())
    checks.extend(_api_contract_checks())

    config, config_path, config_error = _load_external_config(external_config)
    if config_error:
        checks.append(_check("FAIL", "external.config", f"Invalid config {config_path}: {config_error}"))
    elif config_path:
        checks.append(_check("PASS", "external.config", f"Using {config_path}"))
    else:
        checks.append(
            _check(
                "WARN",
                "external.config",
                "No local external-tools config found. Copy external_tools.example.json to external_tools.local.json.",
            )
        )
    checks.extend(_external_checks(methods, config, probe_external=probe_external))

    counts = {status: sum(item["status"] == status for item in checks) for status in ("PASS", "WARN", "FAIL")}
    return {
        "project_root": str(PROJECT_ROOT),
        "python": sys.executable,
        "config_path": str(config_path) if config_path else None,
        "ok": counts["FAIL"] == 0,
        "counts": counts,
        "checks": checks,
    }


def format_report(report: Mapping[str, Any], as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2)
    lines = [
        "scDRBench environment doctor",
        f"project: {report['project_root']}",
        f"python:  {report['python']}",
        "",
    ]
    for item in report["checks"]:
        lines.append(f"[{item['status']}] {item['name']}: {item['message']}")
    counts = report["counts"]
    lines.extend(["", f"Summary: {counts['PASS']} passed, {counts['WARN']} warnings, {counts['FAIL']} failed."])
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check a scDRBench installation.")
    parser.add_argument("--methods", default=" ".join(VALID_EXTERNAL_METHODS))
    parser.add_argument("--external-config", default=None)
    parser.add_argument("--no-probe-external", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run_doctor(
        methods=args.methods.replace(",", " ").split(),
        external_config=args.external_config,
        probe_external=not args.no_probe_external,
    )
    print(format_report(report, as_json=args.json))
    failures = report["counts"]["FAIL"]
    warnings = report["counts"]["WARN"]
    raise SystemExit(1 if failures or (args.strict and warnings) else 0)
