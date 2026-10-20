"""Independent model-seed repeats with fixed evaluation randomness.

Only stdlib is needed for planning, resume validation and aggregation.
Each actual run invokes the existing cli.py in a fresh process.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime

from benchmark.method_params import canonical_method_name, validate_method_params
from dimension_policy import validate_method_dimension

ROOT = Path(__file__).resolve().parent
METRICS = ["pairwise_distance_spearman", "EMD", "ARI", "silhouette", "trustworthiness_continuity"]
METHODS = {"pca", "tsne", "umap", "phate", "pacmap", "localpacmap", "scvi", "ldvae", "cellvgae", "scgnn"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Use a simple dataset/task ID without slashes: {value!r}")
    return value


def expected_metrics(names):
    result = set()
    for name in names:
        if name == "trustworthiness_continuity":
            result.update(["trustworthiness", "continuity"])
        else:
            result.add("pairwise_distance_spearman" if name == "distance_correlation" else name)
    return result


def expand_plan(plan, base, input_dir=None):
    study = {"seeds": [2021, 2022, 2023, 2024, 2025], "evaluation_seed": 2025,
             "hvg": 2000, "metric_sample": 1000, "metrics": METRICS,
             "mode": "benchmark", "compute_mode": "auto", "create_counts_if_missing": True}
    study.update(plan.get("study", {}))
    seeds = study["seeds"]
    if not isinstance(seeds, list) or len(seeds) < 2 or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("study.seeds requires at least two distinct integers in [0, 2**32).")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds are not independent repeats.")
    if type(study["evaluation_seed"]) is not int or not 0 <= study["evaluation_seed"] < 2**32:
        raise ValueError("evaluation_seed must be an integer in [0, 2**32).")
    if study["mode"] not in {"benchmark", "tool"} or study["compute_mode"] not in {"cpu", "auto"}:
        raise ValueError("Invalid mode or compute_mode.")
    for key in ("hvg", "metric_sample"):
        if type(study[key]) is not int or study[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if not isinstance(study["metrics"], list) or not study["metrics"]:
        raise ValueError("metrics must be a nonempty list.")
    allowed_metrics = expected_metrics(METRICS)
    if not expected_metrics(study["metrics"]) <= allowed_metrics:
        raise ValueError("Unknown study metric.")
    datasets = plan.get("datasets", [])
    experiments = plan.get("experiments", [])
    if not datasets or not experiments:
        raise ValueError("datasets and experiments must be nonempty lists.")
    dataset_ids = [safe_id(d["id"]) for d in datasets]
    if len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("Duplicate dataset IDs.")
    runs, seen = [], set()
    for dataset in datasets:
        file = Path(dataset["file"]).expanduser()
        if not file.is_absolute():
            file = Path(input_dir or base) / file
        if not dataset.get("label_key") and any(m in study["metrics"] for m in ("ARI", "silhouette")):
            raise ValueError(f"Explicit label_key required: {dataset['id']}")
        if dataset.get("data_type") not in {"simulation", "realdata"}:
            raise ValueError("Dataset data_type must be simulation or realdata.")
        for experiment in experiments:
            task = safe_id(experiment["task"])
            method = canonical_method_name(experiment["method"])
            if method not in METHODS:
                raise ValueError(f"Unknown method: {method}")
            params = experiment.get("params", {})
            if method == "pca":
                if params:
                    raise ValueError("PCA reference uses adapter defaults.")
            else:
                params = validate_method_params({method: params})[method]
            dimensions = experiment.get("dimensions", [])
            if not dimensions:
                raise ValueError("Explicit nonempty dimensions required.")
            for dim in dimensions:
                if type(dim) is not int or dim < 1:
                    raise ValueError("Dimensions must be positive integers.")
                validate_method_dimension(method, dim)
                for seed in seeds:
                    key = (dataset["id"], task, method, dim, seed)
                    if key in seen:
                        raise ValueError(f"Duplicate experiment: {key}")
                    seen.add(key)
                    runs.append({"dataset_id": dataset["id"], "input_file": str(file.resolve()),
                                 "label_key": dataset.get("label_key"), "batch_key": dataset.get("batch_key"),
                                 "data_type": dataset["data_type"], "task": task, "method": method,
                                 "dimension": dim, "model_seed": seed, "parameter_values": params,
                                 "study": study})
    return runs


def directory(root, run):
    return root / run["dataset_id"] / run["task"] / run["method"] / f"{run['dimension']}D" / f"seed_{run['model_seed']}"


def command_for(run, folder, external_config, save_h5ad):
    study = run["study"]
    cmd = [sys.executable, str(ROOT / "cli.py"), "run", "--input", run["input_file"],
           "--output", str(folder), "--methods", run["method"], "--dims", str(run["dimension"]),
           "--seed", str(run["model_seed"]), "--evaluation-seed", str(study["evaluation_seed"]),
           "--seed-external-methods", "--hvg", str(study["hvg"]), "--metric-sample", str(study["metric_sample"]),
           "--mode", study["mode"], "--compute-mode", study["compute_mode"],
           "--metrics", " ".join(study["metrics"])]
    for name, value in (("--label-key", run["label_key"]), ("--batch-key", run["batch_key"]),
                        ("--data-type", run["data_type"]), ("--external-config", external_config)):
        if value:
            cmd.extend([name, str(value)])
    if run["parameter_values"]:
        cmd.extend(["--method-params-file", str(folder / "method_params.json")])
    if study["create_counts_if_missing"]:
        cmd.append("--create-counts-if-missing")
    if not save_h5ad:
        cmd.append("--no-save-h5ad")
    return cmd


def metric_rows(folder, requested):
    files = list(folder.glob("*_metrics.csv"))
    if len(files) != 1:
        return [], ["Expected exactly one metrics CSV."]
    rows, errors, seen = read_csv(files[0]), [], set()
    for row in rows:
        name = row.get("metric", "")
        if name in seen:
            errors.append(f"Duplicate metric: {name}")
        seen.add(name)
        try:
            if not math.isfinite(float(row["value"])):
                raise ValueError("nonfinite")
        except (ValueError, KeyError, TypeError):
            errors.append(f"Invalid value: {name}")
        if row.get("error", "").strip():
            errors.append(f"{name}: {row['error']}")
    for name in sorted(expected_metrics(requested) - seen):
        errors.append(f"Missing metric: {name}")
    return rows, errors


def completed(folder, signature, requested):
    try:
        status = read_json(folder / "run_status.json")
        return (status.get("status") == "success" and status.get("signature") == signature
                and not metric_rows(folder, requested)[1])
    except (OSError, ValueError):
        return False


def source_hash():
    digest = hashlib.sha256()
    files = [ROOT / "cli.py", ROOT / "dimension_policy.py", Path(__file__)]
    for name in ("benchmark", "methods", "metrics", "preprocessing", "io"):
        files.extend(sorted((ROOT / name).glob("*.py")))
    for path in sorted(files):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def signature_for(run, external_config, save_h5ad, code_hash):
    stat = Path(run["input_file"]).stat()
    metadata = dict(run, input_size=stat.st_size, input_mtime_ns=stat.st_mtime_ns,
                    external_config=external_config, save_h5ad=save_h5ad, source_sha256=code_hash)
    metadata["external_sha256"] = hashlib.sha256(Path(external_config).read_bytes()).hexdigest() if external_config else None
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def summarize(root, runs, signatures):
    statuses, long_rows, errors, resources = [], [], [], []
    groups = {}
    for run in runs:
        folder = directory(root, run)
        ident = {k: run[k] for k in ("dataset_id", "task", "method", "dimension", "model_seed")}
        ident["evaluation_seed"] = run["study"]["evaluation_seed"]
        status = {"status": "not_run"}
        if (folder / "run_status.json").is_file():
            status = read_json(folder / "run_status.json")
            if status.get("signature") != signatures[str(folder)]:
                status = {"status": "stale_configuration"}
        statuses.append(dict(status, **ident, run_dir=str(folder)))
        rows, problems = [], []
        if status["status"] == "success":
            rows, problems = metric_rows(folder, run["study"]["metrics"])
        elif status["status"] == "metric_error":
            _, problems = metric_rows(folder, run["study"]["metrics"])
        for problem in problems:
            errors.append(dict(ident, error=problem, run_dir=str(folder)))
        # Keep incomplete series explicit; do not compute an apparent zero SD.
        for name in expected_metrics(run["study"]["metrics"]):
            key = (run["dataset_id"], run["task"], run["method"], run["dimension"], name)
            groups.setdefault(key, {"expected": 0, "values": []})["expected"] += 1
        if status["status"] == "success" and not problems:
            for row in rows:
                long_rows.append(dict(row, **ident, run_dir=str(folder)))
                key = (run["dataset_id"], run["task"], run["method"], run["dimension"], row["metric"])
                if key in groups:
                    groups[key]["values"].append(float(row["value"]))
        resource_file = folder / "method_resource_usage.tsv"
        if resource_file.is_file() and status["status"] not in {"stale_configuration", "not_run"}:
            with resource_file.open(encoding="utf-8-sig", newline="") as handle:
                resources.extend(dict(row, **ident) for row in csv.DictReader(handle, delimiter="\t"))
    summaries = []
    for key, data in sorted(groups.items()):
        values, n_expected = data["values"], data["expected"]
        full = len(values) == n_expected
        row = dict(zip(["dataset_id", "task", "method", "dimension", "metric"], key))
        row.update(n_seeds=len(values), n_expected=n_expected, complete=full)
        row.update(mean=statistics.mean(values) if values else "",
                   sd=statistics.stdev(values) if len(values) > 1 else "",
                   median=statistics.median(values) if values else "",
                   minimum=min(values) if values else "", maximum=max(values) if values else "",
                   range=max(values)-min(values) if values else "")
        summaries.append(row)
    output = root / "summary"
    tables = [("seed_stability_metrics_long.csv", long_rows), ("seed_stability_summary.csv", summaries),
              ("seed_stability_status.csv", statuses), ("seed_stability_metric_errors.csv", errors),
              ("seed_stability_failures.csv", [row for row in statuses if row["status"] != "success"]),
              ("seed_stability_resources.csv", resources)]
    for name, rows in tables:
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status", "error"]
        write_csv(output / name, rows, fields)
    return sum(row["status"] != "success" for row in statuses) + len(errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input-dir")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--external-config")
    parser.add_argument("--only-methods")
    parser.add_argument("--only-datasets")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--save-h5ad", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args(argv)
    config = Path(args.config).resolve()
    runs = expand_plan(read_json(config), config.parent, args.input_dir)
    for option, field in ((args.only_methods, "method"), (args.only_datasets, "dataset_id")):
        if option:
            selected = set(option.lower().replace(",", " ").split())
            if field == "method":
                selected = {canonical_method_name(m) for m in selected}
            runs = [r for r in runs if str(r[field]).lower() in selected]
    if not runs:
        raise ValueError("Filters selected zero runs.")
    missing = sorted({r["input_file"] for r in runs if not Path(r["input_file"]).is_file()})
    if missing:
        raise FileNotFoundError("Missing dataset files:\n" + "\n".join(missing))
    external = str(Path(args.external_config).resolve()) if args.external_config else None
    code_hash = source_hash()
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    signatures = {str(directory(root, r)): signature_for(r, external, args.save_h5ad, code_hash) for r in runs}
    manifest_rows = [dict(r, study=json.dumps(r["study"]), parameter_values=json.dumps(r["parameter_values"])) for r in runs]
    write_csv(root / "seed_stability_manifest.csv", manifest_rows, list(manifest_rows[0]))
    write_json(root / "seed_stability_plan_resolved.json", read_json(config))
    print(f"Validated seed configurations: {len(runs)}", flush=True)
    if args.dry_run:
        print("Dry run completed; no method started.")
        return 0
    if not args.summarize_only:
        for i, run in enumerate(runs, 1):
            folder = directory(root, run)
            signature = signatures[str(folder)]
            if args.resume and completed(folder, signature, run["study"]["metrics"]):
                print(f"[{i}/{len(runs)}] SKIP {folder.relative_to(root)}", flush=True)
                continue
            # Preserve previous attempts; stale output cannot be read as new results.
            if folder.exists():
                archive = folder.with_name(folder.name + "_attempt_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                folder.rename(archive)
            folder.mkdir(parents=True)
            write_json(folder / "experiment_config.json", run)
            write_json(folder / "method_params.json", {run["method"]: run["parameter_values"]})
            command = command_for(run, folder, external, args.save_h5ad)
            write_json(folder / "command.json", command)
            print(f"[{i}/{len(runs)}] RUN {folder.relative_to(root)}", flush=True)
            start = time.perf_counter()
            status = {"status": "running", "signature": signature, "start_time": datetime.now().isoformat()}
            write_json(folder / "run_status.json", status)
            try:
                with (folder / "run.log").open("w", encoding="utf-8") as log:
                    env = dict(os.environ, PYTHONHASHSEED=str(run["model_seed"]))
                    result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
                status.update(return_code=result.returncode, status="success" if result.returncode == 0 else "failed")
                if status["status"] == "success":
                    _, errors = metric_rows(folder, run["study"]["metrics"])
                    if errors:
                        status.update(status="metric_error", errors=errors)
            except (OSError, KeyboardInterrupt) as exc:
                status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
                if isinstance(exc, KeyboardInterrupt):
                    write_json(folder / "run_status.json", status)
                    raise
            status.update(end_to_end_elapsed_sec=time.perf_counter()-start, end_time=datetime.now().isoformat())
            write_json(folder / "run_status.json", status)
            print(f"[{i}/{len(runs)}] {status['status'].upper()} ({status['end_to_end_elapsed_sec']:.1f}s)", flush=True)
            if status["status"] != "success":
                print(f"Log: {folder / 'run.log'}", flush=True)
                if args.stop_on_error:
                    break
    problems = summarize(root, runs, signatures)
    print(f"Summary: {root / 'summary' / 'seed_stability_summary.csv'}; incomplete/error entries: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
