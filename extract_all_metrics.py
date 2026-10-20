"""Extract and merge scDRBench metrics.csv files by method and dimension.

Expected directory structure::

    Outcome_real/
      2D/
        BaronPancreas_seurat/
          cellvgae/
            metrics.csv
      method_default/
        BaronPancreas_seurat/
          scgnn/
            metrics.csv

Merged outputs are written to::

    Outcome_real/Outcome_metrics/2D/cellvgae_2D_metrics.csv
    Outcome_real/Outcome_metrics/method_default/scgnn_method_default_metrics.csv

The ``method`` column already present in a scDRBench metrics.csv is the
embedding key (for example, ``X_umap_2D``). This script preserves it as
``embedding_key`` and uses ``method`` for the normalized method-directory
name (for example, ``umap``).
"""

from pathlib import Path
import argparse
import re

import pandas as pd


# ============================================================
# 1. Root directories
# ============================================================

# Roots are supplied explicitly by the publication CLI. The extraction and
# aggregation functions retain the original scientific table semantics.

DIMENSION_PATTERN = re.compile(r"\d+D")
EMBEDDING_DIMENSION_PATTERN = re.compile(r"_(\d+)D$")
DEFAULT_DIMENSION_DIR = "method_default"
REQUIRED_METRIC_COLUMNS = {"metric", "value"}


def dimension_sort_key(path: Path) -> tuple[int, int]:
    """Sort controlled numeric dimensions first and method_default last."""
    if DIMENSION_PATTERN.fullmatch(path.name):
        return 0, int(path.name[:-1])
    if path.name == DEFAULT_DIMENSION_DIR:
        return 1, 0
    return 2, 0


def actual_dimension_from_embedding_key(value):
    """Extract the numeric dimension from keys such as X_scgnn_128D."""
    match = EMBEDDING_DIMENSION_PATTERN.search(str(value))
    return int(match.group(1)) if match else pd.NA


def prepare_metrics_table(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    method_name: str,
    dimension: str,
    source_file: Path,
) -> pd.DataFrame:
    """Add unambiguous source metadata to one scDRBench metrics table."""
    df = df.copy()

    # Remove index columns accidentally produced by earlier CSV exports.
    unnamed_columns = [
        column for column in df.columns if str(column).startswith("Unnamed:")
    ]
    if unnamed_columns:
        df = df.drop(columns=unnamed_columns)

    missing = REQUIRED_METRIC_COLUMNS.difference(df.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"required metric columns are missing: {missing_text}")

    # In scDRBench output, 'method' is normally an obsm embedding key.
    if "method" in df.columns:
        if "embedding_key" in df.columns:
            raise ValueError(
                "both 'method' and 'embedding_key' already exist; "
                "their intended meanings are ambiguous"
            )
        df = df.rename(columns={"method": "embedding_key"})

    df["dataset"] = dataset_name
    df["method"] = method_name
    df["dimension"] = dimension
    df["dimension_mode"] = (
        "method_default"
        if dimension == DEFAULT_DIMENSION_DIR
        else "controlled"
    )

    if "embedding_key" in df.columns:
        df["actual_dimension"] = df["embedding_key"].map(
            actual_dimension_from_embedding_key
        )
    elif DIMENSION_PATTERN.fullmatch(dimension):
        df["actual_dimension"] = int(dimension[:-1])
    else:
        df["actual_dimension"] = pd.NA

    df["source_file"] = str(source_file)

    leading_columns = [
        "dataset",
        "method",
        "dimension",
        "dimension_mode",
        "actual_dimension",
        "embedding_key",
        "source_file",
    ]
    leading_columns = [column for column in leading_columns if column in df.columns]
    remaining_columns = [
        column for column in df.columns if column not in leading_columns
    ]
    return df.loc[:, leading_columns + remaining_columns]


def process_outcome_root(root_dir: Path) -> dict[str, int]:
    """Process one Outcome_real or Outcome_sim directory."""
    print("\n" + "=" * 80)
    print(f"Processing: {root_dir}")
    print("=" * 80)

    totals = {
        "found": 0,
        "loaded": 0,
        "failed": 0,
        "written": 0,
    }

    if not root_dir.exists():
        print(f"[WARNING] Directory does not exist: {root_dir}")
        return totals

    dimension_dirs = sorted(
        [
            path
            for path in root_dir.iterdir()
            if path.is_dir()
            and (
                DIMENSION_PATTERN.fullmatch(path.name)
                or path.name == DEFAULT_DIMENSION_DIR
            )
        ],
        key=dimension_sort_key,
    )

    if not dimension_dirs:
        print(f"[WARNING] No dimension folders found under {root_dir}")
        return totals

    print("Dimensions found:", ", ".join(path.name for path in dimension_dirs))

    for dimension_dir in dimension_dirs:
        dimension = dimension_dir.name
        print("\n" + "-" * 80)
        print(f"Dimension: {dimension}")
        print("-" * 80)

        output_dir = root_dir / "Outcome_metrics" / dimension
        output_dir.mkdir(parents=True, exist_ok=True)

        method_results: dict[str, list[pd.DataFrame]] = {}

        dataset_dirs = sorted(
            [path for path in dimension_dir.iterdir() if path.is_dir()],
            key=lambda path: path.name,
        )

        for dataset_dir in dataset_dirs:
            dataset_name = dataset_dir.name
            method_dirs = sorted(
                [path for path in dataset_dir.iterdir() if path.is_dir()],
                key=lambda path: path.name,
            )

            for method_dir in method_dirs:
                method_name = method_dir.name
                metrics_file = method_dir / "metrics.csv"

                if not metrics_file.is_file():
                    # Direct cli.py runs keep the dataset prefix; the Bash
                    # batch runner renames that same file to metrics.csv.
                    candidates = sorted(method_dir.glob("*_metrics.csv"))
                    if not candidates:
                        continue
                    if len(candidates) != 1:
                        totals["failed"] += 1
                        print(f"[ERROR] Ambiguous metrics files: {method_dir}")
                        continue
                    metrics_file = candidates[0]

                totals["found"] += 1
                print(f"Found: {dimension} | {dataset_name} | {method_name}")

                try:
                    raw_df = pd.read_csv(metrics_file)
                    if raw_df.empty:
                        raise ValueError("metrics.csv contains no data rows")

                    prepared_df = prepare_metrics_table(
                        raw_df,
                        dataset_name=dataset_name,
                        method_name=method_name,
                        dimension=dimension,
                        source_file=metrics_file,
                    )
                    method_results.setdefault(method_name, []).append(prepared_df)
                    totals["loaded"] += 1
                except Exception as error:
                    totals["failed"] += 1
                    print(
                        "[ERROR] Failed to process:\n"
                        f"        {metrics_file}\n"
                        f"        Error: {type(error).__name__}: {error}"
                    )

        if not method_results:
            print(f"[WARNING] No metrics files were successfully loaded for {dimension}")
            continue

        print("\nSaving merged files:")

        for method_name, df_list in sorted(method_results.items()):
            merged_df = pd.concat(df_list, ignore_index=True, sort=False)
            output_file = output_dir / f"{method_name}_{dimension}_metrics.csv"

            merged_df.to_csv(output_file, index=False, encoding="utf-8-sig")
            totals["written"] += 1

            dataset_count = merged_df["dataset"].nunique()
            print(
                f"  {method_name:<20} "
                f"{dataset_count:>3} datasets, "
                f"{len(merged_df):>4} rows -> {output_file}"
            )

    print("\nCompleted:")
    print(root_dir)
    print(
        "Summary: "
        f"found={totals['found']}, "
        f"loaded={totals['loaded']}, "
        f"failed={totals['failed']}, "
        f"merged_files={totals['written']}"
    )
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", required=True, type=Path,
                        help="Batch result roots containing 2D/, 20D/, or method_default/.")
    args = parser.parse_args(argv)
    missing = [str(p) for p in args.roots if not p.is_dir()]
    if missing:
        parser.error("Result roots do not exist: " + ", ".join(missing))
    overall = {"found": 0, "loaded": 0, "failed": 0, "written": 0}

    for outcome_root in args.roots:
        result = process_outcome_root(outcome_root)
        for key in overall:
            overall[key] += result[key]

    print("\n" + "=" * 80)
    print(
        "ALL DONE: "
        f"found={overall['found']}, "
        f"loaded={overall['loaded']}, "
        f"failed={overall['failed']}, "
        f"merged_files={overall['written']}"
    )
    print("=" * 80)

    return 1 if overall["failed"] or not overall["loaded"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
