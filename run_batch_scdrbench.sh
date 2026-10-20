#!/usr/bin/env bash
set -u
set -o pipefail

# Batch runner for scDRBench.
#
# Output layout:
#   ${OUTPUT_ROOT}/${dim}D/${dataset_name}/
#
# Example:
#   INPUT_DIR="/absolute/path/to/h5ad" \
#   OUTPUT_ROOT="/absolute/path/to/results" \
#   METHODS="pca tsne phate umap pacmap localpacmap scvi ldvae cellvgae" \
#   DIMS="2" \
#   LABEL_KEY="labels" \
#   bash run_batch_scdrbench.sh

INPUT_DIR="${INPUT_DIR:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
METHODS="${METHODS:-cellvgae}"
DIMS="${DIMS:-}"
HVG="${HVG:-2000}"
LABEL_KEY="${LABEL_KEY:-}"
DATA_TYPE="${DATA_TYPE:-realdata}"
SEED="${SEED:-2025}"
METRIC_SAMPLE="${METRIC_SAMPLE:-1000}"
COMPUTE_MODE="${COMPUTE_MODE:-auto}"
MODE="${MODE:-benchmark}"
METRICS="${METRICS:-pairwise_distance_spearman EMD ARI silhouette trustworthiness_continuity}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TIME_BIN="${TIME_BIN:-/usr/bin/time}"
RUN_ID="${RUN_ID:-$(date '+%Y%m%d_%H%M%S')_$$}"

# Resolve the entry point from this script, independently of the caller's cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$TIME_BIN" ]; then
  echo "ERROR: GNU time was not found or is not executable: $TIME_BIN"
  echo "Set TIME_BIN to the GNU time executable (for example /usr/bin/time)."
  exit 1
fi

standardize_outputs() {
  local outdir="$1"
  local src

  src="$(find "$outdir" -maxdepth 1 -name "*_with_embeddings.h5ad" | head -n 1)"
  if [ -n "$src" ] && [ "$(basename "$src")" != "with_embeddings.h5ad" ]; then
    mv -f "$src" "${outdir}/with_embeddings.h5ad"
  fi

  src="$(find "$outdir" -maxdepth 1 -name "*_metrics.csv" | head -n 1)"
  if [ -n "$src" ] && [ "$(basename "$src")" != "metrics.csv" ]; then
    mv -f "$src" "${outdir}/metrics.csv"
  fi

  src="$(find "$outdir" -maxdepth 1 -name "*_dimred_params.csv" | head -n 1)"
  if [ -n "$src" ] && [ "$(basename "$src")" != "dimred_params.csv" ]; then
    mv -f "$src" "${outdir}/dimred_params.csv"
  fi
}

if [ -z "$INPUT_DIR" ]; then
  echo "ERROR: INPUT_DIR is required."
  echo "Example:"
  echo '  INPUT_DIR="/path/to/h5ad_dir" OUTPUT_ROOT="/path/to/scdrbench_outcome" bash run_batch_scdrbench.sh'
  exit 1
fi

if [ ! -d "$INPUT_DIR" ]; then
  echo "ERROR: INPUT_DIR does not exist: $INPUT_DIR"
  exit 1
fi

if [ -z "$OUTPUT_ROOT" ]; then
  echo "ERROR: OUTPUT_ROOT is required. Use a new result directory."
  exit 1
fi

if ! find "$INPUT_DIR" -maxdepth 1 \( -name "*.h5ad" -o -name "*.h5ad.h5" \) -print -quit | grep -q .; then
  echo "ERROR: No .h5ad or .h5ad.h5 inputs found in $INPUT_DIR"
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"
RUNTIME_LOG="${OUTPUT_ROOT}/batch_resource_usage_${RUN_ID}.tsv"
RESOURCE_HEADER="dataset\tn_cells\tdim\tmethod\tstatus\tstart_time\tend_time\telapsed_sec\tpeak_rss_mb\tinput_file\toutput_dir"
echo -e "$RESOURCE_HEADER" > "$RUNTIME_LOG"
METHOD_RUNTIME_LOG="${OUTPUT_ROOT}/batch_method_resource_usage_${RUN_ID}.tsv"
METHOD_RESOURCE_HEADER="dataset\tn_cells\tn_genes\tn_hvg\tmethod\tdim\tstatus\tstart_time\tend_time\tmethod_elapsed_sec\tmethod_start_tree_rss_mb\tmethod_peak_tree_rss_mb\tmethod_peak_tree_rss_increment_mb\tmonitor_scope\tsample_interval_sec\terror_type\terror_message"
echo -e "$METHOD_RESOURCE_HEADER" > "$METHOD_RUNTIME_LOG"

echo "INPUT_DIR    = $INPUT_DIR"
echo "OUTPUT_ROOT  = $OUTPUT_ROOT"
echo "METHODS      = $METHODS"
echo "DIMS         = $DIMS"
echo "HVG          = $HVG"
echo "LABEL_KEY    = $LABEL_KEY"
echo "DATA_TYPE    = $DATA_TYPE"
echo "COMPUTE_MODE = $COMPUTE_MODE"
echo "MODE         = $MODE"
echo

if [[ -z "${DIMS//[[:space:],]/}" ]]; then
  DIM_RUNS=("default")
else
  read -r -a DIM_RUNS <<< "${DIMS//,/ }"
fi

find "$INPUT_DIR" -maxdepth 1 \( -name "*.h5ad" -o -name "*.h5ad.h5" \) -print0 |
while IFS= read -r -d '' input_file; do
  filename="$(basename "$input_file")"
  dataset="${filename%.h5ad.h5}"
  dataset="${dataset%.h5ad}"
  n_cells="$("$PYTHON_BIN" -c 'import anndata as ad, sys; print(ad.read_h5ad(sys.argv[1], backed="r").n_obs)' "$input_file" 2>/dev/null || true)"
  if [[ ! "$n_cells" =~ ^[0-9]+$ ]]; then
    n_cells="NA"
  fi

  # Each input dataset gets its own timestamped record.  The timestamp prevents
  # an earlier benchmark record from being overwritten by a later run.
  DATASET_RESOURCE_LOG="${OUTPUT_ROOT}/${dataset}_resource_usage_${RUN_ID}.tsv"
  echo -e "$RESOURCE_HEADER" > "$DATASET_RESOURCE_LOG"
  DATASET_METHOD_RESOURCE_LOG="${OUTPUT_ROOT}/${dataset}_method_resource_usage_${RUN_ID}.tsv"
  echo -e "$METHOD_RESOURCE_HEADER" > "$DATASET_METHOD_RESOURCE_LOG"

  for dim_token in "${DIM_RUNS[@]}"; do
    if [[ "$dim_token" == "default" ]]; then
      dim_dir="method_default"
      dim_display="method-default"
      dim_log="default"
      dim_args=()
    else
      dim_dir="${dim_token}D"
      dim_display="${dim_token}D"
      dim_log="$dim_token"
      dim_args=(--dims "$dim_token")
    fi

    # Run each method in its own process so GNU time reports resources for that
    # method only, rather than the aggregate of every method in METHODS.
    for method in ${METHODS//,/ }; do
      outdir="${OUTPUT_ROOT}/${dim_dir}/${dataset}/${method}"
      if [ -d "$outdir" ] && [ -n "$(find "$outdir" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
        echo "ERROR: Refusing to overwrite nonempty run directory: $outdir"
        exit 1
      fi
      mkdir -p "$outdir"
      logfile="${outdir}/run.log"

      echo "========================================"
      echo "Dataset: $dataset"
      echo "Dim:     ${dim_display}"
      echo "Method:  $method"
      echo "Input:   $input_file"
      echo "Output:  $outdir"

      start_time="$(date '+%F %T')"
      label_args=()
      if [ -n "$LABEL_KEY" ]; then
        label_args=(--label-key "$LABEL_KEY")
      fi

      time_report="${outdir}/.${dataset}_${dim_log}_${method}_${RUN_ID}_gnu_time.txt"
      if "$TIME_BIN" -f $'elapsed_sec=%e\npeak_rss_kb=%M' -o "$time_report" \
        "$PYTHON_BIN" "$SCRIPT_DIR/cli.py" run \
        --input "$input_file" \
        --output "$outdir" \
        --methods "$method" \
        "${dim_args[@]}" \
        --hvg "$HVG" \
        "${label_args[@]}" \
        --data-type "$DATA_TYPE" \
        --seed "$SEED" \
        --metric-sample "$METRIC_SAMPLE" \
        --create-counts-if-missing \
        --metrics "$METRICS" \
        --mode "$MODE" \
        --compute-mode "$COMPUTE_MODE" \
        $EXTRA_ARGS \
        > "$logfile" 2>&1
      then
        status="success"
        standardize_outputs "$outdir"
        echo "Status: success"
      else
        status="failed"
        echo "Status: failed. See log: $logfile"
      fi

      end_time="$(date '+%F %T')"
      elapsed="$(awk -F= '$1 == "elapsed_sec" {print $2}' "$time_report" 2>/dev/null | tail -n 1)"
      peak_rss_kb="$(awk -F= '$1 == "peak_rss_kb" {print $2}' "$time_report" 2>/dev/null | tail -n 1)"
      elapsed="${elapsed:-NA}"
      if [[ "$peak_rss_kb" =~ ^[0-9]+$ ]]; then
        peak_rss_mb="$(awk -v kb="$peak_rss_kb" 'BEGIN {printf "%.2f", kb / 1024}')"
      else
        peak_rss_mb="NA"
      fi
      resource_row="${dataset}\t${n_cells}\t${dim_log}\t${method}\t${status}\t${start_time}\t${end_time}\t${elapsed}\t${peak_rss_mb}\t${input_file}\t${outdir}"
      echo -e "$resource_row" >> "$RUNTIME_LOG"
      echo -e "$resource_row" >> "$DATASET_RESOURCE_LOG"
      method_resource_file="${outdir}/method_resource_usage.tsv"
      if [[ -f "$method_resource_file" ]]; then
        tail -n +2 "$method_resource_file" >> "$METHOD_RUNTIME_LOG"
        tail -n +2 "$method_resource_file" >> "$DATASET_METHOD_RESOURCE_LOG"
      fi
      rm -f -- "$time_report"
    done
  done
done
batch_status=$?
if [ "$batch_status" -ne 0 ]; then
  exit "$batch_status"
fi

echo
echo "Batch finished."
echo "End-to-end runtime and peak-memory log: $RUNTIME_LOG"
echo "Method-stage runtime and peak-memory log: $METHOD_RUNTIME_LOG"
echo "Per-dataset end-to-end logs are named: <input_dataset>_resource_usage_${RUN_ID}.tsv"
echo "Per-dataset method-stage logs are named: <input_dataset>_method_resource_usage_${RUN_ID}.tsv"
if awk -F '\t' 'NR > 1 && $5 == "failed" { failed = 1 } END { exit !failed }' "$RUNTIME_LOG"; then
  echo "One or more methods failed; inspect the resource log and individual run.log files."
  exit 1
fi
