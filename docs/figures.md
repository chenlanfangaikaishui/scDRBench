# Figure reproduction guide

Read together with README.md. The source registry below was extracted from the actual
plotting module, not inferred from its filename or the historical plotting transcript.
Standard figures export `.svg`, `.pdf`, `.png` through `save_figure` (normally 400 dpi).

| CLI figure ID | Registry output stem | Analysis family |
|---|---|---|
| `rank_2d` | `candidate_1_2D_rank_overview` | performance |
| `rank_20d` | `candidate_1_20D_rank_overview` | performance |
| `raw_2d` | `candidate_2_2D_raw_metric_panels` | performance |
| `raw_20d` | `candidate_2_20D_raw_metric_panels` | performance |
| `dimension` | `candidate_3_dimension_sensitivity` | performance |
| `tradeoff` | `candidate_4_structure_biology_tradeoff` | performance |
| `native` | `candidate_5_native_default_rank_overview` | performance |
| `bars_2d` | `dataset_bars_2D` | performance |
| `bars_20d` | `dataset_bars_20D` | performance |
| `bars_default` | `dataset_bars_method_default` | performance |
| `sim_heatmap_2d` | `simulated_heatmap_2D_raw_metrics` | performance |
| `sim_heatmap_20d` | `simulated_heatmap_20D_raw_metrics` | performance |
| `sim_heatmap_default` | `simulated_heatmap_native_default_raw_metrics` | performance |
| `compute_real` | `candidate_6_real_data_computational_efficiency` | compute |
| `compute_real_supp` | `supp_real_data_computational_efficiency_20D_32D_50D` | compute |
| `runtime_scaling` | `candidate_7_runtime_scalability` | compute |
| `memory_scaling` | `candidate_8_memory_scalability` | compute |
| `runtime_scaling_supp` | `supp_runtime_scalability_20D_32D_50D` | compute |
| `memory_scaling_supp` | `supp_memory_scalability_20D_32D_50D` | compute |
| `seed_distribution` | `seed_stability_raw_metric_distributions` | stability |
| `seed_rank_consistency` | `seed_stability_rank_consistency` | stability |
| `hp_profiles` | `hp_profile` | hyperparameter |

## Dynamic naming and companion data

- `tradeoff` produces separate `_2D` and `_20D` exports.
- Dataset bars add scenario-family/group suffixes as determined by `plot_dataset_bars`;
  each actual figure has a matching `_source_data.csv`.
- Simulation heatmaps export their matched scenario/metric source table alongside figures.
- Selecting runtime_scaling and memory_scaling together produces
  `simulated_computational_scalability`; the corresponding supplementary pair uses `_supp`.
- Seed distributions use `seed_stability_raw_metric_distributions_<n>D_<dataset>` and a
  native-scGNN stem. Rank consistency writes `seed_stability_rank_consistency` plus
  method-rank-per-seed and seed-pair-correlation CSVs.
- OFAT response stems are `hp_profile_<n>D_<method>_<parameter>`, with per-profile source
  data, `hyperparameter_profile_index.csv` and full `hyperparameter_response_profiles_source_data.csv`.
- `--write-source-data` produces `scdrbench_candidate_figures_source_data.csv` and
  `scdrbench_hierarchical_rank_scores.csv`. Native analysis also exports
  `scdrbench_native_default_metric_rank_scores.csv`, `scdrbench_native_default_dimensions.csv`,
  and `scdrbench_native_default_rank_scores.csv`.
- Composite mode uses `combined_<id>..._sim_real` stems, PDF/vector assembly, companion
  PNG/SVG and provenance metadata; its options are separate from `--figures`.

## Input contracts

Performance: `--input-root` must be a single real OR simulated `Outcome_metrics/` root
containing comparison-layer subdirectories and merged `*_metrics.csv`. Required columns
are dataset, method, dimension, metric and value. The extractor creates those columns.
First directory components define `source_group`, so pointing at a dimension subdirectory
can silently invalidate the intended rank grouping. Nonfinite/missing metric rows are
not valid ranking evidence. Duplicate key rows are warned and first-occurrence deduplicated;
do not intentionally combine repeated attempts without specifying an aggregation design.

Stability: the manifest, long table and summary must agree and cover the prescribed paper
dataset IDs/seeds. This mode is intentionally not a generic arbitrary-toy-data plotter.
Hyperparameter: likewise validates the five prescribed dataset IDs/order and the OFAT plan.
The toy studies in examples/ are runnable, but their summary CSVs should be inspected directly.

Compute: select explicit nonoverlapping run-level resource files. Specify time/memory
columns and units. `_mb` fields in scDRBench logs mean MiB; plotted output converts to GB.
Methods, dimensions, status, duplicates and available simulation controls are checked.
No GPU VRAM is inferred from RSS. Method-stage and end-to-end measurements are different scopes.

## Additional source-backed examples

```bash
python plot_scdrbench_nature_styles.py --input-root results/real/Outcome_metrics --output-dir figures/real_bars --analysis-type performance --data-type real --figures bars_2d bars_20d bars_default --bar-metrics ARI silhouette EMD trustworthiness
python plot_scdrbench_nature_styles.py --analysis-type hyperparameter --input-root results/hp/summary --sensitivity-plan-json results/hp/sensitivity_plan_resolved.json --output-dir figures/hp_scgnn --figures hp_profiles --hp-filter-methods scgnn --hp-filter-parameters regu_epochs --hp-filter-dimensions 128D
python -m pip install pymupdf
python plot_scdrbench_nature_styles.py --analysis-type composite --real-input-root results/real/Outcome_metrics --sim-input-root results/simulated/Outcome_metrics --output-dir figures/combined --combine-figures rank_all raw_2d --composite-width-mm 180 --composite-dpi 600
```

The generic main `cli.py plot` generates embedding grids and simple metric/rank figures
from completed h5ad files. It is separate from the publication plotter and cannot substitute
for the hierarchical paper ranking pipeline. Figure IDs identify analysis families;
assign manuscript figure numbers when assembling the selected outputs.
