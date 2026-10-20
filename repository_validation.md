# Validation summary

The records below describe software validation performed on 2026-10-16. Tests use small
examples and controlled fixtures; they are separate from the manuscript benchmark.

## Completed checks

| Check | Result and scope |
|---|---|
| Python syntax | All retained/new .py files compiled in memory; no syntax errors |
| Existing + extraction regression scripts | 15/15 script processes passed |
| CellVGAE graph/launcher regressions | 13 tests passed with real SciPy sparse graph fixtures and a synthetic external package; no learned CellVGAE model |
| Main smoke test | Actual PCA default-width 19D preprocessing/embedding/metric/h5ad/resource output passed |
| New metrics extraction tests | Batch and prefixed direct-CLI names retain values/dimensions; ambiguous files rejected |
| Quick start | Real 160×300 fixture → PCA 2D → six finite metrics → merged CSV → SVG/PDF/PNG passed |
| Seed demonstration | 10 actual PCA/t-SNE runs (2 methods × 5 seeds), fixed evaluation seed, summary and safe resume passed |
| OFAT demonstration | Three actual t-SNE perplexity levels, summary and resume passed |
| Study dry-runs | Toy manifests/plans produced without training |
| Command help | Main CLI, study runners, extractor, setup/capture tools and plotters successfully exposed interfaces |
| Figure registry | Actual plotter --list-figures succeeded, 22 figure IDs |
| pip consistency | pip check passed in the isolated scientific validation environment |
| Initial source preservation | Source/protected-file hashes matched during the original packaging audit; later comment/docstring translations are recorded separately |
| Supplemental R sources | Original and published hashes are recorded; the English-comment version preserves executable R expressions |
| R source/runner checks | Original scripts and portable runner parse; 19/4-file no-write plans and overwrite protection passed |
| Small Splat condition | Original Cells_100 base parameters: 5,000 genes × 100 cells, five groups; two generated count matrices identical |

The example PCA metrics and plot are retained in
[docs/validation/quickstart_metrics.csv](docs/validation/quickstart_metrics.csv) and
[quickstart.png](docs/validation/quickstart.png). Seed and parameter examples are also
stored under `docs/validation/`.

## Validation environments

Python checks used Windows Python 3.12.14 with NumPy 1.26.4, SciPy 1.11.4,
pandas 2.1.4, scikit-learn 1.3.2, AnnData 0.10.8, Scanpy 1.10.2,
scikit-misc 0.3.1, Matplotlib 3.8.4, h5py 3.10.0, umap-learn 0.5.7 and POT 0.9.4.
See the [environment record](docs/validation/test_environment.json) and
[package snapshot](docs/validation/test_environment_pip_freeze.txt).

R checks used R 4.4.3, Splatter 1.30.0, SingleCellExperiment 1.28.1,
Seurat 5.3.0, scRNAseq 2.20.0, Matrix 1.7.2, rhdf5 2.50.2 and dplyr 1.1.4.
These are validation environments, separate from historical benchmark snapshots.

## Coverage boundaries

- External scVI/LDVAE, CellVGAE and legacy scGNN training, and GPU execution,
  were not run in this validation environment.
- Full 19-condition generation, real-data download/QC, H5AD export, full dimension
  panels, manuscript seed/parameter experiments and all publication figure modes
  were not rerun here. Exact manuscript-number reproduction was not tested.
- Bash scripts were checked with tree-sitter-bash. Native Linux batch execution,
  GNU time and process-tree RSS monitoring were not executed in this Windows check.
- CellVGAE regressions use real SciPy sparse fixtures and a synthetic external package.
  They validate graph construction and launcher interfaces, not trained embeddings
  or cell-ID matching against historical model outputs.
- Example commands were checked against script argument definitions. This does not
  replace installation and small-run verification on the target device.

## Source and result integrity

Comment translations preserve executable expressions, with hashes recorded in
[source provenance](docs/language_changes.md). Current distributed-file checksums
are listed in [release_manifest.csv](docs/release_manifest.csv).

Small validation outputs demonstrate software operation and are not manuscript results.
Historical validation commands and logs are retained in the
[maintainer archive](docs/release_audit_archive.md).
