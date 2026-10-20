# Paper data preparation

The R scripts in `reproducibility/original_R/` define the Splat simulation conditions
and real-data retrieval/QC workflow. The portable entry point below generates input
files and records the environment and checksums for each new run. Historical R/package
versions and manuscript input checksums are not included in these source records.
Source hashes are listed in [data_script_inventory.csv](data_script_inventory.csv).

## Portable entry point

The originals contain server-specific paths. Simulation `saveRDS` statements and real-data
export calls are commented out. Running the simulation original unchanged generates objects
in memory, then attempts conversion from an existing server RDS directory. Running the real
original downloads/QCs objects and defines an exporter without invoking it.

Use [scripts/prepare_paper_data.R](../scripts/prepare_paper_data.R) from the repository root:

```bash
Rscript scripts/prepare_paper_data.R --help
Rscript scripts/prepare_paper_data.R simulate --output-dir data/simulated --dry-run
Rscript scripts/prepare_paper_data.R real --output-dir data/real --dry-run
Rscript scripts/prepare_paper_data.R simulate --output-dir data/simulated
Rscript scripts/prepare_paper_data.R real --output-dir data/real
Rscript scripts/prepare_paper_data.R convert-sim --input-dir /absolute/path/to/splat_rds --output-dir data/converted_simulated
```

The wrapper parses the published R sources and evaluates their unchanged executable expressions, overriding only
the top-level `input_dir`/`output_dir` assignments. For simulation, it saves the 19 generated
objects as RDS and executes the original converter. For real data, it invokes the original
export function for all four objects. It adds environment records, output checksums and a
completion marker. It does not change QC thresholds, Splat parameters, model seeds, cell
order, annotations or count export mappings. `--dry-run` parses the sources and lists
outputs without loading packages, downloading data, generating data or creating directories.
The output directory must be new or empty; interrupted runs require a fresh output path.

The `simulate` mode retains the original script's all-condition memory footprint, including
100,000-cell objects, and also writes RDS copies. It needs substantial RAM and disk. The
`convert-sim` mode converts all `.rds` files in an existing directory, without regeneration.
Do not point it at unrelated RDS files. Real-data mode downloads all four datasets and can
also require substantial memory and network access. Full generation/download is not a quick test.

## R dependencies

Required packages are read directly from the scripts and exporter requirements:

| Task | Packages |
|---|---|
| Simulation | splatter, dplyr, SingleCellExperiment, anndataR, rhdf5 |
| Real retrieval and QC | Seurat, SingleCellExperiment, scRNAseq, Matrix, anndataR, rhdf5 |

Install compatible packages in an R/Bioconductor environment; this is a fresh installation,
not a lockfile for the historical paper environment:

```r
install.packages(c("BiocManager", "Seurat", "dplyr"))
BiocManager::install(c("splatter", "SingleCellExperiment", "scRNAseq", "anndataR", "rhdf5"))
```

The code uses Seurat's `GetAssayData(..., layer = "counts")`, so a Seurat v5-compatible
interface is required. Use a compatible Bioconductor release providing these packages;
new runs record their installed versions.
The anndataR exporter maps SCE/Seurat counts to AnnData `.X` and metadata to `.obs`/`.var`;
see its [official H5AD reference](https://anndatar.scverse.org/reference/write_h5ad.html)
and [installation instructions](https://bioconductor.org/packages/release/bioc/html/anndataR.html).
Validation coverage for R installation and H5AD export is listed in
[repository_validation.md](../repository_validation.md).

## Exact Splat design

Original base expression: `newSplatParams(seed=123456, nGenes=5000, batchCells=10000,
group.prob=c(0.2,0.2,0.2,0.2,0.2), de.prob=0.1)`. Every call uses
`splatSimulate(..., method="groups", verbose=FALSE)`. Other parameters retain the installed
Splatter defaults; record the package version and full parameter object for a new run.
All 19 conditions use the same base seed; they are not independent generation replicates.

| Varied factor | Values | H5AD stems | Conditions |
|---|---|---|---:|
| Cell types (equal group probabilities) | 3, 8, 13, 18, 23 | cluster_3, cluster_8, cluster_13, cluster_18, cluster_23 | 5 |
| Cells (`batchCells`) | 100, 1000, 5000, 50000, 100000 | Cells_100, Cells_1000, Cells_5000, Cells_50000, Cells_100000 | 5 |
| Genes (`nGenes`) | 100, 1000, 10000 | Gene_100, Gene_1000, Gene_10000 | 3 |
| DE probability (`de.prob`) | 0.01, 0.1, 0.3 | de.prob_0.01, de.prob_0.1, de.prob_0.3 | 3 |
| Dropout midpoint (`dropout.mid`) | 0.2, 0.5, 0.8 | Dropout_0.2, Dropout_0.5, Dropout_0.8 | 3 |

Dropout conditions additionally set `dropout.type="experiment"` and `dropout.shape=-1`.
The midpoint values are model parameters, not specified observed zero fractions. Apart
from the varied factor and these dropout settings, base parameters are retained. The
13-type probabilities are explicitly normalized to sum to one in the source;
its old cautionary comment does not change the actual normalized expression.

The original converter requires a SingleCellExperiment with a `counts` assay, makes
duplicate cell/gene names unique using `_dup`, maps counts to `.X`, disables duplicate
count layers and unneeded pairwise/reduced-dimension mappings, and uses gzip compression.
Cell metadata, including `Group`, is retained. Simulation cells are not subjected to the
real-data Seurat QC thresholds. Use `--label-key Group` in scDRBench.

## Real data: retrieval, QC and annotations

| Dataset | scRNAseq function and arguments | Retained reference field |
|---|---|---|
| ZilionisLung | ZilionisLungData(which="human", ensembl=FALSE, location=TRUE, filter=FALSE, legacy=FALSE) | Major.cell.type; missing and ND removed |
| BacherTCell | BacherTCellData(filtered=TRUE, ensembl=FALSE, location=TRUE, legacy=FALSE) | new_cluster_names; missing removed |
| ZeiselBrain | ZeiselBrainData(ensembl=FALSE, location=TRUE, legacy=FALSE) | level1class; missing removed |
| BunisHSPC | BunisHSPCData(filtered=TRUE, legacy=FALSE) | labels; missing removed |

The script creates Seurat objects from raw counts with no initial cell/gene filtering,
preserves cell metadata, makes cell names unique (`_dup`), replaces gene underscores with
hyphens, and makes feature names unique (`.dup`). Mitochondrial features are identified
using `^MT-` for Zilionis/Bacher, the original `featureType` annotation for Zeisel, and
the original `Symbol` annotation for Bunis.

All four datasets retain cells with **200 < detected genes < 5000**, **total counts < 25000**,
nonmissing mitochondrial percentage and **mitochondrial percentage < 20**. Reference-label
filtering then removes missing annotations (and `ND` for Zilionis). Genes must be detected
in at least three retained cells. Count/feature QC metrics are recalculated after gene
filtering; the original cell thresholds are not reapplied. No R normalization, HVG selection
or log transform is performed. The Python benchmark subsequently applies its documented
HVG/log1p/reference procedures.

The four H5AD names are `BunisHSPC_seurat.h5ad`, `ZeiselBrain_seurat.h5ad`,
`BacherTCell_seurat.h5ad`, and `ZilionisLung_seurat.h5ad`, matching the batch/study mappings.
Use the corresponding label keys above. Public dataset accessions/study DOIs are in
[README Data availability](../README.md#data-availability); source access/reuse conditions apply.

## Outputs and success checks

```text
data/simulated/
  cluster_3.h5ad ... Dropout_0.8.h5ad     # all 19 condition files
  rds/*.rds                             # original generated SCE objects
  Splat_base_parameters.csv
  R_session_before.txt
  R_session_after.txt
  R_package_versions.csv
  source_md5.csv
  h5ad_manifest.csv                      # output bytes and MD5
  SUCCESS.txt                           # written only after expected exports exist
data/real/
  BunisHSPC_seurat.h5ad ...               # four raw-count datasets
  real_dimension_summary.csv
  real_qc_diagnostics.csv
  R_session_before.txt ...               # same environment/manifest/success records
```

The `h5ad_manifest.csv` checksums describe the newly exported files; they are not a claim
of equality to historical manuscript file hashes. The completion marker verifies expected
file presence, not six downstream metrics. Inspect the benchmark's count/label audit and
metric CSVs after running scDRBench. Real/simulated files may remain in separate input
directories and use separate batch output roots before metrics extraction.

## Validation

Run `Rscript tests/test_paper_data_sources.R` for parsing, no-write dry runs, output counts
and overwrite protection. Optional `--simulate-small` generates the original `Cells_100`
condition twice and checks count equality, dimensions and labels. Both the basic checks
and this small simulation were actually run and passed: 5,000 genes × 100 cells, five
groups, identical repeated count matrices. It does not download real data or require
anndataR. Detailed historical R commands and results are retained in the
[external maintainer audit archive](release_audit_archive.md).
Full 19-condition generation, real downloads/QC and R-to-Python H5AD round trips were not
executed here; anndataR is not installed in the audit R environment.
