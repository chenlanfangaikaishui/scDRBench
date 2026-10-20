# Release information

## Implementation and provenance

The manuscript workflow uses the corrected CellVGAE Scanpy-KNN graph construction.
Details, source comparisons and validation scope are documented in
[CellVGAE implementation and fixes](CellVGAE_fixes.md).

The R scripts define the 19 simulation conditions and retrieval/QC of the four real
datasets. The portable runner writes input files, environment records and checksums.
See [data preparation](data_preparation.md).

## Data distribution

This repository distributes source code, configurations and small validation examples.
Large expression matrices and generated benchmark results are separate from the source
release. Public dataset accessions and commands for generating inputs are listed in the
[README](../README.md#data-availability).

## Running and recording analyses

Configure the required external environments, run the diagnostic command, and use a
fresh output directory for each analysis. Keep the generated parameter, environment,
metric and resource records with the results. Record actual job allocations and thread
limits when comparing runtime or memory on a shared server.

Published validation records cover small examples and interface regressions; they do
not establish numerical equality with the full manuscript benchmark. See the
[validation summary](../repository_validation.md).

## License and citation

scDRBench-owned code uses the MIT license. Third-party licenses remain applicable.
Identify the software version by repository URL and release tag or commit hash; see
[citation guidance](CITATION.md).
