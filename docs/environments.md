# Environment evidence and setup

## Scope

`requirements.txt` and `environments/main.yml` target Python 3.10. Historical
`environment-locks` snapshots were captured on 2026-08-04. They document package versions;
per-run logs provide the environment and implementation provenance for individual outputs.

For publication, only private paths in the manifest and nonportable `pip @ file:///...`
build-path rows in freeze files were redacted. Scientific package pins were retained.
The original files and their checksums remain in the source audit inventory.

## CellVGAE CPU installation recipe

These commands follow the supplied `requirements-cellvgae.txt`, the recorded CPU Torch
version and upstream CellVGAE 0.0.1b4 metadata. This installation route has not been executed
as a fresh external-model environment in the release audit.

```bash
conda create -n cellvgae_env python=3.10 pip -y
conda activate cellvgae_env
python -m pip install -r requirements-cellvgae.txt
python -m pip install "torch==2.9.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-scatter torch-sparse --only-binary=:all: --find-links https://data.pyg.org/whl/torch-2.9.0+cpu.html
python -m pip install "torch-geometric==2.8.0.post1" hdbscan termcolor seaborn matplotlib umap-learn tqdm scikit-learn
python -m pip install "cellvgae==0.0.1b4" --no-deps
python -m pip check
python -c "import torch, torch_scatter, torch_sparse, torch_geometric, cellvgae; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python methods/_run_cellvgae_seeded.py --check
```

The PyG extension wheels must match Torch, CPU/CUDA build, operating system and Python.
If no matching wheel exists, stop and resolve that environment rather than assuming a
source compilation has equivalent behavior. The added dependency list above includes
the CLI's imported libraries; `pip install cellvgae --no-deps` alone is incomplete.

The SciPy pin is 1.13.1. The preserved `cellvgae-before-scipy-fix-pip-freeze.txt` differs
at SciPy 1.15.3 versus 1.13.1. That records an environment adjustment, not a live validation
of historical training. Current corrected KNN code uses `tocsr/tocoo`, not the upstream `.A`.

After setup, configure the interpreter and run doctor from the **main environment**.
Calling `python -m cellvgae` directly bypasses the scDRBench graph correction.

## scVI and LDVAE

The README fresh-install command preserves `scvi-tools==1.3.3`; the original
`requirements-scvi.txt` is otherwise broad. The captured Linux stack records torch 2.13.0,
but does not encode a CUDA wheel suffix/index. Select an appropriate Torch build on
the target device, capture
its actual version/device information and run `cli.py doctor --methods "scvi ldvae"`.

Both adapters share an external runner and use HVG raw counts. LDVAE uses `LinearSCVI`
with `max_epochs=250`, `lr=0.005`. scVI leaves `max_epochs=None` by default, delegating
training duration to its library.

## scGNN legacy stack

The source includes a vendored `scGNN-master` with an MIT license, but no `.git` metadata
or recoverable upstream commit. Keep its source hashes when recording a run.
The recorded interpreter is Python 3.6.8, Torch 1.10.2, SciPy 1.5.4, NumPy 1.19.5,
scikit-learn 0.24.2, networkx 2.5.1. The upstream `scGNN-master/requirements.txt` has
different older pins; it is retained as upstream evidence, not relabeled as the paper lock.

The existing Linux Conda base can be recreated with:

```bash
conda create -n scgnn_env --file environment-locks/scgnn-conda-explicit.txt
```

This restores only the Conda-managed packages, not the full pip-installed scientific stack.
The legacy pip stack depends on wheel availability and interpreter compatibility.
`requirements-scgnn.txt` provides installation requirements rather than an exact
restoration lock; verify imports and a small run in the target environment.

Once a compatible environment is available:

```bash
conda activate scdrbench-main
python scripts/configure_external_tools.py --scgnn-env scgnn_env --scgnn-dir "$PWD/scGNN-master" --dca-env ""
python cli.py doctor --methods scgnn --external-config external_tools.local.json
```

The adapter exports **log1p**, genes × cells CSV and supplies `--quickmode --nonsparseMode`.
Its native latent width is 128; no source or post-hoc projection is applied to force 2D/20D.

## Historical restoration versus fresh installation

Conda explicit files target `linux-64`; they cannot be directly used as Windows environment
locks. Main scientific pins are in both the recipe and supplied freeze. Old binary wheels,
external indexes and interpreter compatibility can limit restoration. A working import/API
check should be followed by a small real training test before full paper runs.

Record new working environments to a new directory, preserving the historical records:

```bash
python scripts/capture_environment.py --external-config external_tools.local.json --output results/environment_capture
```

This command captures package lists, not hardware allocation or GPU memory. Separately
record actual node hardware, job CPU/RAM allocations, thread variables and CUDA diagnostics.
The original `main_environment_info` was only a node inspection and was not published as
the definitive historical benchmark environment.
