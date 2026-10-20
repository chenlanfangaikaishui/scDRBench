# CellVGAE implementation, fixes and provenance

This document describes the CellVGAE graph correction, compatibility measures and
framework adaptations used by scDRBench, with source evidence and validation scope.

## Source evidence and verification status

- Official source: [davidbuterez/CellVGAE](https://github.com/davidbuterez/CellVGAE).
- Pinned reference: commit `9fe1e5f13bb2ceeaf7d7333862148082f3309725`, `cellvgae/__main__.py`.
  Source blob: `cee19dd8180410fd3312ea21e130d734226d09a4`. The reference snapshot is retained as
  [evidence/cellvgae_upstream___main__.py.txt](evidence/cellvgae_upstream___main__.py.txt),
  SHA-256 `fb1e3822d87db06a5e5fca0631e5a821d2351c2a8b136688ecbce2f95a820458`. The pinned setup.py confirms version 0.0.1b4 and MIT licensing.
- The local directory has no Git repository/history. Its earlier `.before_scanpy_knn`
  adapter and `.cellvgae_fix_backups/20261009_auto_graph_fix` are direct before/after evidence.
  Their source hashes are listed below. Backup directory names and the old validation
  document support a recorded 2026-10-09 change, but do not independently establish an
  actual deployment date or which source generated any particular paper figure.
- The supplied historical validation note reports 13 graph/CLI tests and related tests;
  those statements are historical records. Current audit execution is independently
  reported in repository_validation.md. No real CellVGAE training was run here.

## Confirmed issues and modifications

### 1. Bug Fix: distance values used as destination cell IDs

Upstream location: `_prepare_graphs`, line 162; the defective
distance-to-neighbor assignment is line 169.
The Scanpy branch constructs an integer array initialized to -1, assigns distance values
to it and then treats each value as a node ID. This can truncate distances, generate
incorrect edges/self-edge exclusions and potentially invalid graph endpoints. Successful
training alone does not show the graph was correct.

Before (verified upstream source):

```python
neighbors = np.full(distances.shape, fill_value=-1)
neighbors[np.nonzero(distances)] = distances[np.nonzero(distances)]
# Later: pair = (str(i), str(neighbors[i][j]))
```

After: `methods/_cellvgae_graph_fix.py::corrected_scanpy_graph`, line
43, specifically the sparse row/column extraction
at line 57 and edge construction at line 72:

```python
rows, cols, values = distances.row, distances.col, distances.data
keep = rows != cols
edges = [(str(int(i)), str(int(j))) for i, j in zip(rows[keep], cols[keep])]
```

The function preserves Scanpy search arguments (`k+1`, graph_n_pcs, graph_metric, knn,
copy), combines duplicate sparse entries, removes explicit zeros/self-edges, checks
finite/nonnegative distances and rejects empty graphs. Sparse construction also avoids
two dense N×N allocations. These choices can change graph structure and resource use;
they are not evidence of numerical equivalence with the defective graph.

Validation: existing graph tests check known small graph cell IDs, duplicate/zero/self
edges, invalid/empty inputs and unchanged search argument routing. CLI integration tests
use a synthetic external package. See current test coverage in repository_validation.md.
Effect: embeddings, downstream metrics and runtime/RAM may change for affected Scanpy runs.

### 2. Bug Fix: optional distance cutoff computed from indices

Upstream `_prepare_graphs`, line 180:

```python
cutoff = np.mean(np.nonzero(distances), axis=None) + float(args['graph_distance_cutoff_num_stds']) * np.std(np.nonzero(distances), axis=None)
```

`np.nonzero` returns indices, not edge distances. The correction uses non-self nonzero
distance values and the original strict `< cutoff` rule:

```python
valid = values[keep]
cutoff = float(valid.mean() + factor * valid.std())
keep &= values < cutoff
```

Correction location: `corrected_scanpy_graph`, line 67.
Validation: `GraphTests.test_cutoff_uses_distance_values`. The default upstream cutoff
factor is zero (disabled); this defect affects runs where the cutoff is enabled, whereas
the destination-ID defect affects the normal Scanpy branch without a cutoff as well.
The runtime correction delegates non-Scanpy graph types unchanged. No claim is made that
Faiss/PKNN paths are repaired by this patch.

### 3. Compatibility Fix: sparse `.A` and SciPy environment

Upstream line 165 densifies via sparse `.A`, an API not
available in newer SciPy stacks. The supplied before/after freeze files confirm a
SciPy change 1.15.3 → 1.13.1; the release retains `requirements-cellvgae.txt` with 1.13.1.
The current corrected branch uses `tocsr/tocoo` and avoids `.A` entirely.

Confirmed: version pin difference and `.A` usage in the pinned upstream source.
**Unable to verify:** the precise original installed-package traceback,
whether a separate site-packages edit was ever made, the exact date of that edit and
whether it resolved a full historical training run. Paired freeze files prove package
versions changed, not that all graph/embedding results are equivalent.

### 4. Framework Adaptation: one corrected runtime entry for seeded/unseeded calls

`methods/_run_cellvgae_seeded.py::main`, line 17, imports the
installed module, applies `install_runtime_fix`, compiles its verified CLI main guard
and executes that body in the same module globals. A normal runpy/module reload would
redefine `_prepare_graphs` and lose the replacement. The installed package is not edited.

Before the recorded auto-graph change, ordinary calls could use `python -m cellvgae`
and the seeded launcher used a different dispatch route; see the preserved launcher/
adapter diffs. Now both calls pass through the correction. Package versions other than
0.0.1b4 and unsupported CLI/function layouts are rejected rather than silently patched.

With an explicit seed it initializes Python random, NumPy and Torch (including CUDA seed
calls), and the adapter sets PYTHONHASHSEED. Without an explicit seed it leaves the model
RNG uncontrolled and records that fact. This is optional seed routing, not deterministic
training. Ordinary main and OFAT runs do not enable it automatically.

Validation: synthetic external-package tests cover unseeded/seeded paths, version/layout
rejection, shared globals and `--check` without training. They do not validate learned
embeddings from the actual Torch/PyG package.

### 5. Framework Adaptation / output-integrity fix: bind to this invocation

`methods/cellvgae.py::run_cellvgae`, line 18, previously
could pick the first sorted glob match for embedding output. A reused directory could
therefore select an older file. The current adapter reads the unique runtime JSON,
checks completion/correction application, loads its exact output path and rejects a
conflicting explicit embedding path. The record contains external version/interpreter,
installed-source/patch/output SHA-256, graph type/edge count, device and optional seed.

Current binding location: line 146.
Validation: stale-file and metadata regression tests. Loading an already saved embedding
(`run_external=False`) still uses a legacy import route and cannot establish that its
training used the graph correction. Prefer fresh output directories.

### 6. Framework Adaptation: dimension and ordered input contracts

The adapter writes dense counts restricted to the shared HVG candidates, with obs copied
in the original order, then passes latent_dim and verifies the returned width/row count.
With `raw_counts=True`, the official CLI retains its own normalization, HVG/KHVG
selection, MinMax scaling and graph/model preparation. The k=10, epochs=50, GAT,
two 128-unit hidden layers, head/dropout settings are configurations, not original bugs.

2D and 20D use explicit dimensions; 50D is both a requested dimension-sensitivity output
and the method-specific default. No PCA projection of a CellVGAE latent matrix is added.
`methods/_utils.py::store_embedding` rejects mismatched rows/dimensions/nonfinite values.
The official node features and graph use positional cell indices without explicit row
reordering in the reviewed path. However, a returned `.npy` has no cell IDs: positional
consistency is supported by code inspection, **not independently validated against real
training output/labels in this audit**. A row-permutation error would not be detected by
shape alone. The loader rejects mismatched row counts; it does not perform an independent
cell-ID join or verify biological labels against the positional array.

The pinned upstream source still owns model initialization (`_setup`), `_train`, optimizer,
model.eval and embedding saving. The in-memory replacement changes graph construction,
not these function bodies. Because the graph is a model input, unchanged training code
does not imply unchanged fitted models.

### 7. Provenance / resume adaptation

`run_hyperparameter_sensitivity.py::_run_metadata` adds the CellVGAE execution-file hash to
resume matching; the retained old runner backup lacks that field. This prevents old
CellVGAE runs without matching implementation provenance from being silently skipped.
The seed runner already hashes execution source. Hashes do not establish that old paper
results match unless their actual records are available.

### 8. Configuration change: earlier Faiss versus current Scanpy default

`methods/cellvgae.py.before_scanpy_knn` has `graph_type='KNN Faiss'`; the later auto-graph
backup and current adapter use `KNN Scanpy`. This is a confirmed backend/configuration
change, **not an original CellVGAE bug**. Its original rationale/deployment history is
unable to verify from the supplied files. It can change neighbors, results,
dependencies and resource use. Per-run configuration records identify the backend
used for a particular result.

## Before/after evidence hashes

| Evidence diff | Before source SHA-256 | Current source SHA-256 |
|---|---|---|
| [earlier_adapter](evidence/earlier_adapter.diff) | `4b49229f2be0535ea250b0c4e02feae9356787cfe3345e0bc99ffb1a7f649e6a` | `12521dcfb3a2565c86b26afbf3def1a9c9d1fdacbef7c1c849646ebd1577f392` |
| [auto_graph_fix_adapter](evidence/auto_graph_fix_adapter.diff) | `85013839cf42352e45dbdad204ac92d0798d25c21ca1b9793c91107b8805c8c1` | `12521dcfb3a2565c86b26afbf3def1a9c9d1fdacbef7c1c849646ebd1577f392` |
| [auto_graph_fix_launcher](evidence/auto_graph_fix_launcher.diff) | `5ff5c4a154f808c7c683e0e7ac18e77348057a187c9fae4bf828f1e1712b5199` | `40a23a8de093517c86129a3b295eedda82eee754543b88a93814628355ff9b38` |
| [auto_graph_fix_resume](evidence/auto_graph_fix_resume.diff) | `b4f77353ab379ca0d9538734ff8455e31392a43c76ce110e80db275dc71953c2` | `3a05123379ce357f08cce2f25ec7b3d2850802aaf5a779ee456aef8f63a9598a` |

The original backup files remain in the untouched local source project; the public
diffs preserve the relevant changes without distributing the entire rollback folder.

## Impact on the paper and validation scope

The manuscript results use the CellVGAE graph correction. The validation records do
not include independent matching of archived per-run source hashes and embeddings.

The verified upstream defect explains why the corrected launcher must be retained in
new reproductions. It can change graph edges and downstream results relative to the
uncorrected upstream branch; uncorrected runs should not be pooled with the corrected
paper workflow. Local regressions verify graph construction and launcher interfaces,
not learned-model numerical equality. Real training, cell-ID/order and 2/20/50D output
checks in the supported external environment were not performed during this audit.
