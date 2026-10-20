# Third-party code and dependency notices

The root MIT license applies to scDRBench-owned code only. It does not replace the
licenses or data-access conditions of dependencies and datasets.

## Distributed third-party source

- `scGNN-master/`: MIT, copyright 2020 Juexin Wang. The original `LICENCE` and source
  notices are retained. No upstream Git commit can be recovered from the supplied copy;
  release hashes identify this exact vendored snapshot. Development-reminder comments
  were removed from this copy; executable statements and license notices are unchanged. Its old benchmark archives were
  excluded, so upstream tutorials about those archives require a separate upstream download.
- `docs/evidence/cellvgae_upstream___main__.py.txt`: unmodified reference source retrieved
  from davidbuterez/CellVGAE commit `9fe1e5f13bb2ceeaf7d7333862148082f3309725`.
  It is evidence only and is not imported/executed. The upstream MIT notice, copyright
  2021 David Buterez, is retained in `docs/licenses/CellVGAE-MIT.txt`.
- Existing adapters, graph correction and launcher contain no newly vendored trained
  weights, source datasets or closed-source dependencies.

## Separately installed dependencies

| Component | Source checked | License evidence / conditions |
|---|---|---|
| CellVGAE 0.0.1b4 | [pinned source](https://github.com/davidbuterez/CellVGAE/tree/9fe1e5f13bb2ceeaf7d7333862148082f3309725) and setup metadata | MIT; preserve its notice when redistributing source |
| PHATE 1.0.11 | [versioned PyPI record](https://pypi.org/project/phate/1.0.11/) | GPL version 2; not covered/relicensed by the root MIT file |
| PaCMAP 0.8.0 / LocalMAP | [versioned PyPI record](https://pypi.org/project/pacmap/0.8.0/) | metadata lists Apache and MIT classifiers; inspect distributed license files for component-specific terms |
| scvi-tools 1.3.3 | [versioned PyPI record](https://pypi.org/project/scvi-tools/1.3.3/) | BSD-3-Clause |
| umap-learn | [maintainer distribution page](https://pypi.org/project/umap-learn/) | BSD-3-Clause declaration |
| Optional PyMuPDF | [official documentation](https://pymupdf.readthedocs.io/en/latest/about.html) | AGPL/commercial licensing; not bundled and not required for ordinary plots |

NumPy, SciPy, pandas, scikit-learn, AnnData, Scanpy, Torch/PyG and all transitive
dependencies are separately installed, not relicensed as scDRBench code. Their exact
installed license files should be retained when distributing an environment, executable
bundle or container. This source audit is not a complete license inventory of every
platform-specific/transitive dependency or a legal clearance of a combined distribution.

PyPI classifiers can be incomplete or ambiguous (as for PaCMAP); versioned package
license files take precedence. Record a resolved dependency inventory before building
a binary/container distribution. No claim that all dependencies are MIT is made.
