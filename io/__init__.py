"""Input/output helpers for scDRBench.

When this project is packaged as scdrbench, import these as scdrbench.io.*.
Avoid bare `import io` because Python also has a standard-library io module.
"""

from .read import read_h5ad, read_count_matrix, read_input
from .write import write_h5ad, write_metrics, write_params, export_obsm
from .format_convert import csv_to_h5ad, h5ad_to_csv, export_method_matrix

__all__ = [
    "read_h5ad",
    "read_count_matrix",
    "read_input",
    "write_h5ad",
    "write_metrics",
    "write_params",
    "export_obsm",
    "csv_to_h5ad",
    "h5ad_to_csv",
    "export_method_matrix",
]
