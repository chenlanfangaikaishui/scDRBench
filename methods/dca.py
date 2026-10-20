"""DCA adapter."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from anndata import AnnData
from sklearn.decomposition import PCA

from ._utils import (
    find_first_existing,
    load_embedding_file,
    package_version,
    run_command,
    selected_gene_count,
    store_embedding,
    write_counts_csv,
)


def run_dca(
    adata: AnnData,
    output_dir: str,
    counts_layer: str = "counts",
    n_components: int = 2,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_dca",
    seed: int = 2025,
    dca_command: Union[str, Sequence[str]] = "dca",
    run_external: bool = True,
    denoised_path: Optional[str] = None,
    embedding_path: Optional[str] = None,
    copy: bool = False,
    command_extra_args: Optional[Sequence[str]] = None,
) -> AnnData:
    """
    Run DCA through its CLI and store a PCA embedding of the denoised matrix.

    If embedding_path is provided, that embedding is loaded directly. Otherwise,
    the adapter searches for common DCA denoised matrix filenames and applies PCA
    to produce a benchmark-compatible low-dimensional representation.
    """
    out = adata.copy() if copy else adata
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    input_csv = os.path.join(output_dir, "input_counts.csv")
    write_counts_csv(
        out,
        input_csv,
        layer=counts_layer,
        hvg_only=hvg_only,
        hvg_key=hvg_key,
        cells_as_rows=False,
    )

    runtime = 0.0
    if run_external:
        start = time.time()
        cmd = list(dca_command) if isinstance(dca_command, (list, tuple)) else [dca_command]
        cmd.extend([input_csv, output_dir])
        if command_extra_args:
            cmd.extend(command_extra_args)
        run_command(cmd, log_path=os.path.join(output_dir, "dca.log"))
        runtime = time.time() - start

    if embedding_path is not None:
        embedding = load_embedding_file(embedding_path, expected_rows=out.n_obs)
    else:
        candidate = denoised_path or find_first_existing(
            [
                os.path.join(output_dir, "mean.tsv"),
                os.path.join(output_dir, "mean.csv"),
                os.path.join(output_dir, "denoised.tsv"),
                os.path.join(output_dir, "denoised.csv"),
                os.path.join(output_dir, "recon.tsv"),
                os.path.join(output_dir, "recon.csv"),
            ]
        )
        if candidate is None:
            raise FileNotFoundError(
                "DCA finished, but no embedding_path or denoised output was found. "
                "Pass embedding_path or denoised_path explicitly."
            )
        sep = "\t" if Path(candidate).suffix.lower() in {".tsv", ".txt"} else ","
        denoised = pd.read_csv(candidate, index_col=0, sep=sep)
        if denoised.shape[0] != out.n_obs and denoised.shape[1] == out.n_obs:
            denoised = denoised.T
        if denoised.shape[0] != out.n_obs:
            raise ValueError(f"DCA denoised matrix has {denoised.shape[0]} rows, expected {out.n_obs}.")
        embedding = PCA(n_components=n_components, random_state=seed).fit_transform(
            np.asarray(denoised.values, dtype=np.float32)
        )

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="DCA",
        runtime=runtime,
        expected_dims=n_components,
        params={
            "counts_layer": counts_layer,
            "n_components": n_components,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "seed": seed,
            "version": package_version("dca"),
            "compute_device": "CPU",
            "output_dir": output_dir,
            "run_external": run_external,
            "dca_command": dca_command,
            "denoised_path": denoised_path,
            "embedding_path": embedding_path,
        },
    )
    return out
