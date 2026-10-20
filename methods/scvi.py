"""scVI adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Optional, Union

import numpy as np
from anndata import AnnData

from ._utils import get_layer_matrix, load_embedding_file, package_version, require_package, run_command, selected_gene_count, store_embedding


def _write_external_input_h5ad(adata: AnnData, path: str) -> None:
    """Write a minimal h5ad for external scVI without raw/_index conflicts."""
    tmp = adata.copy()
    tmp.raw = None
    for frame in (tmp.obs, tmp.var):
        if "_index" in frame.columns:
            del frame["_index"]
    tmp.write_h5ad(path)


def run_scvi(
    adata: AnnData,
    counts_layer: str = "counts",
    n_latent: int = 10,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_scvi",
    seed: int = 2025,
    n_layers: int = 2,
    dropout_rate: float = 0.1,
    gene_likelihood: str = "nb",
    max_epochs: Optional[int] = None,
    accelerator: Optional[str] = None,
    devices: Union[int, str] = 1,
    batch_key: Optional[str] = None,
    train_kwargs: Optional[dict] = None,
    python_executable: Optional[str] = None,
    output_dir: Optional[str] = None,
    copy: bool = False,
) -> AnnData:
    """Train scVI on HVG raw counts from adata.layers[counts_layer]."""
    out = adata.copy() if copy else adata
    if python_executable is not None:
        output_dir = str(output_dir or os.path.join(os.getcwd(), "external", "scvi"))
        os.makedirs(output_dir, exist_ok=True)
        input_path = os.path.join(output_dir, "scvi_input.h5ad")
        embedding_path = os.path.join(output_dir, "scvi_embedding.npy")
        params_path = os.path.join(output_dir, "scvi_params.json")
        _write_external_input_h5ad(out, input_path)

        runner = Path(__file__).with_name("_run_scvi_external.py")
        cmd = [
            python_executable,
            str(runner),
            "--method",
            "scvi",
            "--input-h5ad",
            input_path,
            "--embedding-out",
            embedding_path,
            "--params-out",
            params_path,
            "--counts-layer",
            counts_layer,
            "--hvg-key",
            hvg_key,
            "--n-latent",
            str(n_latent),
            "--seed",
            str(seed),
            "--devices",
            str(devices),
            "--n-layers",
            str(n_layers),
            "--dropout-rate",
            str(dropout_rate),
            "--gene-likelihood",
            gene_likelihood,
        ]
        if hvg_only:
            cmd.append("--hvg-only")
        if batch_key is not None:
            cmd.extend(["--batch-key", batch_key])
        if accelerator is not None:
            cmd.extend(["--accelerator", accelerator])
        if max_epochs is not None:
            cmd.extend(["--max-epochs", str(max_epochs)])

        runtime = run_command(cmd, log_path=os.path.join(output_dir, "scvi.log"))
        embedding = load_embedding_file(embedding_path, expected_rows=out.n_obs)
        with open(params_path, "r", encoding="utf-8") as handle:
            params = json.load(handle)
        params.update(
            {
                "python_executable": python_executable,
                "output_dir": output_dir,
                "run_external": True,
            }
        )
        store_embedding(
            out,
            key=obsm_key,
            embedding=embedding,
            method="scVI",
            runtime=runtime,
            expected_dims=n_latent,
            params=params,
        )
        return out

    scvi = require_package("scvi", "scvi-tools")
    torch = require_package("torch")

    get_layer_matrix(out, counts_layer)
    if hvg_only:
        if hvg_key not in out.var:
            raise KeyError(f"adata.var['{hvg_key}'] is missing. Run select_hvg() first.")
        hvg_mask = np.asarray(out.var[hvg_key]).astype(bool)
        if hvg_mask.sum() == 0:
            raise ValueError(f"adata.var['{hvg_key}'] contains zero selected genes.")
        train_adata = out[:, hvg_mask].copy()
    else:
        train_adata = out.copy()
    train_adata.var_names_make_unique()

    scvi.settings.seed = seed
    if accelerator is None:
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    setup_kwargs = {"layer": counts_layer}
    if batch_key is not None:
        setup_kwargs["batch_key"] = batch_key
    scvi.model.SCVI.setup_anndata(train_adata, **setup_kwargs)

    model = scvi.model.SCVI(
        train_adata,
        n_layers=n_layers,
        n_latent=n_latent,
        dropout_rate=dropout_rate,
        gene_likelihood=gene_likelihood,
    )

    kwargs = dict(train_kwargs or {})
    if max_epochs is not None:
        kwargs["max_epochs"] = max_epochs
    kwargs.setdefault("accelerator", accelerator)
    kwargs.setdefault("devices", devices)

    start = time.time()
    model.train(**kwargs)
    runtime = time.time() - start
    embedding = model.get_latent_representation()

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="scVI",
        runtime=runtime,
        expected_dims=n_latent,
        params={
            "counts_layer": counts_layer,
            "n_latent": n_latent,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "n_layers": n_layers,
            "dropout_rate": dropout_rate,
            "gene_likelihood": gene_likelihood,
            "seed": seed,
            "version": package_version("scvi-tools"),
            "torch_version": package_version("torch"),
            "batch_key": batch_key,
            "accelerator": accelerator,
            "compute_device": accelerator.upper(),
            "devices": devices,
            "max_epochs": max_epochs,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "run_external": False,
        },
    )
    return out
