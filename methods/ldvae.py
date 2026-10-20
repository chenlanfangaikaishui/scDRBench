"""LDVAE/LinearSCVI adapter."""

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
    """Write a minimal h5ad for external LDVAE without raw/_index conflicts."""
    tmp = adata.copy()
    tmp.raw = None
    for frame in (tmp.obs, tmp.var):
        if "_index" in frame.columns:
            del frame["_index"]
    tmp.write_h5ad(path)


def run_ldvae(
    adata: AnnData,
    counts_layer: str = "counts",
    n_latent: int = 10,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_ldvae",
    seed: int = 2025,
    max_epochs: int = 250,
    lr: float = 5e-3,
    check_val_every_n_epoch: int = 10,
    accelerator: Optional[str] = None,
    devices: Union[int, str] = 1,
    batch_key: Optional[str] = None,
    train_kwargs: Optional[dict] = None,
    python_executable: Optional[str] = None,
    output_dir: Optional[str] = None,
    copy: bool = False,
) -> AnnData:
    """Train LinearSCVI as LDVAE on HVG raw counts."""
    out = adata.copy() if copy else adata
    if python_executable is not None:
        output_dir = str(output_dir or os.path.join(os.getcwd(), "external", "ldvae"))
        os.makedirs(output_dir, exist_ok=True)
        input_path = os.path.join(output_dir, "ldvae_input.h5ad")
        embedding_path = os.path.join(output_dir, "ldvae_embedding.npy")
        params_path = os.path.join(output_dir, "ldvae_params.json")
        _write_external_input_h5ad(out, input_path)

        runner = Path(__file__).with_name("_run_scvi_external.py")
        cmd = [
            python_executable,
            str(runner),
            "--method",
            "ldvae",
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
            "--lr",
            str(lr),
            "--check-val-every-n-epoch",
            str(check_val_every_n_epoch),
        ]
        if hvg_only:
            cmd.append("--hvg-only")
        if batch_key is not None:
            cmd.extend(["--batch-key", batch_key])
        if accelerator is not None:
            cmd.extend(["--accelerator", accelerator])
        if max_epochs is not None:
            cmd.extend(["--max-epochs", str(max_epochs)])

        runtime = run_command(cmd, log_path=os.path.join(output_dir, "ldvae.log"))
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
            method="LDVAE",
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
    scvi.model.LinearSCVI.setup_anndata(train_adata, **setup_kwargs)
    model = scvi.model.LinearSCVI(train_adata, n_latent=n_latent)

    kwargs = {
        "max_epochs": max_epochs,
        "plan_kwargs": {"lr": lr},
        "check_val_every_n_epoch": check_val_every_n_epoch,
        "accelerator": accelerator,
        "devices": devices,
    }
    if train_kwargs:
        kwargs.update(train_kwargs)

    start = time.time()
    model.train(**kwargs)
    runtime = time.time() - start
    embedding = model.get_latent_representation()

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="LDVAE",
        runtime=runtime,
        expected_dims=n_latent,
        params={
            "counts_layer": counts_layer,
            "n_latent": n_latent,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "seed": seed,
            "version": package_version("scvi-tools"),
            "torch_version": package_version("torch"),
            "max_epochs": max_epochs,
            "lr": lr,
            "check_val_every_n_epoch": check_val_every_n_epoch,
            "batch_key": batch_key,
            "accelerator": accelerator,
            "compute_device": accelerator.upper(),
            "devices": devices,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "run_external": False,
        },
    )
    return out
