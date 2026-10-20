"""External scVI/LDVAE runner used by scDRBench."""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import anndata as ad
import numpy as np


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _parse_devices(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def _subset_hvg(adata, hvg_key: str, hvg_only: bool):
    if not hvg_only:
        return adata.copy(), int(adata.n_vars)
    if hvg_key not in adata.var:
        raise KeyError(f"adata.var['{hvg_key}'] is missing.")
    mask = np.asarray(adata.var[hvg_key]).astype(bool)
    if mask.sum() == 0:
        raise ValueError(f"adata.var['{hvg_key}'] contains zero selected genes.")
    return adata[:, mask].copy(), int(mask.sum())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["scvi", "ldvae"])
    parser.add_argument("--input-h5ad", required=True)
    parser.add_argument("--embedding-out", required=True)
    parser.add_argument("--params-out", required=True)
    parser.add_argument("--counts-layer", default="counts")
    parser.add_argument("--hvg-key", default="highly_variable")
    parser.add_argument("--hvg-only", action="store_true")
    parser.add_argument("--n-latent", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--batch-key", default=None)
    parser.add_argument("--accelerator", default=None)
    parser.add_argument("--devices", default="1")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument("--gene-likelihood", default="nb")
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--check-val-every-n-epoch", type=int, default=10)
    args = parser.parse_args(argv)

    # Avoid shadowing the installed scvi-tools package with methods/scvi.py.
    script_dir = Path(__file__).resolve().parent
    sys.path = [
        path
        for path in sys.path
        if path and Path(path).resolve() != script_dir
    ]

    import scvi
    import torch

    adata = ad.read_h5ad(args.input_h5ad)
    train_adata, n_hvg = _subset_hvg(adata, args.hvg_key, args.hvg_only)
    train_adata.var_names_make_unique()

    scvi.settings.seed = args.seed
    accelerator = args.accelerator or ("gpu" if torch.cuda.is_available() else "cpu")
    devices = _parse_devices(args.devices)
    setup_kwargs = {"layer": args.counts_layer}
    if args.batch_key:
        setup_kwargs["batch_key"] = args.batch_key

    start = time.time()
    if args.method == "scvi":
        scvi.model.SCVI.setup_anndata(train_adata, **setup_kwargs)
        model = scvi.model.SCVI(
            train_adata,
            n_layers=args.n_layers,
            n_latent=args.n_latent,
            dropout_rate=args.dropout_rate,
            gene_likelihood=args.gene_likelihood,
        )
        train_kwargs = {"accelerator": accelerator, "devices": devices}
        if args.max_epochs is not None:
            train_kwargs["max_epochs"] = args.max_epochs
        model.train(**train_kwargs)
        method_name = "scVI"
    else:
        scvi.model.LinearSCVI.setup_anndata(train_adata, **setup_kwargs)
        model = scvi.model.LinearSCVI(train_adata, n_latent=args.n_latent)
        train_kwargs = {
            "max_epochs": args.max_epochs if args.max_epochs is not None else 250,
            "plan_kwargs": {"lr": args.lr},
            "check_val_every_n_epoch": args.check_val_every_n_epoch,
            "accelerator": accelerator,
            "devices": devices,
        }
        model.train(**train_kwargs)
        method_name = "LDVAE"

    embedding = model.get_latent_representation()
    runtime = time.time() - start
    np.save(args.embedding_out, np.asarray(embedding, dtype=np.float32))

    params = {
        "method": method_name,
        "counts_layer": args.counts_layer,
        "n_latent": args.n_latent,
        "hvg_only": args.hvg_only,
        "hvg_key": args.hvg_key,
        "n_hvg": n_hvg,
        "seed": args.seed,
        "batch_key": args.batch_key,
        "accelerator": accelerator,
        "compute_device": accelerator.upper(),
        "devices": devices,
        "max_epochs": args.max_epochs,
        "version": _version("scvi-tools"),
        "torch_version": _version("torch"),
        "runtime_seconds": runtime,
    }
    if args.method == "scvi":
        params.update(
            {
                "n_layers": args.n_layers,
                "dropout_rate": args.dropout_rate,
                "gene_likelihood": args.gene_likelihood,
            }
        )
    else:
        params.update({"lr": args.lr, "check_val_every_n_epoch": args.check_val_every_n_epoch})

    with open(args.params_out, "w", encoding="utf-8") as handle:
        json.dump(params, handle, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
