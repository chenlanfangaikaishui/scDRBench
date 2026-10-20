"""CellVGAE adapter."""

from __future__ import annotations

import glob
import json
import os
import uuid
from typing import Optional, Sequence

import numpy as np
from anndata import AnnData

from dimension_policy import validate_embedding_dimension
from ._utils import get_input_matrix, load_embedding_file, run_command, selected_gene_count, store_embedding


def run_cellvgae(
    adata: AnnData,
    input_h5ad_path: str,
    output_dir: str,
    n_components: int = 50,
    obsm_key: str = "X_cellvgae",
    counts_layer: str = "counts",
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    raw_counts: bool = True,
    hvg: Optional[int] = 2000,
    khvg: Optional[int] = 1000,
    graph_type: str = "KNN Scanpy",
    k: int = 10,
    graph_metric: str = "euclidean",
    latent_dim: Optional[int] = None,
    epochs: int = 50,
    python_executable: str = "python",
    run_external: bool = True,
    embedding_path: Optional[str] = None,
    command_extra_args: Optional[Sequence[str]] = None,
    dense_input_h5ad: bool = True,
    cuda_visible_devices: Optional[str] = None,
    copy: bool = False,
    seed: Optional[int] = None,
) -> AnnData:
    """Run CellVGAE through its CLI and load the resulting latent embedding."""
    out = adata.copy() if copy else adata
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    latent_dim = int(latent_dim or n_components)
    effective_input_h5ad_path = input_h5ad_path
    n_input_genes = out.n_vars

    if dense_input_h5ad:
        X = get_input_matrix(
            out,
            layer=counts_layer,
            hvg_only=hvg_only,
            hvg_key=hvg_key,
            dense=True,
            dtype=np.float32,
        )
        var = out.var.copy()
        if hvg_only and hvg_key in out.var:
            var = var.loc[out.var[hvg_key].astype(bool)].copy()
        n_input_genes = X.shape[1]
        tmp = AnnData(X=X, obs=out.obs.copy(), var=var)
        tmp.var_names_make_unique()
        effective_input_h5ad_path = os.path.join(output_dir, "cellvgae_input_dense.h5ad")
        tmp.write_h5ad(effective_input_h5ad_path)

    hvg_use = min(int(hvg), n_input_genes) if hvg is not None else n_input_genes
    khvg_use = min(int(khvg), hvg_use) if khvg is not None else hvg_use

    runtime = 0.0
    runtime_metadata = {"cellvgae_graph_patch_applied": False,
                        "cellvgae_provenance": "existing_embedding_not_verified"}
    if run_external:
        cmd = [
            python_executable,
            "-m",
            "cellvgae",
            "--input_gene_expression_path",
            effective_input_h5ad_path,
            "--hvg",
            str(hvg_use),
            "--khvg",
            str(khvg_use),
            "--graph_type",
            graph_type,
            "--k",
            str(k),
            "--graph_metric",
            graph_metric,
            "--save_graph",
            "--graph_convolution",
            "GAT",
            "--num_hidden_layers",
            "2",
            "--hidden_dims",
            "128",
            "128",
            "--num_heads",
            "3",
            "3",
            "3",
            "3",
            "--dropout",
            "0.4",
            "0.4",
            "0.4",
            "0.4",
            "--latent_dim",
            str(latent_dim),
            "--epochs",
            str(epochs),
            "--model_save_path",
            output_dir,
        ]
        if raw_counts:
            cmd.insert(5, "--raw_counts")
        if command_extra_args:
            cmd.extend(command_extra_args)
        env = {}
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        # Both ordinary and seeded runs use the same runtime graph correction.
        metadata_path = os.path.join(output_dir, "cellvgae_runtime_" + uuid.uuid4().hex + ".json")
        launcher = [python_executable,
                    os.path.join(os.path.dirname(__file__), "_run_cellvgae_seeded.py"),
                    "--runtime-metadata", metadata_path]
        if seed is not None:
            launcher.extend(["--model-seed", str(int(seed))])
            env["PYTHONHASHSEED"] = str(int(seed))
        cmd = launcher + ["--"] + cmd[3:]
        runtime = run_command(cmd, log_path=os.path.join(output_dir, "cellvgae.log"), env=env)
        with open(metadata_path, encoding="utf-8") as handle:
            runtime_metadata = json.load(handle)
        if not runtime_metadata.get("cellvgae_runtime_completed"):
            raise RuntimeError("CellVGAE runtime did not confirm completion.")
        if (runtime_metadata.get("cellvgae_effective_graph_type") == "KNN Scanpy"
                and not runtime_metadata.get("cellvgae_graph_patch_applied")):
            raise RuntimeError("CellVGAE Scanpy graph correction was not applied.")
        runtime_metadata["cellvgae_runtime_metadata_path"] = metadata_path
        # AnnData .uns serialization cannot represent a JSON null seed.
        if runtime_metadata.get("cellvgae_model_seed") is None:
            runtime_metadata["cellvgae_model_seed"] = "uncontrolled"
        current_embedding = runtime_metadata["cellvgae_runtime_embedding_path"]
        if (embedding_path is not None
                and os.path.realpath(embedding_path) != os.path.realpath(current_embedding)):
            raise ValueError("embedding_path must identify the embedding produced by this CellVGAE run.")
        embedding_path = current_embedding

    if embedding_path is None:
        candidates = []
        for pattern in ["*latent*.npy", "*embedding*.npy", "*z*.npy", "*latent*.csv", "*embedding*.csv"]:
            candidates.extend(glob.glob(os.path.join(output_dir, pattern)))
        if not candidates:
            raise FileNotFoundError("No CellVGAE embedding file found. Pass embedding_path explicitly.")
        embedding_path = sorted(candidates)[0]

    embedding = load_embedding_file(embedding_path, expected_rows=out.n_obs)
    validate_embedding_dimension("CellVGAE", embedding.shape[1], n_components)

    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="CellVGAE",
        runtime=runtime,
        expected_dims=n_components,
        params={
            "input_h5ad_path": input_h5ad_path,
            "seed_policy": "seeded_launcher" if seed is not None else "uncontrolled_legacy",
            "seed": int(seed) if seed is not None else "uncontrolled",
            "effective_input_h5ad_path": effective_input_h5ad_path,
            "output_dir": output_dir,
            "embedding_path": embedding_path,
            "counts_layer": counts_layer,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "dense_input_h5ad": dense_input_h5ad,
            "raw_counts": raw_counts,
            "version": runtime_metadata.get("cellvgae_runtime_version", "unknown"),
            "compute_device": runtime_metadata.get(
                "cellvgae_runtime_device", "not verified (existing embedding)"),
            "cuda_visible_devices": cuda_visible_devices,
            "hvg": hvg_use,
            "khvg": khvg_use,
            "graph_type": graph_type,
            "k": k,
            "graph_metric": graph_metric,
            "latent_dim": latent_dim,
            "epochs": epochs,
            "n_hvg": selected_gene_count(out),
            **runtime_metadata,
        },
    )
    return out
