"""scGNN adapter."""

from __future__ import annotations

import glob
import os
import shutil
from typing import Optional, Sequence

from anndata import AnnData

from ._utils import load_embedding_file, run_command, selected_gene_count, store_embedding, write_counts_csv


def run_scgnn(
    adata: AnnData,
    scgnn_dir: str,
    output_dir: str,
    dataset_name: str = "dataset",
    input_layer: str = "log1p",
    n_components: int = 128,
    hvg_only: bool = True,
    hvg_key: str = "highly_variable",
    obsm_key: str = "X_scgnn",
    python_executable: str = "python",
    run_external: bool = True,
    embedding_path: Optional[str] = None,
    em_iteration: int = 2,
    k: int = 10,
    regu_epochs: int = 50,
    em_epochs: int = 20,
    quickmode: bool = True,
    nonsparse_mode: bool = True,
    cuda_visible_devices: Optional[str] = "",
    command_extra_args: Optional[Sequence[str]] = None,
    copy: bool = False,
    seed: Optional[int] = None,
) -> AnnData:
    """Run scGNN on benchmark-preprocessed log1p HVG expression."""
    out = adata.copy() if copy else adata
    output_dir = str(output_dir)
    input_parent = os.path.join(output_dir, "input")
    dataset_input_dir = os.path.join(input_parent, dataset_name)
    scgnn_output = os.path.join(output_dir, "outputdir")
    os.makedirs(dataset_input_dir, exist_ok=True)
    os.makedirs(scgnn_output, exist_ok=True)

    input_csv = os.path.join(dataset_input_dir, "Use_expression.csv")
    write_counts_csv(
        out,
        input_csv,
        layer=input_layer,
        hvg_only=hvg_only,
        hvg_key=hvg_key,
        cells_as_rows=False,
    )

    runtime = 0.0
    if run_external:
        cmd = [
            python_executable,
            "-W",
            "ignore",
            os.path.join(scgnn_dir, "scGNN.py"),
            "--datasetName",
            dataset_name,
            "--datasetDir",
            input_parent + os.sep,
            "--outputDir",
            scgnn_output + os.sep,
            "--EM-iteration",
            str(em_iteration),
            "--k",
            str(k),
            "--Regu-epochs",
            str(regu_epochs),
            "--EM-epochs",
            str(em_epochs),
        ]
        if quickmode:
            cmd.append("--quickmode")
        if seed is not None:
            if any(str(arg).split("=")[0] == "--seed" for arg in (command_extra_args or [])):
                raise ValueError("command_extra_args must not override the controlled scGNN seed.")
            cmd.extend(["--seed", str(int(seed))])
        if nonsparse_mode:
            cmd.append("--nonsparseMode")
        if command_extra_args:
            cmd.extend(command_extra_args)
        env = {}
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        runtime = run_command(
            cmd,
            cwd=scgnn_dir,
            log_path=os.path.join(output_dir, f"{dataset_name}.log"),
            env=env,
        )

    if embedding_path is None:
        candidates = []
        for pattern in ["*embedding*.csv", "*embedding*.tsv", "*embedding*.npy", "*latent*.csv", "*latent*.npy"]:
            candidates.extend(glob.glob(os.path.join(scgnn_output, "**", pattern), recursive=True))
        if not candidates:
            raise FileNotFoundError("No scGNN embedding file found. Pass embedding_path explicitly.")
        embedding_path = sorted(candidates)[0]

    embedding = load_embedding_file(embedding_path, expected_rows=out.n_obs)
    store_embedding(
        out,
        key=obsm_key,
        embedding=embedding,
        method="scGNN",
        runtime=runtime,
        expected_dims=n_components,
        params={
            "scgnn_dir": scgnn_dir,
            "seed": int(seed) if seed is not None else 1,
            "seed_policy": "explicit_cli" if seed is not None else "official_default",
            "output_dir": output_dir,
            "dataset_name": dataset_name,
            "input_layer": input_layer,
            "hvg_only": hvg_only,
            "hvg_key": hvg_key,
            "n_hvg": selected_gene_count(out, hvg_key, hvg_only),
            "version": "unknown",
            "compute_device": "CPU" if cuda_visible_devices == "" else "GPU/CPU decided by scGNN runtime",
            "embedding_path": embedding_path,
            "em_iteration": em_iteration,
            "k": k,
            "regu_epochs": regu_epochs,
            "em_epochs": em_epochs,
            "quickmode": quickmode,
            "nonsparse_mode": nonsparse_mode,
            "cuda_visible_devices": cuda_visible_devices,
            "n_components": n_components,
        },
    )
    return out
