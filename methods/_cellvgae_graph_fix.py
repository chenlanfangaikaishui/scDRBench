"""scDRBench runtime correction for CellVGAE 0.0.1b4 KNN Scanpy edges.

Original implementation reviewed at davidbuterez/CellVGAE commit
9fe1e5f13bb2ceeaf7d7333862148082f3309725, cellvgae/__main__.py.
This module does not modify installed package files or model architecture.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path

PATCH_ID = "scanpy_knn_edge_index_fix_v1"
SUPPORTED_VERSION = "0.0.1b4"


def main_body(source, filename, version):
    """Compile only the upstream CLI guard; use its imported module globals."""
    if version != SUPPORTED_VERSION:
        raise RuntimeError(
            f"CellVGAE {version!r} is not validated for {PATCH_ID}. "
            f"Use cellvgae=={SUPPORTED_VERSION} or review compatibility first."
        )
    tree = ast.parse(source, filename=filename)
    guards = []
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                and test.left.id == "__name__" and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and len(test.comparators) == 1
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == "__main__"):
            guards.append(node)
    if len(guards) != 1 or guards[0].orelse:
        raise RuntimeError("Unsupported CellVGAE CLI layout: expected one main guard.")
    return compile(ast.Module(body=guards[0].body, type_ignores=[]), filename, "exec")


def corrected_scanpy_graph(adata_khvg, X_khvg, args, scanpy):
    """Preserve neighbor search settings, interpret sparse indices as cell IDs."""
    import numpy as np

    graph = scanpy.pp.neighbors(
        adata_khvg, n_neighbors=args["k"] + 1, n_pcs=args["graph_n_pcs"],
        knn=True, metric=args["graph_metric"], copy=True,
    )
    distances = graph.obsp["distances"].tocsr(copy=True)
    if distances.shape != (X_khvg.shape[0], X_khvg.shape[0]):
        raise ValueError("KNN distance matrix shape does not match input cells.")
    distances.sum_duplicates()
    distances.eliminate_zeros()
    distances = distances.tocoo()
    rows, cols, values = distances.row, distances.col, distances.data
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("KNN distances must be finite and non-negative.")
    keep = rows != cols
    cutoff = None
    cutoff_stds = args.get("graph_distance_cutoff_num_stds")
    if cutoff_stds:
        factor = float(cutoff_stds)
        if not np.isfinite(factor):
            raise ValueError("Distance cutoff factor must be finite.")
        valid = values[keep]
        if not valid.size:
            raise ValueError("No non-self KNN edges were generated.")
        cutoff = float(valid.mean() + factor * valid.std())
        keep &= values < cutoff
    edges = [(str(int(i)), str(int(j))) for i, j in zip(rows[keep], cols[keep])]
    if not edges:
        raise ValueError("The KNN graph contains no edges.")
    print(f"scDRBench {PATCH_ID}: graph has {len(edges)} directed edges.", flush=True)
    if args.get("save_graph"):
        directory = Path(args["model_save_path"])
        directory.mkdir(parents=True, exist_ok=True)
        prefix = f'{args["name"]}_' if args.get("name") else ""
        name = f'{prefix}Scanpy_KNN_K{args["k"]}_KHVG_{X_khvg.shape[1]}'
        if args.get("graph_n_pcs"):
            name += f'_d_{args["graph_n_pcs"]}'
        if cutoff is not None:
            name += f"_cutoff_{cutoff:.4f}"
        with (directory / (name + ".txt")).open("w", encoding="utf-8") as handle:
            handle.writelines(f"{i} {j}\n" for i, j in edges)
    return edges


def install_runtime_fix(module, version):
    source_path = Path(module.__file__).resolve()
    source = source_path.read_text(encoding="utf-8")
    code = main_body(source, str(source_path), version)
    original = getattr(module, "_prepare_graphs", None)
    if not callable(original) or list(inspect.signature(original).parameters) != [
            "adata_khvg", "X_khvg", "args"]:
        raise RuntimeError("Unsupported CellVGAE _prepare_graphs signature.")
    if not hasattr(module, "sc") or not callable(getattr(module, "_setup", None)):
        raise RuntimeError("Unsupported CellVGAE setup/Scanpy interface.")
    provenance = {
        "cellvgae_runtime_version": version,
        "cellvgae_runtime_source": str(source_path),
        "cellvgae_runtime_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "cellvgae_graph_patch_id": PATCH_ID,
        "cellvgae_graph_patch_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cellvgae_graph_patch_applied": False,
    }

    def prepare(adata_khvg, X_khvg, args):
        provenance["cellvgae_effective_graph_type"] = args["graph_type"]
        if args["graph_type"] != "KNN Scanpy":
            return original(adata_khvg, X_khvg, args)
        edges = corrected_scanpy_graph(adata_khvg, X_khvg, args, module.sc)
        provenance["cellvgae_graph_patch_applied"] = True
        provenance["cellvgae_graph_directed_edges"] = len(edges)
        return edges

    module._prepare_graphs = prepare
    return code, provenance

