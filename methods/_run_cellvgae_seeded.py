"""Run the installed CellVGAE CLI with a scoped graph fix and optional RNG seed."""
from __future__ import annotations

import argparse
import hashlib
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

# Import our helper before removing this directory to avoid shadowing cellvgae.
from _cellvgae_graph_fix import install_runtime_fix


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--runtime-metadata")
    parser.add_argument("--check", action="store_true", help="Check compatibility without training.")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    launcher_dir = Path(__file__).resolve().parent
    sys.path[:] = [
        entry for entry in sys.path
        if Path(entry or ".").resolve() != launcher_dir
    ]
    if args.model_seed is not None:
        import numpy as np
        import torch
        random.seed(args.model_seed)
        np.random.seed(args.model_seed)
        torch.manual_seed(args.model_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.model_seed)
        print(f"scDRBench CellVGAE startup RNG seed: {args.model_seed}", flush=True)

    module = importlib.import_module("cellvgae.__main__")
    code, metadata = install_runtime_fix(module, version("cellvgae"))
    metadata["cellvgae_runtime_python"] = sys.executable
    metadata["cellvgae_model_seed"] = args.model_seed
    if args.check:
        print(json.dumps(metadata, indent=2))
        print("PASS: CellVGAE runtime graph-fix entry point is compatible (no training).")
        return
    arguments = args.arguments
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    sys.argv = ["cellvgae"] + arguments
    print(f'scDRBench graph fix enabled: {metadata["cellvgae_graph_patch_id"]}', flush=True)
    # Execute the CLI body in the same globals used by _setup/_train.
    # runpy.run_module would reload definitions and lose the replacement.
    previous_name = module.__name__
    module.__name__ = "__main__"
    try:
        exec(code, module.__dict__)
    finally:
        module.__name__ = previous_name
    # Bind provenance to this output rather than an older glob match.
    options = module.args
    if options.get("name"):
        filename = options["name"] + "_CellVGAE_node_embeddings.npy"
    elif options.get("load_model_path") is None:
        filename = "cellvgae_node_embeddings.npy"
    else:
        filename = "cellvgae_test_node_embeddings.npy"
    embedding_path = (Path(options["model_save_path"]) / filename).resolve()
    digest = hashlib.sha256()
    with embedding_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata["cellvgae_runtime_embedding_path"] = str(embedding_path)
    metadata["cellvgae_runtime_embedding_sha256"] = digest.hexdigest()
    metadata["cellvgae_runtime_device"] = str(module.device)
    metadata["cellvgae_runtime_completed"] = True
    if args.runtime_metadata:
        target = Path(args.runtime_metadata)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
