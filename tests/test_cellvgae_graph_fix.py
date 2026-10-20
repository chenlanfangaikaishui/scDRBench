"""Regression checks for CellVGAE graph correction; no model training required.

Run: python tests/test_cellvgae_graph_fix.py
NumPy is required. Real SciPy sparse matrices are used when SciPy is installed;
otherwise a small sparse-interface fixture exercises the same index logic.
External CLI integration uses a synthetic package, not a trained CellVGAE model.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import typing
import unittest
import uuid
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods"
spec = importlib.util.spec_from_file_location("graph_fix_test_module", METHODS / "_cellvgae_graph_fix.py")
fix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fix)

# This fixture supplies only a sparse matrix interface. It cannot materialize
# an N-by-N dense matrix, so accidental .A or .toarray use fails the tests.
SUPPORT_SOURCE = '''
import numpy as np
from types import SimpleNamespace

class SparseFixture:
    def __init__(self, rows, cols, values, shape):
        self.row = np.asarray(rows, dtype=int)
        self.col = np.asarray(cols, dtype=int)
        self.data = np.asarray(values, dtype=float)
        self.shape = shape
    def tocsr(self, copy=True):
        return SparseFixture(self.row.copy(), self.col.copy(), self.data.copy(), self.shape)
    def sum_duplicates(self):
        sums = {}
        for i, j, value in zip(self.row, self.col, self.data):
            sums[(i, j)] = sums.get((i, j), 0.) + value
        keys = list(sums)
        self.row = np.asarray([key[0] for key in keys], dtype=int)
        self.col = np.asarray([key[1] for key in keys], dtype=int)
        self.data = np.asarray(list(sums.values()), dtype=float)
    def eliminate_zeros(self):
        keep = self.data != 0
        self.row, self.col, self.data = self.row[keep], self.col[keep], self.data[keep]
    def tocoo(self):
        return self

def neighbors(*positional, **options):
    return SimpleNamespace(obsp={"distances": SparseFixture(
        [0, 1, 2, 3], [1, 0, 3, 2], [.2, .2, 1.8, 1.8], (4, 4))})
'''
support = {}
exec(SUPPORT_SOURCE, support)
SparseFixture = support["SparseFixture"]

try:
    from scipy.sparse import coo_matrix
except ImportError:
    coo_matrix = None

FAKE_MAIN = '''
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from cellvgae_test_support import neighbors

sc = SimpleNamespace(pp=SimpleNamespace(neighbors=neighbors))
def _prepare_graphs(adata_khvg, X_khvg, args):
    raise AssertionError("The original defective graph function was called.")
def _setup():
    return _prepare_graphs(None, np.zeros((4, 2)), args)
def _train():
    # Global args must be the same dictionary populated by the CLI body.
    return np.random.random((4, int(args["latent_dim"])))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_save_path", required=True)
    parser.add_argument("--latent_dim", type=int, default=2)
    parser.add_argument("--name")
    options, forwarded = parser.parse_known_args()
    args = vars(options)
    args.update(graph_type="KNN Scanpy", k=1, graph_n_pcs=None,
                graph_metric="euclidean", graph_distance_cutoff_num_stds=0.,
                save_graph=True, load_model_path=None)
    device = "cpu"
    _setup()
    target = Path(args["model_save_path"])
    target.mkdir(parents=True, exist_ok=True)
    prefix = (args["name"] + "_CellVGAE") if args["name"] else "cellvgae"
    np.save(target / (prefix + "_node_embeddings.npy"), _train())
    (target / "forwarded_arguments.json").write_text(__import__("json").dumps(forwarded))
'''


class GraphTests(unittest.TestCase):
    def args(self, directory, **extra):
        args = dict(graph_type="KNN Scanpy", k=1, graph_n_pcs=None,
                    graph_metric="euclidean", graph_distance_cutoff_num_stds=0.,
                    save_graph=True, name=None, model_save_path=str(directory))
        args.update(extra)
        return args

    def matrix(self, rows, cols, values):
        if coo_matrix is not None:
            return coo_matrix((values, (rows, cols)), shape=(4, 4))
        return SparseFixture(rows, cols, values, (4, 4))

    def graph(self, matrix, args):
        neighbors = mock.Mock(return_value=SimpleNamespace(obsp={"distances": matrix}))
        edges = fix.corrected_scanpy_graph(
            None, np.zeros((4, 2)), args, SimpleNamespace(pp=SimpleNamespace(neighbors=neighbors)))
        return edges, neighbors

    def test_cell_indices_not_distances_and_original_search_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, graph_n_pcs=7, graph_metric="cosine")
            edges, neighbors = self.graph(
                self.matrix([0, 1, 2, 3], [1, 0, 3, 2], [.2, .2, 1.8, 1.8]), args)
            self.assertEqual([("0", "1"), ("1", "0"), ("2", "3"), ("3", "2")], edges)
            neighbors.assert_called_once_with(
                None, n_neighbors=2, n_pcs=7, knn=True, metric="cosine", copy=True)
            self.assertEqual("0 1\n1 0\n2 3\n3 2\n",
                             (Path(directory) / "Scanpy_KNN_K1_KHVG_2_d_7.txt").read_text())

    def test_duplicate_zero_and_self_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            edges, _ = self.graph(self.matrix(
                [0, 0, 1, 2, 3], [1, 1, 0, 2, 0], [.1, .2, .3, .5, 0]),
                self.args(directory))
            self.assertEqual([("0", "1"), ("1", "0")], edges)

    def test_cutoff_uses_distance_values(self):
        with tempfile.TemporaryDirectory() as directory:
            edges, _ = self.graph(self.matrix(
                [0, 1, 2, 3], [1, 0, 3, 2], [.1, .2, 2, 3]),
                self.args(directory, graph_distance_cutoff_num_stds=.5, name="test"))
            self.assertEqual([("0", "1"), ("1", "0")], edges)
            self.assertEqual(1, len(list(Path(directory).glob("test_*cutoff_*.txt"))))

    def test_bad_or_empty_graph_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for value in [float("nan"), float("inf"), -.1, 0.]:
                with self.subTest(value=value), self.assertRaises(ValueError):
                    self.graph(self.matrix([0], [1], [value]), self.args(directory))

    def test_other_graph_types_are_delegated_and_manual_fix_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "__main__.py"
            path.write_text(FAKE_MAIN, encoding="utf-8")
            original = mock.Mock(return_value=[("2", "3")])
            # Explicit signature is also used by the compatibility guard.
            def prepare(adata_khvg, X_khvg, args):
                return original(adata_khvg, X_khvg, args)
            module = SimpleNamespace(__file__=str(path), _prepare_graphs=prepare,
                                     _setup=lambda: None, sc=None)
            _, metadata = fix.install_runtime_fix(module, "0.0.1b4")
            self.assertEqual([("2", "3")],
                             module._prepare_graphs(None, None, {"graph_type": "PKNN"}))
            self.assertFalse(metadata["cellvgae_graph_patch_applied"])
            original.assert_called_once()

    def test_unsupported_version_and_layout_are_rejected(self):
        with self.assertRaises(RuntimeError):
            fix.main_body(FAKE_MAIN, "<fixture>", "0.0.2")
        with self.assertRaises(RuntimeError):
            fix.main_body("print('no main guard')", "<fixture>", "0.0.1b4")

    def test_upstream_guard_executes_once_with_shared_globals(self):
        source = "def get():\n    return args\nif __name__ == '__main__':\n    args=42\n    seen=get()\n"
        values = {}
        exec(compile("def get():\n    return args\n", "<fixture>", "exec"), values)
        exec(fix.main_body(source, "<fixture>", "0.0.1b4"), values)
        self.assertEqual(42, values["seen"])


class ExternalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        package = self.base / "cellvgae"
        package.mkdir()
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "__main__.py").write_text(FAKE_MAIN, encoding="utf-8")
        (self.base / "cellvgae_test_support.py").write_text(SUPPORT_SOURCE, encoding="utf-8")
        (self.base / "torch.py").write_text(
            "def manual_seed(seed): pass\n"
            "class cuda:\n"
            "    @staticmethod\n"
            "    def is_available(): return False\n", encoding="utf-8")
        metadata = self.base / "cellvgae-0.0.1b4.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: cellvgae\nVersion: 0.0.1b4\n", encoding="utf-8")
        self.env = dict(os.environ, PYTHONPATH=str(self.base))

    def launch(self, name, seed=None):
        output = self.base / name
        sidecar = self.base / (name + ".json")
        command = [sys.executable, str(METHODS / "_run_cellvgae_seeded.py"),
                   "--runtime-metadata", str(sidecar)]
        if seed is not None:
            command += ["--model-seed", str(seed)]
        command += ["--", "--model_save_path", str(output), "--latent_dim", "2",
                    "--graph_metric", "euclidean"]
        result = subprocess.run(command, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return json.loads(sidecar.read_text()), output

    def test_unseeded_external_cli_provenance_and_graph(self):
        metadata, output = self.launch("unseeded")
        self.assertTrue(metadata["cellvgae_graph_patch_applied"])
        self.assertTrue(metadata["cellvgae_runtime_completed"])
        self.assertIsNone(metadata["cellvgae_model_seed"])
        self.assertEqual("0.0.1b4", metadata["cellvgae_runtime_version"])
        self.assertEqual("cpu", metadata["cellvgae_runtime_device"])
        embedding = Path(metadata["cellvgae_runtime_embedding_path"])
        self.assertEqual((4, 2), np.load(embedding).shape)
        self.assertEqual(hashlib.sha256(embedding.read_bytes()).hexdigest(),
                         metadata["cellvgae_runtime_embedding_sha256"])
        self.assertEqual("0 1\n1 0\n2 3\n3 2\n",
                         (output / "Scanpy_KNN_K1_KHVG_2.txt").read_text())
        self.assertEqual(["--graph_metric", "euclidean"],
                         json.loads((output / "forwarded_arguments.json").read_text()))

    def test_seeded_external_cli_uses_same_fix_and_seed(self):
        first, _ = self.launch("seeded1", 2025)
        second, _ = self.launch("seeded2", 2025)
        self.assertTrue(first["cellvgae_graph_patch_applied"])
        self.assertEqual(2025, first["cellvgae_model_seed"])
        np.testing.assert_array_equal(
            np.load(first["cellvgae_runtime_embedding_path"]),
            np.load(second["cellvgae_runtime_embedding_path"]))

    def test_check_does_not_run_training(self):
        result = subprocess.run(
            [sys.executable, str(METHODS / "_run_cellvgae_seeded.py"), "--check"],
            env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertIn("PASS:", result.stdout)
        self.assertEqual([], list(self.base.glob("*.npy")))

    def test_unsupported_external_version_does_not_write_success_metadata(self):
        (self.base / "cellvgae-0.0.1b4.dist-info" / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: cellvgae\nVersion: 0.0.2\n", encoding="utf-8")
        sidecar = self.base / "unsupported.json"
        result = subprocess.run(
            [sys.executable, str(METHODS / "_run_cellvgae_seeded.py"),
             "--runtime-metadata", str(sidecar), "--",
             "--model_save_path", str(self.base / "unsupported_output")],
            env=self.env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("not validated", result.stderr)
        self.assertFalse(sidecar.exists())

    def test_doctor_uses_runtime_compatibility_check_without_training(self):
        doctor_spec = importlib.util.spec_from_file_location("cellvgae_doctor_test", ROOT / "doctor.py")
        doctor = importlib.util.module_from_spec(doctor_spec)
        doctor_spec.loader.exec_module(doctor)
        with mock.patch.dict(os.environ, {"PYTHONPATH": str(self.base)}):
            ok, output = doctor._probe_cellvgae(sys.executable)
        self.assertTrue(ok, output)
        self.assertIn("PASS:", output)
        self.assertEqual([], list(self.base.glob("*.npy")))

    def test_adapter_routes_all_runs_and_ignores_stale_embedding(self):
        # Compile the adapter function independently of optional AnnData imports.
        tree = ast.parse((METHODS / "cellvgae.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "run_cellvgae")
        commands, stored = [], []
        def run_command(command, log_path, env):
            commands.append((command, env))
            result = subprocess.run(command, env=dict(self.env, **env),
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            return .1
        values = dict(
            __file__=str(METHODS / "cellvgae.py"), AnnData=object,
            Optional=typing.Optional, Sequence=typing.Sequence,
            np=np, os=os, glob=__import__("glob"), json=json, uuid=uuid,
            run_command=run_command,
            load_embedding_file=lambda path, expected_rows: np.load(path),
            validate_embedding_dimension=lambda *args: None,
            selected_gene_count=lambda obj: 2,
            store_embedding=lambda obj, **kwargs: stored.append(kwargs),
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<adapter>", "exec"), values)
        for seed in [None, 2025]:
            output = self.base / ("adapter_" + str(seed))
            output.mkdir()
            np.save(output / "aaa_latent_old.npy", np.zeros((4, 2)))
            values["run_cellvgae"](
                SimpleNamespace(n_vars=2, n_obs=4), "input.h5ad", str(output),
                n_components=2, python_executable=sys.executable,
                dense_input_h5ad=False, seed=seed)
            self.assertEqual("_run_cellvgae_seeded.py", Path(commands[-1][0][1]).name)
            self.assertTrue(stored[-1]["params"]["cellvgae_graph_patch_applied"])
            self.assertEqual("0.0.1b4", stored[-1]["params"]["version"])
            self.assertEqual("cpu", stored[-1]["params"]["compute_device"])
            self.assertNotEqual("aaa_latent_old.npy", Path(stored[-1]["params"]["embedding_path"]).name)
            if seed is None:
                self.assertNotIn("--model-seed", commands[-1][0])
            else:
                self.assertEqual("2025", commands[-1][1]["PYTHONHASHSEED"])


if __name__ == "__main__":
    backend = "SciPy" if coo_matrix is not None else "sparse-interface fixture (SciPy unavailable)"
    print(f"Graph test backend: {backend}", flush=True)
    unittest.main()
