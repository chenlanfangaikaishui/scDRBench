"""Seed routing, isolated repeats, strict resume and missing-metric regression tests."""
from __future__ import annotations

import ast
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import uuid
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_seed_stability as runner
from cli import build_parser


def load_function(path, name, env):
    """Execute the actual function body with dependency boundaries mocked."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fn], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env[name]


class SeedTests(unittest.TestCase):
    def plan(self):
        return runner.read_json(ROOT / "configs/seed_stability.example.json")

    def test_plan_has_225_unique_runs_with_actual_labels(self):
        runs = runner.expand_plan(self.plan(), ROOT)
        self.assertEqual(len(runs), 225)
        self.assertEqual(len({str(runner.directory(Path('out'), r)) for r in runs}), 225)
        for run in runs:
            self.assertEqual(run['label_key'], 'level1class' if run['dataset_id'] == 'Zeisel' else 'Group')
            if run['method'] == 'scgnn':
                self.assertEqual(run['dimension'], 128)

    def test_duplicate_seed_and_invalid_scgnn_dimension_rejected(self):
        plan = self.plan()
        plan['study']['seeds'] = [1, 1]
        with self.assertRaises(ValueError):
            runner.expand_plan(plan, ROOT)

    def test_full_dry_run_writes_manifest_without_launching_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self.plan()
            for dataset in plan['datasets']:
                (root/dataset['file']).write_bytes(b'dry-run path fixture; not biological data')
            runner.write_json(root/'config.json', plan)
            with patch.object(runner.subprocess, 'run') as child:
                self.assertEqual(runner.main(['--config', str(root/'config.json'), '--input-dir', str(root),
                                              '--output-root', str(root/'out'), '--dry-run']), 0)
                child.assert_not_called()
            self.assertEqual(len(runner.read_csv(root/'out/seed_stability_manifest.csv')), 225)
        plan = self.plan()
        plan['experiments'][-1]['dimensions'] = [20]
        with self.assertRaises(ValueError):
            runner.expand_plan(plan, ROOT)

    def test_command_separates_model_seed_and_evaluation_seed(self):
        run = runner.expand_plan(self.plan(), ROOT)[0]
        cmd = runner.command_for(run, Path('out'), None, False)
        self.assertEqual(cmd[cmd.index('--seed') + 1], '2021')
        self.assertEqual(cmd[cmd.index('--evaluation-seed') + 1], '2025')
        self.assertIn('--seed-external-methods', cmd)
        self.assertIn('--no-save-h5ad', cmd)
        args = build_parser().parse_args(cmd[2:])
        self.assertEqual(args.evaluation_seed, 2025)
        self.assertTrue(args.seed_external_methods)

    def test_resume_does_not_skip_nan_or_missing_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            runner.write_json(folder / 'run_status.json', {'status': 'success', 'signature': 'same'})
            runner.write_csv(folder / 'data_metrics.csv', [{'metric': 'ARI', 'value': 'nan'}], ['metric', 'value'])
            self.assertFalse(runner.completed(folder, 'same', ['ARI']))
            runner.write_csv(folder / 'data_metrics.csv', [{'metric': 'ARI', 'value': 0.8}], ['metric', 'value'])
            self.assertTrue(runner.completed(folder, 'same', ['ARI']))
            self.assertFalse(runner.completed(folder, 'changed', ['ARI']))
            self.assertFalse(runner.completed(folder, 'same', ['ARI', 'silhouette']))

    def test_pipeline_routes_fixed_evaluation_seed(self):
        import pandas as pd
        fake = SimpleNamespace(layers={'counts': object()}, uns={})
        audit = SimpleNamespace(passed=True, errors=[], warnings=[], summary={}, raise_if_failed=lambda: None)
        env = {'os': os, 'Path': Path, 'sys': sys, 'shutil': __import__('shutil'), 'pd': pd,
               'DEFAULT_METHODS': (), 'validate_method_params': lambda x, **kw: {},
               'REALDATA_LABEL_MAP': {'ZeiselBrain': 'level1class'}, 'resolve_label_key': Mock(return_value='level1class'),
               'normalize_dimensions': lambda x: x, 'validate_method_dimension': lambda *a: None,
               'initialize_method_resource_log': Mock(), '_load_external_config': lambda x: {},
               'sc': SimpleNamespace(read_h5ad=lambda p: fake), 'check_required_structure': lambda *a, **kw: audit,
               'run_preprocessing': Mock(), 'run_methods': Mock(),
               'resolve_method_dimensions': lambda *a, **kw: {'pca': [2]},
               '_method_key': lambda m, d: f'X_{m}_{d}D',
               'evaluate_adata': Mock(return_value=pd.DataFrame()), '_sanitize_for_h5ad_write': Mock(),
               'BenchmarkOutputs': lambda **kw: kw}
        fn = load_function(ROOT / 'benchmark/run_benchmark.py', 'run_benchmark', env)
        with tempfile.TemporaryDirectory() as tmp:
            fn('fake.h5ad', tmp, methods=['pca'], dimensions=[2], seed=7, evaluation_seed=2025, save_h5ad=False)
        self.assertEqual(env['run_methods'].call_args.kwargs['seed'], 7)
        self.assertEqual(env['run_preprocessing'].call_args.kwargs['metric_sample_seed'], 2025)
        self.assertEqual(env['evaluate_adata'].call_args.kwargs['seed'], 2025)
        with tempfile.TemporaryDirectory() as tmp:
            fn('fake.h5ad', tmp, methods=['pca'], dimensions=[2], seed=7, save_h5ad=False)
        self.assertEqual(env['evaluate_adata'].call_args.kwargs['seed'], 7)

    def test_external_adapters_seed_command_and_legacy_mode(self):
        for method in ['scgnn', 'cellvgae']:
            command = Mock(return_value=0.1)
            if method == 'cellvgae':
                def completed_cellvgae(cmd, **kwargs):
                    seed = int(cmd[cmd.index('--model-seed') + 1]) if '--model-seed' in cmd else None
                    Path(cmd[cmd.index('--runtime-metadata') + 1]).write_text(json.dumps({
                        'cellvgae_runtime_completed': True,
                        'cellvgae_effective_graph_type': 'KNN Scanpy',
                        'cellvgae_graph_patch_applied': True,
                        'cellvgae_model_seed': seed,
                        'cellvgae_runtime_embedding_path': os.path.realpath('fixture.npy'),
                        'cellvgae_runtime_version': '0.0.1b4',
                        'cellvgae_runtime_device': 'cpu',
                    }))
                    return .1
                command.side_effect = completed_cellvgae
            env = {'os': os, 'json': json, 'uuid': uuid,
                   '__file__': str(ROOT / f'methods/{method}.py'),
                   'write_counts_csv': Mock(), 'run_command': command,
                   'load_embedding_file': lambda *a, **kw: SimpleNamespace(shape=(3, 128 if method == 'scgnn' else 20)),
                   'validate_embedding_dimension': Mock(), 'store_embedding': Mock(),
                   'selected_gene_count': lambda *a: 10, 'package_version': lambda *a: 'fixture'}
            fn = load_function(ROOT / f'methods/{method}.py', f'run_{method}', env)
            with tempfile.TemporaryDirectory() as tmp:
                kwargs = dict(output_dir=tmp, embedding_path='fixture.npy', seed=42)
                if method == 'scgnn':
                    kwargs['scgnn_dir'] = tmp
                else:
                    kwargs.update(input_h5ad_path='fixture.h5ad', dense_input_h5ad=False, n_components=20)
                fn(SimpleNamespace(n_obs=3, n_vars=10), **kwargs)
                cmd = command.call_args.args[0]
                flag = '--seed' if method == 'scgnn' else '--model-seed'
                self.assertEqual(cmd[cmd.index(flag)+1], '42')
                if method == 'cellvgae':
                    self.assertIn('--input_gene_expression_path', cmd)
                    self.assertIn('--raw_counts', cmd)
                kwargs['seed'] = None
                fn(SimpleNamespace(n_obs=3, n_vars=10), **kwargs)
                self.assertNotIn(flag, command.call_args.args[0])

    def test_dispatch_forwards_external_seed_only_when_enabled(self):
        env = {'DEFAULT_METHODS': (), 'os': os, 'json': json,
               'normalize_dimensions': lambda x: x,
               'resolve_method_dimensions': lambda *a, **kw: {'scgnn': [128], 'cellvgae': [20]},
               'validate_method_dimension': lambda *a: None,
               'validate_method_params': lambda *a, **kw: {},
               'canonical_method_name': lambda m: m,
               '_method_key': lambda m, d: f'X_{m}_{d}D',
               'run_scgnn': Mock(), 'run_cellvgae': Mock()}
        fn = load_function(ROOT / 'benchmark/run_benchmark.py', 'run_methods', env)
        fake = SimpleNamespace(uns={})
        external = {'scgnn': {'scgnn_dir': 'fixture'}, 'cellvgae': {'input_h5ad_path': 'fixture'}}
        fn(fake, methods=['scgnn', 'cellvgae'], seed=17, external_method_kwargs=external, seed_external_methods=True)
        self.assertEqual(env['run_scgnn'].call_args.kwargs['seed'], 17)
        self.assertEqual(env['run_cellvgae'].call_args.kwargs['seed'], 17)
        fn(fake, methods=['scgnn', 'cellvgae'], seed=17, external_method_kwargs=external)
        self.assertNotIn('seed', env['run_scgnn'].call_args.kwargs)

    def test_cellvgae_launcher_seeds_rngs_before_loading_official_module(self):
        import importlib.util
        import numpy  # Import before patch.dict restores sys.modules.
        spec = importlib.util.spec_from_file_location('seed_launcher', ROOT/'methods/_run_cellvgae_seeded.py')
        mod = importlib.util.module_from_spec(spec)
        helper = SimpleNamespace(install_runtime_fix=Mock(return_value=(None, {})))
        with patch.dict(sys.modules, {'_cellvgae_graph_fix': helper}):
            spec.loader.exec_module(mod)
        torch = SimpleNamespace(manual_seed=Mock(), cuda=SimpleNamespace(is_available=lambda: True, manual_seed_all=Mock()))
        original_argv = sys.argv[:]
        original_path = sys.path[:]
        def load_official(name):
            torch.manual_seed.assert_called_once_with(17)
            torch.cuda.manual_seed_all.assert_called_once_with(17)
            self.assertEqual(name, 'cellvgae.__main__')
            return SimpleNamespace()
        try:
            with patch.dict(sys.modules, {'torch': torch}), \
                    patch.object(mod.importlib, 'import_module', side_effect=load_official) as load, \
                    patch.object(mod, 'version', return_value='0.0.1b4'):
                mod.main(['--model-seed', '17', '--check'])
                torch.manual_seed.assert_called_once_with(17)
                torch.cuda.manual_seed_all.assert_called_once_with(17)
                load.assert_called_once_with('cellvgae.__main__')
                helper.install_runtime_fix.assert_called_once()
        finally:
            sys.argv = original_argv
            sys.path[:] = original_path

    def test_runner_summary_resume_and_incomplete_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self.plan()
            plan['datasets'] = [plan['datasets'][0]]
            plan['experiments'] = [plan['experiments'][0]]
            plan['study']['seeds'] = [1, 2]
            plan['study']['metrics'] = ['ARI']
            (root / plan['datasets'][0]['file']).write_bytes(b'fixture')
            runner.write_json(root / 'config.json', plan)
            argv = ['--config', str(root/'config.json'), '--input-dir', str(root), '--output-root', str(root/'out')]
            def fake_child(cmd, **kwargs):
                out = Path(cmd[cmd.index('--output')+1])
                seed = int(cmd[cmd.index('--seed')+1])
                runner.write_csv(out/'test_metrics.csv', [{'metric': 'ARI', 'value': seed/10}], ['metric', 'value'])
                return SimpleNamespace(returncode=0)
            with patch.object(runner.subprocess, 'run', side_effect=fake_child) as child:
                self.assertEqual(runner.main(argv), 0)
                self.assertEqual(child.call_count, 2)
                self.assertEqual(runner.main(argv+['--resume']), 0)
                self.assertEqual(child.call_count, 2)
            rows = runner.read_csv(root/'out/summary/seed_stability_summary.csv')
            self.assertAlmostEqual(float(rows[0]['mean']), .15)
            self.assertAlmostEqual(float(rows[0]['sd']), 2**.5/20)
            self.assertEqual(rows[0]['complete'], 'True')
            runs = runner.expand_plan(plan, root, root)
            folder = runner.directory(root/'out', runs[-1])
            status = runner.read_json(folder/'run_status.json')
            status['status'] = 'failed'
            runner.write_json(folder/'run_status.json', status)
            self.assertEqual(runner.main(argv+['--summarize-only']), 1)
            row = runner.read_csv(root/'out/summary/seed_stability_summary.csv')[0]
            self.assertEqual(row['complete'], 'False')
            self.assertEqual(row['sd'], '')


if __name__ == '__main__':
    unittest.main()
