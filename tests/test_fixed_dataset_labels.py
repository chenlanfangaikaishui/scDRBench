"""Dependency-light regression checks for fixed dataset label routing."""
from __future__ import annotations
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cli import build_parser

tree = ast.parse((ROOT / 'metrics/_utils.py').read_text(encoding='utf-8'))
nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
nodes += [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == 'resolve_label_key') or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REALDATA_LABEL_MAP' for t in n.targets))]
env = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), '<resolver>', 'exec'), env)
resolve = env['resolve_label_key']

class FixedLabels(unittest.TestCase):
    def test_known_names_and_empty_values(self):
        for name, key in env['REALDATA_LABEL_MAP'].items():
            adata = SimpleNamespace(obs={key: [], 'cell_type': []})
            for filename in [name, name+'_seurat', name+'_seurat.h5ad', '/data/'+name+'_seurat.h5ad', 'D:\\data\\'+name+'_seurat.h5ad']:
                for label in [None, '', '  ']:
                    self.assertEqual(resolve(adata, label, filename, 'realdata'), key)

    def test_explicit_and_missing(self):
        adata = SimpleNamespace(obs={'level1class': [], 'custom': []})
        self.assertEqual(resolve(adata, 'custom', 'ZeiselBrain_seurat'), 'custom')
        with self.assertRaises(KeyError):
            resolve(SimpleNamespace(obs={'label': []}), dataset_name='ZeiselBrain_seurat')
        self.assertEqual(resolve(SimpleNamespace(obs={'Group': []}), data_type='simulation'), 'Group')

    def test_cli_optional_value(self):
        for extra in [[], ['--label-key'], ['--label-key', ''], ['--label-key', 'level1class']]:
            args = build_parser().parse_args(['run', '--input', 'x.h5ad', '--output', 'out'] + extra + ['--data-type', 'realdata'])
            self.assertEqual(args.label_key, extra[-1] if len(extra) == 2 else None)

    def test_configs(self):
        for name in ['hyperparameter_sensitivity', 'seed_stability']:
            for kind in ['local', 'example']:
                path = ROOT / 'configs' / f'{name}.{kind}.json'
                # Local configurations are intentionally excluded from Git.
                if kind == 'local' and not path.exists():
                    continue
                config = json.loads(path.read_text(encoding='utf-8'))
                row = next(d for d in config['datasets'] if d['id'] == 'Zeisel')
                self.assertEqual(row['file'], 'ZeiselBrain_seurat.h5ad')
                self.assertEqual(row['label_key'], 'level1class')

if __name__ == '__main__':
    unittest.main()
