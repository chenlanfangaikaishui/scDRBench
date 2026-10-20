"""Check release IO changes against both supported runner filename conventions."""
from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from extract_all_metrics import process_outcome_root

class ExtractionTests(unittest.TestCase):
    def test_batch_and_direct_names_preserve_values_and_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for task,method,name in [('2D','pca','metrics.csv'),('method_default','scgnn','demo_metrics.csv')]:
                path=root/task/'demo'/method
                path.mkdir(parents=True)
                pd.DataFrame([{'method':f'X_{method}_{2 if task=="2D" else 128}D','metric':'ARI','value':0.75}]).to_csv(path/name,index=False)
            totals=process_outcome_root(root)
            self.assertEqual(totals['loaded'],2)
            table=pd.read_csv(root/'Outcome_metrics/method_default/scgnn_method_default_metrics.csv')
            self.assertEqual(table.loc[0,'actual_dimension'],128)
            self.assertEqual(table.loc[0,'value'],0.75)
            self.assertEqual(table.loc[0,'embedding_key'],'X_scgnn_128D')

    def test_ambiguous_direct_outputs_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            path=root/'2D/demo/pca'
            path.mkdir(parents=True)
            for name in ['old_metrics.csv','new_metrics.csv']:
                (path/name).write_text('metric,value\nARI,0.5\n',encoding='utf-8')
            self.assertEqual(process_outcome_root(root)['failed'],1)

if __name__=='__main__':
    unittest.main()
