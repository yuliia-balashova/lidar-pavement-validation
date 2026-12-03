"""Check XGBoost export identity without requiring the optional fitted library."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_export import export_models


class ExportSeedRegression(unittest.TestCase):
    def fixture(self, root, configured_seed, prediction_seed):
        dataset, models = root/'dataset', root/'models'
        dataset.mkdir(); fold = models/'xgboost/LOSO_S01'; fold.mkdir(parents=True)
        (dataset/'splits.json').write_text(json.dumps([{'split_id': 'LOSO_S01'}]))
        (dataset/'config.json').write_text(json.dumps({'primary_seed': configured_seed}))
        (dataset/'PROTOCOL_FREEZE.json').write_text('{}\n')
        pd.DataFrame([dict(model='XGBoost', point_budget=0, seed=prediction_seed,
                           split_id='LOSO_S01', patch_id='S01W001')]).to_csv(fold/'predictions.csv', index=False)
        # Export tests registration/hashes only; no fake prediction or fit is run.
        for name in ['scalers.npz', 'Dmean.json', 'RD.json', 'RA.json', 'RW.json']:
            (fold/name).write_bytes(b'metadata-fixture-only\n')
        return dataset, models

    def test_nondefault_seed_is_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, models = self.fixture(Path(tmp), 11, 11)
            export_models(dataset, models)
            catalogue = json.loads((models/'model_catalog.json').read_text())
            self.assertEqual(catalogue[0]['seed'], 11)

    def test_mislabelled_seed_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, models = self.fixture(Path(tmp), 11, 42)
            with self.assertRaisesRegex(ValueError, 'prediction seed'):
                export_models(dataset, models)

    def test_default_seed_remains_42(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset, models = self.fixture(Path(tmp), 42, 42)
            export_models(dataset, models)
            self.assertEqual(json.loads((models/'model_catalog.json').read_text())[0]['seed'], 42)


if __name__ == '__main__':
    unittest.main()
