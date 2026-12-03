"""Public JSON edits must not silently claim a different scientific protocol."""
from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.quality import evaluate
from protocol_config import validate_architecture, require_matching_geometry


class FixedProtocolRegression(unittest.TestCase):
    def test_changed_width_limit_is_rejected_before_quality_decision(self):
        cfg = json.loads((ROOT/'preprocessing/geometry_config.json').read_text())
        s, n = np.meshgrid(np.arange(-.975, 1, .05),
                           np.arange(-2.975, 3, .05), indexing='ij')
        s, n = s.ravel(), n.ravel()
        z = .002*s + .004*n - .02*np.exp(-.5*((n-.35)/.25)**2)
        row, _, _ = evaluate(s, n, z, cfg)
        self.assertTrue(row['accepted_strict'])
        self.assertGreater(row['RW'], .5)
        with self.assertRaisesRegex(ValueError, 'component_width_range_m.*fixed'):
            evaluate(s, n, z, {**cfg, 'component_width_range_m': [.25, .5]})

    def test_assembly_rejects_different_effective_reference_settings(self):
        raw = json.loads((ROOT/'preprocessing/geometry_config.json').read_text())
        assembled = json.loads((ROOT/'geometry_config.json').read_text())
        require_matching_geometry(raw, assembled)
        with self.assertRaisesRegex(ValueError, 'reference_B_percentile'):
            require_matching_geometry({**raw, 'reference_B_percentile': 80}, assembled)
        require_matching_geometry({**raw, 'reference_B_percentile': 80},
                                  {**assembled, 'reference_B_percentile': 80})

    def test_unsupported_architecture_does_not_silently_train_default_network(self):
        cfg = json.loads((ROOT/'config.json').read_text())['neural']
        validate_architecture(cfg)
        with self.assertRaisesRegex(ValueError, 'head_hidden.*fixed'):
            validate_architecture({**cfg, 'head_hidden': 64})


if __name__ == '__main__':
    unittest.main(verbosity=2)
