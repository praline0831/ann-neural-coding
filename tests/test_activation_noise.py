"""Final covariance traces, including the factor cast used by the network."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_internal_noise import trace_matched_factor


class ActivationNoiseTest(unittest.TestCase):
    def test_isotropic_and_rank_deficient_shapes(self):
        for shape in (np.eye(64), np.ones((64, 64)), np.diag([0., 1., 3.])):
            with self.subTest(n=len(shape)):
                L = trace_matched_factor(shape, 2.5).astype(np.float64)
                K = L @ L.T
                self.assertGreater(np.linalg.eigvalsh(K).min(), 0)
                np.testing.assert_allclose(np.trace(K), 2.5, rtol=2e-7)
        np.testing.assert_allclose(trace_matched_factor(np.eye(64), 1), np.eye(64) / 8)

    def test_recorded_traces(self):
        path = ROOT / "activations/internal_noise_results.json"
        probe = json.loads(path.read_text(encoding="utf8"))["fc_activation_noise_probe"]
        targets = np.array(probe["gamma_values"]) * probe["signal_trace"]
        for entry in probe["by_ext_sigma"].values():
            for curve in entry["curves"].values():
                np.testing.assert_allclose(curve["injected_trace"], targets, rtol=2e-7)
                np.testing.assert_allclose(np.array(curve["acc"]) - entry["baseline_acc"],
                                           curve["diff_vs_baseline"], atol=1e-12)
