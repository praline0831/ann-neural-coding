"""Check the Fourier residual reference against explicit trial-level refits."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_continuous_stimulus import fourier_design, residual_reference, stabilize_variance


class RotationReferenceTest(unittest.TestCase):
    def test_projection_and_trial_level_simulation(self):
        X = fourier_design(np.deg2rad(np.arange(0, 360, 10)))
        var = np.array([[1., 4., 1e-7], [0.5, 0.3, 1.], [2., 1., 0.8]])
        active = np.array([True, False, True])
        ref = residual_reference(X, 15, 15, var, active, draws=3000)
        self.assertEqual(ref["rank"], 7)
        self.assertAlmostEqual(ref["known_variance_mean"], 1 / 15 + 7 / 540)
        rng = np.random.default_rng(510)
        medians = []
        for _ in range(40):
            y = rng.normal(size=(25, 3, 3, 36, 30)) * np.sqrt(var)[..., None, None]
            train, test = y[..., ::2], y[..., 1::2]
            pred = train.mean(axis=-1) @ np.linalg.pinv(X).T @ X.T
            v = stabilize_variance(train.var(axis=-1, ddof=1).mean(axis=-1))
            resid = ((test.mean(axis=-1) - pred) ** 2).mean(axis=-1) / v
            medians.extend(np.median(resid[..., active].mean(axis=-1), axis=-1))
        self.assertAlmostEqual(ref["simulated_median"], np.median(medians), delta=0.002)

    def test_recorded_denominators_and_residuals(self):
        results = json.loads((ROOT / "activations/rotation_results.json").read_text("utf8"))
        for g in results["pilot_gate_sigma_005"].values():
            self.assertEqual(g["n_image_unit_pairs"], 20 * g["n_active_units"])
            self.assertEqual(g["frac_image_unit_pairs_heldout_R2_gt_0.3"],
                             g["n_pairs_above_threshold"] / g["n_image_unit_pairs"])
        for layers in results["results_by_sigma"].values():
            for result in layers.values():
                ref = result["residual_reference"]
                self.assertAlmostEqual(ref["simulated_median"], 0.080, delta=0.001)
                self.assertAlmostEqual(result["residual_ratio"],
                                       result["model_resid_norm_median"] / ref["simulated_median"])
