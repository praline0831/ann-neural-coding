"""Verify the extra held-out condition against a direct fold-by-fold fit."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spawn_cv import run_spawn_cv_jobs


class FixedReadoutTest(unittest.TestCase):
    def test_same_original_fit_on_two_shuffled_replicates(self):
        n, t = 12, 6
        images = np.repeat(np.arange(n), t)
        y = images % 2
        rng = np.random.default_rng(41)
        shared = rng.normal(size=len(y))
        x = np.column_stack((shared, rng.normal(size=len(y)), 3 * shared + 2 * y))
        units = [2, 0]
        shuffled = []
        for shift in (1, 3):
            z = x.copy()
            z[:, 0] = np.roll(x[:, 0].reshape(n, t), shift, axis=1).ravel()
            shuffled.append(z)

        with tempfile.TemporaryDirectory() as cache:
            result, nc = run_spawn_cv_jobs(
                {"orig": [x], "shuf": shuffled}, y, n, t,
                [("probe", key, 2, 0, units) for key in ("orig", "shuf")],
                C=0.5, max_workers=1, cache_dir=cache, fixed_tests={"orig": "shuf"},
            )
        self.assertEqual(nc, 0)
        hits = np.zeros((3, len(y)))
        for train, test in GroupKFold(3).split(x, y, images):
            train = train[train % t < 4]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=300, tol=1e-3))
            model.fit(x[train][:, units], y[train])
            for i, data in enumerate([x] + shuffled):
                hits[i, test] = model.predict(data[test][:, units]) == y[test]
        original = result["probe", "orig", 2, 0]
        fixed = result["probe", "orig", 2, 0, "shuf"]
        np.testing.assert_allclose(original, hits[0].reshape(n, t).mean(axis=1))
        np.testing.assert_allclose(fixed, hits[1:].reshape(2, n, t).mean(axis=(0, 2)))
        self.assertFalse(np.allclose(fixed, original))
        self.assertFalse(np.allclose(fixed, result["probe", "shuf", 2, 0]))

    def test_reject_misaligned_test_matrix(self):
        with self.assertRaisesRegex(ValueError, "matching trial and unit"):
            run_spawn_cv_jobs({"orig": [np.zeros((6, 2))], "shuf": [np.zeros((5, 2))]},
                              np.zeros(6), 3, 2, [], fixed_tests={"orig": "shuf"})
