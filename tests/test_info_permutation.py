"""Validate shared MI shuffles against the original scalar Miller–Madow estimator."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analyze_info as info
from stats_utils import (class_mi_permutations, image_mi_permutations,
                         mi_mm_words, permutation_p)


class PermutationTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([2, 0, 1, 0, 2, 2, 1])
        self.words = np.random.default_rng(130).integers(0, 3, (5, 7, 4))
        self.words[0] = 0  # constant response, empty bins and ties
        self.words[1] = self.labels[:, None]

    def reference(self, words, labels, repeat):
        rng = np.random.default_rng(85)
        result = []
        for b in range(18):
            y = np.repeat(rng.permutation(labels) if b else labels, repeat)
            result.append([mi_mm_words(w.ravel(), y, len(np.unique(y)), 4) for w in words])
        return np.array(result)

    def test_class_shuffle_matches_scalar_with_and_without_repeats(self):
        for trials in (1, 4):
            words = self.words[:, :, :trials]
            values = class_mi_permutations(words, self.labels, 4, np.random.default_rng(85), 17)
            reference = self.reference(words, self.labels, trials)
            np.testing.assert_allclose(values, reference, atol=1e-12, rtol=0)
            self.assertEqual(permutation_p(values)[0], 1.0)
            with self.assertRaises(ValueError):
                class_mi_permutations(words, self.labels[:-1], 4, np.random.default_rng(85), 17)

    def test_unclipped_mm_for_exact_independence(self):
        # Equal two-bin counts in both classes give zero plug-in MI and negative MM MI.
        words = np.array([[[0, 1], [0, 1]]])
        result = class_mi_permutations(words, [0, 1], 2, np.random.default_rng(85), 4)
        np.testing.assert_allclose(result, -1 / (8 * np.log(2)), atol=1e-12)

    def test_identity_shuffle_preserves_counts_and_shares_draws(self):
        result = image_mi_permutations(self.words, 4, np.random.default_rng(85), 17)
        reference = self.reference(self.words, np.repeat(np.arange(7), 4), 1)
        np.testing.assert_allclose(result, reference, atol=1e-12, rtol=0)
        self.assertGreater(np.ptp(result[1:, 1]), 0)

    def test_upper_tail_ties_and_multiplicity(self):
        self.assertEqual(permutation_p([2, 1, 2, 3]), 0.75)
        self.assertEqual(permutation_p([2, 2 - 1e-14]), 1.0)
        self.assertEqual(info.summarize_test(np.ones(5))["p_bonferroni"], 1.0)
        result = info.summarize_test(np.r_[1., np.zeros(999)])
        self.assertEqual(result["p_empirical"], 0.001)
        self.assertAlmostEqual(result["p_bonferroni"], 0.026)
        for invalid in ([1.0], [1.0, np.nan]):
            with self.assertRaises(ValueError):
                permutation_p(invalid)

    def test_layer_null_is_distribution_of_medians(self):
        values = np.array([[1., 5., 2.], [0., 6., 0.], [0., 0., 6.], [3., 0., 3.]])
        inputs = np.ones((3, 2, 4))
        inputs[:, :, 2] = 0
        with patch.object(info, "class_mi_permutations", return_value=values):
            res, _ = info.per_unit_mi(inputs, np.arange(3), np.random.default_rng(0))
        self.assertEqual(res["mi_median"], 2.0)
        self.assertEqual(res["null_mean"], 1.0)
        self.assertEqual(res["p_empirical"], 0.5)
        self.assertTrue(np.isnan(res["unit_p_empirical"][2]))

    def test_frozen_words_and_shared_null_quantiles(self):
        draws = json.loads((ROOT / "src" / "info_word_draws.json").read_text("utf8"))
        for layer, count in (("layer3", 512), ("pool", 64)):
            X = np.random.default_rng(25).normal(size=(10, count))
            for n in info.N_GRID:
                ids = draws[layer][str(n)]
                w = info.encode_words(X, np.median(X, axis=0), np.arange(count), ids, n)
                self.assertEqual(w.shape, (30, 10))
                self.assertTrue(np.all((w >= 0) & (w < 2**n)))
        values = np.array([[5., 5.], [0., 6.], [6., 0.]])
        stats = info.summarize_test(values.mean(axis=1))
        self.assertEqual(stats["null_q95"], 3.0)
        self.assertEqual(stats["p_empirical"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
