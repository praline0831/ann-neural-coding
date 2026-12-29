"""The clean preference fixes the score direction before half-A selection."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze_sdt import half_a_metrics


class SelectionTest(unittest.TestCase):
    def test_dog_preferring_unit_can_win(self):
        responses = np.array([[4, 1], [2, 2], [3, 3], [1, 4]])
        aucs, accuracies = half_a_metrics(responses, [1, 1, 0, 0], np.array([1, -1]))
        np.testing.assert_allclose(aucs, [0.75, 1.0])
        np.testing.assert_allclose(accuracies, [0.75, 1.0])
        self.assertEqual(int(aucs.argmax()), 1)

    def test_no_sign_refit_on_noisy_trials(self):
        responses = np.array([[1, 2], [2, 2], [3, 2], [4, 2]])
        aucs, _ = half_a_metrics(responses, [1, 1, 0, 0], np.array([1, -1]))
        np.testing.assert_allclose(aucs, [0.0, 0.5])
