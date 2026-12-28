"""Run with python -m unittest discover -s tests from the repository root."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analyze_noise_aug as aug
import data_utils as data


class ActivationCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.old = self.folder / "clean.npz"
        np.savez(self.old, labels=np.array([1, 0]))
        self.original = self.old.read_bytes()
        self.meta = {
            "datasets": {"clean": {"file": "clean.npz", "split": "clean", "n_images": 2, "trials": 1}},
            "splits": {"clean": [12, 45]}, "model_revision": "test", "classes": ["a", "b"],
            "unit_idx": {k: [0] for k in data.CONV_LAYERS + ["pool"]},
            "shapes": {k: [1, 1, 1] for k in data.CONV_LAYERS},
        }
        self.rows = {k: np.ones((2, 1)) for k in data.LAYER_KEYS}
        self.rows.update(logits=np.eye(2), image_idx=np.array([12, 45]),
                         labels=np.array([0, 1]), trial_idx=np.array([0, 0]))

    def test_legacy_archive_is_never_consumed_or_removed(self):
        with self.assertRaisesRegex(ValueError, "Missing activation bundle"):
            data.load_dataset(self.meta, "clean", self.folder)
        self.assertFalse(self.old.with_suffix("").exists())
        for _ in range(2):
            data.save_npz(self.old, self.rows)
            self.assertEqual(self.old.read_bytes(), self.original)
        arrays, _ = data.load_dataset(self.meta, "clean", self.folder)
        np.testing.assert_array_equal(arrays["labels"], [0, 1])

    def test_direct_read_rejects_mixed_splits_and_invalid_trials(self):
        for field, invalid in [("image_idx", [12, 44]), ("trial_idx", [1, 0])]:
            with self.subTest(field=field):
                data.save_npz(self.old, {**self.rows, field: np.array(invalid)})
                with self.assertRaises(ValueError):
                    data.load_dataset(self.meta, "clean", self.folder)
                self.assertEqual(self.old.read_bytes(), self.original)

    def test_augmented_cache_is_bound_to_the_checkpoint_and_sample(self):
        key = aug.augmented_cache_key(self.meta, "clean", "first")
        data.save_npz(self.folder / "m10d_clean.npz", self.rows, cache_key=key)
        with patch.object(aug, "ACT_DIR", self.folder):
            self.assertIsNotNone(aug.load_saved_bundle_if_complete(self.meta, "clean", key))
            changed = aug.augmented_cache_key(self.meta, "clean", "other")
            self.assertIsNone(aug.load_saved_bundle_if_complete(self.meta, "clean", changed))
            self.meta["splits"]["clean"] = [12, 44]
            self.assertIsNone(aug.load_saved_bundle_if_complete(self.meta, "clean", key))
