"""Checks for the shared training inputs, paired inference and reported uncertainty."""
from pathlib import Path
import copy
import json
import sys
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analyze_matched as experiment
import train_matched
from config import CONV_LAYERS, MEAN, STD
from data_utils import run_image_pass, to_aligned
from stats_utils import paired_t_ci
from train_noise_aug import train_step


class TinyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.layer1 = nn.Identity()
        self.layer2 = nn.Identity()
        self.layer3 = nn.Identity()
        self.fc = nn.Linear(3, 10)

    def forward(self, x):
        features = self.layer3(self.layer2(self.layer1(self.relu(x))))
        return self.fc(features.mean((2, 3)))


class MatchedTrainingTests(unittest.TestCase):
    def test_zero_noise_matches_inputs_and_updates(self):
        torch.manual_seed(4)
        x = torch.rand(5, 3, 32, 32)
        mean, std = (torch.tensor(s).view(1, 3, 1, 1) for s in (MEAN, STD))
        zero, _ = train_matched.paired_inputs(x, torch.tensor([0.0]), mean, std)
        self.assertTrue(torch.equal(zero["clean"], zero["aug"]))
        noisy, _ = train_matched.paired_inputs(x, torch.tensor([0.1]), mean, std)
        self.assertTrue(torch.equal(zero["clean"], noisy["clean"]))
        self.assertFalse(torch.equal(noisy["clean"], noisy["aug"]))
        net = TinyNetwork()
        other = copy.deepcopy(net)
        initial = train_matched.state_hash(net)
        for model, key in [(net, "clean"), (other, "aug")]:
            train_step(model, torch.optim.SGD(model.parameters(), lr=0.1), None, zero[key], torch.arange(5))
        self.assertNotEqual(initial, train_matched.state_hash(net))
        self.assertEqual(train_matched.state_hash(net), train_matched.state_hash(other))

    def test_logit_only_pass_matches_full_recorder_across_orders(self):
        net = TinyNetwork().eval()
        x = torch.rand(6, 3, 32, 32)
        indices = {layer: [0, 1] for layer in CONV_LAYERS}
        args = dict(model=net, unit_idx=indices, dataset_images=x, dataset_labels=list(range(6)),
                    sigma=0.1, trials=3, noise_seed=51000, device="cpu")
        full = run_image_pass(**args, img_indices=[3, 2, 5, 4], batch_size=3)
        lean = run_image_pass(**args, img_indices=[2, 3, 4, 5], batch_size=2, record_keys=["logits"])
        self.assertNotIn("layer3", lean)
        for key in ("logits", "labels", "trial_idx"):
            np.testing.assert_allclose(to_aligned(full, key)[0], to_aligned(lean, key)[0], atol=1e-6)

    def test_interval_uses_paired_images_not_trials(self):
        clean = np.array([[0, 0], [1, 1], [1, 0]], dtype=bool)
        aug = np.array([[1, 1], [0, 1], [0, 1]], dtype=bool)
        row = experiment.paired_summary(clean, aug)
        np.testing.assert_allclose(row["delta_ci95"], paired_t_ci([1.0, -0.5, 0.0]))
        self.assertEqual((row["images_higher"], row["images_lower"]), (1, 1))
        dup = experiment.paired_summary(np.tile(clean, (1, 2)), np.tile(aug, (1, 2)))
        self.assertEqual(row["delta_ci95"], dup["delta_ci95"])
        with self.assertRaises(ValueError):
            experiment.paired_summary(clean, aug[:, :1])

    def test_archived_pair_and_rejection_of_invalid_history(self):
        result = json.loads((ROOT / "activations/matched_noise_results.json").read_text("utf8"))
        cfg = result["training"]
        rows = (ROOT / "audit/matched_train_log.jsonl").read_text("utf8").splitlines()
        pair = {"recipe": {k: cfg[k] for k in train_matched.RECIPE},
                "initial_sha256": dict(cfg["initial_sha256"]), "history": [json.loads(r) for r in rows]}
        experiment.validate_pair(pair)
        np.testing.assert_array_equal(np.sum([r["sigma_counts"] for r in pair["history"]], axis=0),
                                      cfg["sigma_counts"])
        for r in [result["full_clean_test"], *result["by_sigma"].values(), *result["fixed_probes"].values()]:
            diff, lo, hi = r["delta_ci95"]
            self.assertAlmostEqual(r["aug"] - r["clean"], diff)
            self.assertLessEqual(lo, diff)
            self.assertGreaterEqual(hi, diff)
        pair["initial_sha256"]["aug"] = "other"
        with self.assertRaisesRegex(ValueError, "Initial"):
            experiment.validate_pair(pair)
        pair["initial_sha256"] = cfg["initial_sha256"]
        pair["history"].pop()
        with self.assertRaisesRegex(ValueError, "160"):
            experiment.validate_pair(pair)
