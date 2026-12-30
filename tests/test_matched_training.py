"""Checks for the shared training inputs, paired inference and reported uncertainty."""
from pathlib import Path
import copy
import json
import sys
import unittest

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analyze_matched as experiment
import matched_summary
import train_matched
from config import CONV_LAYERS, MATCHED_SEEDS, MEAN, STD, matched_suffix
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
    def test_batch_order_can_be_shared_without_reusing_noise(self):
        net = TinyNetwork().eval()
        args = dict(model=net, unit_idx={}, dataset_images=torch.full((7, 3, 32, 32), 0.5),
                    dataset_labels=list(range(7)), img_indices=list(range(7)), trials=1,
                    device="cpu", batch_size=3, record_keys=("logits",))
        clean = run_image_pass(**args, noise_seed=11)
        noisy = run_image_pass(**args, sigma=0.1, noise_seed=12, order_seed=11)
        other = run_image_pass(**args, sigma=0.1, noise_seed=12)
        np.testing.assert_array_equal(noisy["image_idx"], clean["image_idx"])
        np.testing.assert_allclose(to_aligned(noisy, "logits")[0], to_aligned(other, "logits")[0], atol=1e-6)
        self.assertFalse(np.allclose(clean["logits"], noisy["logits"]))

    def test_refit_uses_only_training_images_and_all_held_out_trials(self):
        n, t = 18, 7
        rng = np.random.default_rng(56)
        y = np.repeat(np.arange(3), n // 3)
        data = {k: rng.normal(size=(n, t, u)) for k, u in (("pool", 4), ("layer3", 8))}
        scores = experiment.refit_cv(data, y)
        for layer, x in data.items():
            hits = np.zeros((n, t), dtype=bool)
            ids = np.repeat(np.arange(n), t)
            for train, test in GroupKFold(3).split(ids, groups=ids):
                tr, te = np.unique(ids[train]), np.unique(ids[test])
                model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300, tol=1e-3))
                model.fit(x[tr, :4].reshape(-1, x.shape[-1]), np.repeat(y[tr], 4))
                pred = model.predict(x[te].reshape(-1, x.shape[-1])).reshape(-1, t)
                hits[te] = pred == y[te, None]
            np.testing.assert_array_equal(scores[layer], hits.mean(axis=1))

    def test_gap_magnitude_is_taken_after_pairing_within_seed(self):
        # Refit improves the clean arm by 0.25, but worsens the augmented arm by 0.125.
        fixed = np.array([[1, 0, 0, 0], [1, 1, 1, 0]])
        clean = {"pool": fixed, "cv": {"pool": np.array([1.0, 0.5])}}
        aug = {"pool": fixed, "cv": {"pool": np.array([0.25, 0.5])}}
        row = experiment.compare_probes(clean, aug, "pool", "cv")
        np.testing.assert_allclose(row["signed_reduction_ci95"], paired_t_ci([0.75, 0.0]))
        self.assertAlmostEqual(row["absolute_reduction"], 0.125)
        aug["cv"]["pool"] = np.array([0.75])
        with self.assertRaisesRegex(ValueError, "per image"):
            experiment.compare_probes(clean, aug, "pool", "cv")

    def test_probe_sign_test_counts_pairs_not_trials(self):
        self.assertEqual(matched_summary.paired_sign_test([1, 1, 1])["p_two_sided"], 0.25)
        self.assertEqual(matched_summary.paired_sign_test([1, 1, 0])["p_two_sided"], 0.5)
        self.assertEqual(matched_summary.paired_sign_test([1, -1, 0])["p_two_sided"], 1)
        self.assertIsNone(matched_summary.paired_sign_test([0, 0, 0])["p_two_sided"])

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

    def test_archived_pairs_and_rejection_of_invalid_history(self):
        for seed in MATCHED_SEEDS:
            with self.subTest(seed=seed):
                self.check_archived_pair(seed)

    def check_archived_pair(self, seed):
        suffix = matched_suffix(seed)
        result = json.loads((ROOT / f"activations/matched_noise{suffix}_results.json").read_text("utf8"))
        cfg = result["training"]
        rows = (ROOT / f"audit/matched_train{suffix}_log.jsonl").read_text("utf8").splitlines()
        pair = {"recipe": {k: cfg[k] for k in train_matched.RECIPE},
                "initial_sha256": dict(cfg["initial_sha256"]), "history": [json.loads(r) for r in rows]}
        experiment.validate_pair(pair, seed)
        np.testing.assert_array_equal(np.sum([r["sigma_counts"] for r in pair["history"]], axis=0),
                                      cfg["sigma_counts"])
        for r in [result["full_clean_test"], *result["by_sigma"].values(), *result["fixed_probes"].values()]:
            diff, lo, hi = r["delta_ci95"]
            self.assertAlmostEqual(r["aug"] - r["clean"], diff)
            self.assertLessEqual(lo, diff)
            self.assertGreaterEqual(hi, diff)
        pair["initial_sha256"]["aug"] = "other"
        with self.assertRaisesRegex(ValueError, "Initial"):
            experiment.validate_pair(pair, seed)
        pair["initial_sha256"] = cfg["initial_sha256"]
        pair["history"].pop()
        with self.assertRaisesRegex(ValueError, "160"):
            experiment.validate_pair(pair, seed)

    def test_across_seed_statistics_use_one_difference_per_pair(self):
        act = ROOT / "activations"
        summary = matched_summary.load_summary(act)
        self.assertEqual(summary, json.loads((act / "matched_seed_summary.json").read_text("utf8")))
        self.assertEqual(len(set(map(train_matched.checkpoint_path, MATCHED_SEEDS))), 3)
        for name, key in [("primary", summary["by_sigma"]["0.1"]), ("full_clean", summary["full_clean_test"])]:
            delta = np.array([r[name]["aug"] - r[name]["clean"] for r in summary["per_seed"]])
            gain = key["gain"]
            np.testing.assert_allclose([gain["mean"], gain["sd"], gain["min"], gain["max"]],
                                       [delta.mean(), delta.std(ddof=1), delta.min(), delta.max()], atol=1e-12)
        for methods in summary["probe_comparison"].values():
            for row in methods.values():
                gaps = row["mean_absolute_gap"]
                self.assertAlmostEqual(gaps["clean"] - gaps["aug"], row["absolute_reduction"]["mean"])
                self.assertAlmostEqual(np.std(row["by_seed"], ddof=1), row["absolute_reduction"]["sd"])

    def test_incomparable_repetitions_are_rejected(self):
        runs = [json.loads((ROOT / f"activations/matched_noise{matched_suffix(s)}_results.json").read_text("utf8"))
                for s in MATCHED_SEEDS]
        for bad in [runs[:2], [runs[0], runs[0], runs[2]]]:
            with self.assertRaisesRegex(ValueError, "seed"):
                matched_summary.summarize_runs(bad)
        for field, value, error in [
            ("train_ids_sha256", "wrong", "splits"),
            ("initial_sha256", runs[0]["training"]["initial_sha256"], "Repeated"),
        ]:
            bad = copy.deepcopy(runs)
            bad[1]["training"][field] = value
            with self.assertRaisesRegex(ValueError, error):
                matched_summary.summarize_runs(bad)
        bad = copy.deepcopy(runs)
        bad[2]["by_sigma"]["0.1"]["trials"] = 1
        with self.assertRaisesRegex(ValueError, "trial counts"):
            matched_summary.summarize_runs(bad)
        bad = copy.deepcopy(runs)
        bad[0]["probe_comparison"]["pool"]["cv"]["absolute_reduction"] += 0.01
        with self.assertRaisesRegex(ValueError, "change in probe gap"):
            matched_summary.summarize_runs(bad)
        row = runs[0]["by_sigma"]["0.1"]
        row["clean"], row["aug"] = row["aug"], row["clean"]
        with self.assertRaisesRegex(ValueError, "augmented minus clean"):
            matched_summary.summarize_runs(runs)
