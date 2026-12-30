"""Evaluate matched pairs on identical CIFAR-10 trials and summarize across training seeds."""
import argparse
import json
import tempfile

import numpy as np
import torch
import torchvision

from config import (ACT_DIR, COLORS, LR_C_CLEAN, MATCHED_SEEDS, NOISE_SEED_BASE, PIXEL_SIGMAS,
                    ROOT, SPLIT_SEED, TRIALS_NOISY, matched_suffix)
from data_utils import aligned_labels, build_model, load_meta, run_image_pass, to_aligned
from extract_activations import ids_hash, make_splits
from stats_utils import fit_scaler_lr, paired_t_ci, save_fig, save_json, setup_matplotlib
from matched_summary import PROBE_METHODS, PROBE_PROTOCOL, load_summary
from spawn_cv import run_spawn_cv_jobs
from train_matched import ARMS, RECIPE, checkpoint_path, state_hash
from train_noise_aug import make_train_val_loaders

PRIMARY = 0.1
LAYERS = ("layer3", "pool")


def validate_pair(pair, seed=MATCHED_SEEDS[0]):
    if pair["recipe"] != dict(RECIPE, seed=seed) or len(pair["history"]) != RECIPE["epochs"]:
        raise ValueError("Expected the final matched pair after 160 epochs")
    if pair["initial_sha256"]["clean"] != pair["initial_sha256"]["aug"]:
        raise ValueError("Initial model weights differ")
    for epoch, row in enumerate(pair["history"], 1):
        if row["epoch"] != epoch or sum(row["sigma_counts"]) != 45000:
            raise ValueError("Incomplete matched training history")


def paired_summary(clean, aug):
    """One paired observation per image, including for repeated noisy trials."""
    clean, aug = np.asarray(clean), np.asarray(aug)
    if clean.ndim != 2 or clean.shape != aug.shape or not clean.size:
        raise ValueError("Expected matching [image, trial] arrays")
    delta = aug.mean(axis=1) - clean.mean(axis=1)
    return {"clean": float(clean.mean()), "aug": float(aug.mean()),
            "delta_ci95": list(paired_t_ci(delta)), "n_images": len(delta), "trials": clean.shape[1],
            "images_higher": int((delta > 0).sum()), "images_lower": int((delta < 0).sum())}


def check_splits(meta, labels):
    expected = make_splits(labels)
    for split in ("clean_train", "noisy"):
        if (expected[split] != meta["splits"][split]
                or ids_hash(expected[split]) != meta["split_hashes"][split]):
            raise ValueError("Incorrect split for paired evaluation: " + split)
    if set(expected["clean_train"]).intersection(expected["noisy"]):
        raise ValueError("Probe training and evaluation images overlap")
    for sigma in PIXEL_SIGMAS:
        ds = meta["datasets"]["pix_s%03d" % round(sigma * 100)]
        if (ds["sigma"], ds["trials"], ds["seed"], ds["split"], ds["noise_type"]) != (
                sigma, TRIALS_NOISY, NOISE_SEED_BASE + 1000, "noisy", "pixel_gauss"):
            raise ValueError("Pixel noise protocol mismatch at sigma %g" % sigma)


def probe_hits(train_features, train_labels, test_features, test_labels, C):
    """Fit on one trial per training image and score every held-out trial."""
    if (train_features.shape[:2] != (len(train_labels), 1)
            or test_features.shape[0] != len(test_labels)):
        raise ValueError("Expected one fit trial per image and aligned test labels")
    scaler, probe, failed = fit_scaler_lr(train_features[:, 0], train_labels, C=C)
    if failed:
        raise RuntimeError("Probe fit reported a convergence warning")
    n, trials, units = test_features.shape
    pred = probe.predict(scaler.transform(test_features.reshape(-1, units)))
    return pred.reshape(n, trials) == test_labels[:, None]


def refit_cv(features, labels):
    """Use the section 6 protocol. Only out-of-fold per-image accuracies leave the worker."""
    n, trials = features[LAYERS[0]].shape[:2]
    if len(labels) != n or trials < PROBE_PROTOCOL["cv_train_trials"]:
        raise ValueError("Invalid probe trial count or labels")
    arrays, tasks = {}, []
    for key in LAYERS:
        if features[key].shape[:2] != (n, trials):
            raise ValueError("Different probe image or trial counts across layers")
        units = features[key].shape[-1]
        arrays[key] = [features[key].reshape(n * trials, units)]
        tasks.append(("refit", key, units, 0, range(units)))
    with tempfile.TemporaryDirectory(dir=ACT_DIR, prefix="matched_cv_") as cache:
        scores, failed = run_spawn_cv_jobs(
            arrays, np.repeat(labels, trials), n, trials, tasks, C=PROBE_PROTOCOL["cv_C"],
            n_splits=PROBE_PROTOCOL["cv_folds"], train_trials_per_img=PROBE_PROTOCOL["cv_train_trials"],
            max_workers=1, cache_dir=cache)
    if failed:
        raise RuntimeError("Cross-validated probe failed to converge")
    return {key: scores[("refit", key, features[key].shape[-1], 0)] for key in LAYERS}


def evaluate_model(model, meta, images, labels, device):
    """Align all predictions by base-image ID and trial before pairing the two models."""
    def forward(ids, sigma=0.0, features=False, trials=1, noise_seed=NOISE_SEED_BASE + 1000):
        keys = ("logits", *LAYERS) if features else ("logits",)
        d = run_image_pass(model, meta["unit_idx"], images, labels, ids, sigma=sigma,
                           trials=trials, noise_seed=noise_seed,
                           batch_size=meta["batch_size"], device=device, record_keys=keys,
                           order_seed=PROBE_PROTOCOL["order_seed"])
        result = {}
        for key in keys:
            arr, order = to_aligned(d, key)
            if not np.array_equal(order, ids) or arr.shape[1] != trials:
                raise ValueError("Image or trial alignment mismatch")
            result[key] = arr
        if not np.array_equal(aligned_labels(d), labels[ids]):
            raise ValueError("Label alignment mismatch")
        return result

    noisy = meta["splits"]["noisy"]
    train = meta["splits"]["clean_train"]
    clean = forward(np.arange(len(labels)))["logits"].argmax(-1) == labels[:, None]
    train_features = forward(train, features=True)
    # The extra control changes only the probe's training noise, keeping IDs, trial count and C fixed.
    noisy_train = forward(train, PRIMARY, features=True, trials=PROBE_PROTOCOL["same_images_trials"],
                          noise_seed=PROBE_PROTOCOL["same_images_noise_seed"])
    correct = {"all_clean": clean, "0": clean[noisy]}
    for s in PIXEL_SIGMAS:
        data = forward(noisy, s, features=s == PRIMARY, trials=TRIALS_NOISY)
        correct[f"{s:g}"] = data["logits"].argmax(-1) == labels[noisy, None]
        if s == PRIMARY:
            correct["cv"] = refit_cv(data, labels[noisy])
            correct["same_images"] = {}
            for key in LAYERS:
                correct[key] = probe_hits(train_features[key], labels[train], data[key], labels[noisy], LR_C_CLEAN)
                control = probe_hits(noisy_train[key], labels[train], data[key], labels[noisy],
                                     PROBE_PROTOCOL["same_images_C"])
                correct["same_images"][key] = control.mean(axis=1)
        print("Completed sigma", s, flush=True)
    return correct


def compare_probes(clean, aug, layer, method):
    """Pair by image. Distinguish a smaller absolute gap from a change in sign."""
    gaps, result = {}, {}
    for arm, model in (("clean", clean), ("aug", aug)):
        refit = model[method][layer]
        fixed = model[layer].mean(axis=1)
        if refit.shape != fixed.shape or not np.all((refit >= 0) & (refit <= 1)):
            raise ValueError("Expected one refit accuracy per image")
        gaps[arm] = refit - fixed
        result[arm] = float(refit.mean())
        result[arm + "_gap_ci95"] = list(paired_t_ci(gaps[arm]))
    result["signed_reduction_ci95"] = list(paired_t_ci(gaps["clean"] - gaps["aug"]))
    result["absolute_reduction"] = abs(result["clean_gap_ci95"][0]) - abs(result["aug_gap_ci95"][0])
    return result


def summarize(clean, aug):
    def contrast(key):
        return paired_summary(clean[key], aug[key])

    def gain(key):
        return aug[key].mean(axis=1) - clean[key].mean(axis=1)

    return {
        "full_clean_test": contrast("all_clean"),
        "by_sigma": {f"{s:g}": contrast(f"{s:g}") for s in [0.0, *PIXEL_SIGMAS]},
        "fixed_probes": {k: contrast(k) for k in LAYERS},
        "probe_comparison": {k: {m: compare_probes(clean, aug, k, m) for m in PROBE_METHODS}
                             for k in LAYERS},
        "gain_change_ci95": list(paired_t_ci(gain(f"{PRIMARY:g}") - gain("0"))),
    }


def plot_matched(result):
    plt = setup_matplotlib()
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(11.8, 4.3), layout="constrained")
    points = result["by_sigma"]
    x = np.array([float(s) for s in points])
    for key, label, marker, color in [("clean", "Clean training", "o", COLORS["slate"]),
                                     ("aug", "Noise augmentation", "s", COLORS["teal"])]:
        ax.plot(x, [100 * p[key] for p in points.values()], marker=marker, color=color, lw=2, label=label)
    ax.set(title="A. Mean accuracy across three training seeds",
           xlabel="Test noise σ", ylabel="10-class accuracy (%)", ylim=(0, 100))
    ax.set_xticks([0, 0.05, 0.1, 0.2, 0.3, 0.4], ["0", "0.05", "0.1", "0.2", "0.3", "0.4"])
    ax.axhline(10, ls=":", color="gray", lw=1)
    ax.legend(loc="upper right")

    gain = points[f"{PRIMARY:g}"]["gain"]
    center, low, high = np.array([r["primary"]["delta_ci95"] for r in result["per_seed"]]).T * 100
    y = np.arange(len(center))[::-1]
    diff.axvline(100 * gain["mean"], ls="--", color=COLORS["persimmon"], lw=1.5,
                 label=f"Mean {100 * gain['mean']:+.2f} pp    |    Across-seed SD {100 * gain['sd']:.2f} pp")
    diff.errorbar(center, y, xerr=[center - low, high - center], fmt="o", capsize=5, lw=2,
                  color=COLORS["teal"], label="95% paired CI across images within each seed")
    for value, level in zip(center, y):
        diff.annotate(f"{value:+.2f}", (value, level), xytext=(0, 9), textcoords="offset points",
                      ha="center", color=COLORS["teal_deep"], bbox=dict(facecolor="white", edgecolor="none", pad=1))
    diff.set(title=f"B. Augmented minus clean training at σ = {PRIMARY:g}",
             xlabel="Accuracy difference (percentage points)", ylim=(-1.05, len(y) - 0.45))
    diff.set_yticks(y, labels=[str(s) for s in result["seeds"]])
    diff.margins(x=0.12)
    diff.yaxis.grid(False)
    diff.legend(loc="lower center", fontsize=8.5, framealpha=1)
    fig.suptitle("Matched ResNet-20 training   |   1,500 shared test images")
    save_fig(fig, "fig19_matched_training.png")
    plt.close(fig)


def plot_probes(result):
    plt = setup_matplotlib()
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.3, 1]})
    probes = result["probe_comparison"]
    groups = [(k, arm) for k in LAYERS for arm in ARMS]
    x = np.arange(len(groups))
    for offset, label, color, source in [
        (-1, "Clean fixed", "slate", None),
        (0, "Noisy 3-fold CV", "teal", "cv"),
        (1, "Noisy, same training images", "persimmon", "same_images"),
    ]:
        acc = [100 * (result["fixed_probes"][k] if source is None else probes[k][source])[arm]
               for k, arm in groups]
        bars = ax.bar(x + offset * 0.28, acc, width=0.26, label=label, color=COLORS[color])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set(title="A. Mean probe accuracy across three training seeds",
           ylim=(0, 106), ylabel="10-class accuracy (%)")
    ax.set_xticks(x, [f"{k}\n{'Clean training' if arm == 'clean' else 'Augmented training'}"
                      for k, arm in groups])
    ax.xaxis.grid(False)
    ax.legend(loc="upper center", ncol=3, fontsize=8, columnspacing=1.15, frameon=False)

    rows = [(k, m) for m in PROBE_METHODS for k in LAYERS]
    values = 100 * np.array([probes[k][m]["by_seed"] for k, m in rows])
    y = np.arange(len(rows))[::-1]
    for i, (color, marker) in enumerate([("slate", "o"), ("teal", "s"), ("persimmon", "^")]):
        diff.scatter(values[:, i], y + (1 - i) * 0.16, color=COLORS[color], marker=marker,
                     s=39, label=str(result["seeds"][i]), zorder=3)
    diff.set_yticks(y, [k + (" · CV" if m == "cv" else " · same images") for k, m in rows])
    diff.set(title="B. Reduction in the absolute gap between probes",
             xlabel="Clean minus augmented gap (percentage points)", ylim=(-0.52, 4))
    diff.yaxis.grid(False)
    diff.axhline(1.5, ls=":", lw=1, color=COLORS["gray"])
    diff.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=False)
    diff.margins(x=0.12)
    fig.suptitle(f"Fixed and refitted readouts   |   1,500 shared test images at σ = {PRIMARY:g}")
    save_fig(fig, "fig19_matched_probes.png")
    plt.close(fig)


def evaluate_pair(seed, device, meta, images, labels, train_hash):
    pair = torch.load(checkpoint_path(seed), map_location="cpu", weights_only=True)
    validate_pair(pair, seed)
    legacy = seed == MATCHED_SEEDS[0] and "train_ids_sha256" not in pair
    if not legacy and (pair["split_seed"] != SPLIT_SEED or pair["train_ids_sha256"] != train_hash):
        raise ValueError("Different training split for seed %s" % seed)
    predictions, hashes = {}, {}
    model = build_model(pretrained=False, device=device)
    for k in ARMS:
        print("Evaluating", k, flush=True)
        model.load_state_dict(pair["models"][k])
        hashes[k] = state_hash(model)
        predictions[k] = evaluate_model(model, meta, images, labels, device)
    history = pair["history"]
    training = {k: pair[k] for k in ("initial_sha256", "device", "num_workers", "torch_version")}
    training.update(pair["recipe"], final_sha256=hashes, split_seed=SPLIT_SEED,
                    train_ids_sha256=train_hash, split_reconstructed=legacy,
                    sigma_counts=np.sum([r["sigma_counts"] for r in history], axis=0).tolist(),
                    training_seconds=round(sum(r["seconds"] for r in history), 2))
    result = summarize(predictions["clean"], predictions["aug"])
    result.update(training=training, primary_sigma=PRIMARY, noise_seed=NOISE_SEED_BASE + 1000,
                  split_hashes={k: meta["split_hashes"][k] for k in ("noisy", "clean_train")},
                  fixed_probe_C=LR_C_CLEAN, evaluation_device=device, probe_protocol=PROBE_PROTOCOL,
                  probe_train_images=len(meta["splits"]["clean_train"]), probe_batch_size=meta["batch_size"],
                  interval="Pointwise 95% paired t across images, conditional on one trained pair.")

    suffix = matched_suffix(seed)
    save_json(ACT_DIR / f"matched_noise{suffix}_results.json", result)
    log = ROOT / "audit" / f"matched_train{suffix}_log.jsonl"
    log.write_bytes("".join(json.dumps(r, allow_nan=False) + "\n" for r in history).encode("utf8"))
    print("Matched primary endpoint:", seed, result["by_sigma"][f"{PRIMARY:g}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, choices=MATCHED_SEEDS, help="Evaluate one pair without updating the summary")
    mode.add_argument("--summarize-only", action="store_true", help="Rebuild from per-seed result JSON files")
    args = ap.parse_args()
    if not args.summarize_only:
        meta = load_meta()
        test = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=False, download=False)
        labels = np.asarray(test.targets)
        check_splits(meta, labels)
        images = torch.from_numpy(test.data).permute(0, 3, 1, 2).contiguous().float() / 255
        # The first checkpoint predates storage of the split hash. Reconstruct the
        # original loader with its fixed split seed and check newer runs against it.
        loader, _, _ = make_train_val_loaders(ROOT, num_workers=0, seed=SPLIT_SEED)
        train_hash = ids_hash(loader.dataset.indices)
        del loader
        seeds = (args.seed,) if args.seed is not None else MATCHED_SEEDS
        for seed in seeds:
            evaluate_pair(seed, args.device, meta, images, labels, train_hash)
    if args.seed is None:
        result = load_summary(ACT_DIR)
        plot_matched(result)
        plot_probes(result)
        save_json(ACT_DIR / "matched_seed_summary.json", result)
        print("Across-seed results:", result["by_sigma"][f"{PRIMARY:g}"]["gain"])


if __name__ == "__main__":
    main()
