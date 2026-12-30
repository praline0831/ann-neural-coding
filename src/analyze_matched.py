"""Matched training experiment. Evaluate the final pair using identical CIFAR-10 trials."""
import argparse
import json
import numpy as np
import torch
import torchvision

from config import (ACT_DIR, COLORS, LR_C_CLEAN, NOISE_SEED_BASE, PIXEL_SIGMAS, ROOT, TRIALS_NOISY)
from data_utils import aligned_labels, build_model, load_meta, run_image_pass, to_aligned
from extract_activations import ids_hash, make_splits
from stats_utils import fit_scaler_lr, paired_t_ci, save_fig, save_json, setup_matplotlib
from train_matched import ARMS, PAIR_PATH, RECIPE, state_hash

PRIMARY = 0.1
LAYERS = ("layer3", "pool")


def validate_pair(pair):
    if pair["recipe"] != RECIPE or len(pair["history"]) != RECIPE["epochs"]:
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
    for sigma in PIXEL_SIGMAS:
        ds = meta["datasets"]["pix_s%03d" % round(sigma * 100)]
        if (ds["sigma"], ds["trials"], ds["seed"], ds["split"], ds["noise_type"]) != (
                sigma, TRIALS_NOISY, NOISE_SEED_BASE + 1000, "noisy", "pixel_gauss"):
            raise ValueError("Pixel noise protocol mismatch at sigma %g" % sigma)


def evaluate_model(model, meta, images, labels, device):
    """Align all predictions by base-image ID and trial before pairing the two models."""
    def forward(ids, sigma=0.0, features=False):
        keys = ("logits", *LAYERS) if features else ("logits",)
        trials = TRIALS_NOISY if sigma else 1
        d = run_image_pass(model, meta["unit_idx"], images, labels, ids, sigma=sigma,
                           trials=trials, noise_seed=NOISE_SEED_BASE + 1000,
                           batch_size=meta["batch_size"], device=device, record_keys=keys)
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
    correct = {"all_clean": clean, "0": clean[noisy]}
    for s in PIXEL_SIGMAS:
        data = forward(noisy, s, features=s == PRIMARY)
        correct[f"{s:g}"] = data["logits"].argmax(-1) == labels[noisy, None]
        if s == PRIMARY:
            for key in LAYERS:
                scaler, probe, failed = fit_scaler_lr(train_features[key][:, 0], labels[train], C=LR_C_CLEAN)
                if failed:
                    raise RuntimeError("Fixed probe failed to converge on " + key)
                X = data[key].reshape(-1, data[key].shape[-1])
                pred = probe.predict(scaler.transform(X)).reshape(len(noisy), TRIALS_NOISY)
                correct[key] = pred == labels[noisy, None]
        print("Completed sigma", s, flush=True)
    return correct


def summarize(clean, aug):
    def contrast(key):
        return paired_summary(clean[key], aug[key])

    def gain(key):
        return aug[key].mean(axis=1) - clean[key].mean(axis=1)

    return {
        "full_clean_test": contrast("all_clean"),
        "by_sigma": {f"{s:g}": contrast(f"{s:g}") for s in [0.0, *PIXEL_SIGMAS]},
        "fixed_probes": {k: contrast(k) for k in LAYERS},
        "gain_change_ci95": list(paired_t_ci(gain(f"{PRIMARY:g}") - gain("0"))),
    }


def plot_matched(result):
    plt = setup_matplotlib()
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(11.2, 4.4), layout="constrained")
    points = result["by_sigma"]
    x = np.array([float(s) for s in points])
    for key, label, marker, color in [("clean", "Clean training", "o", COLORS["gray"]),
                                     ("aug", "Noise augmentation", "s", COLORS["teal"])]:
        ax.plot(x, [100 * p[key] for p in points.values()], marker=marker, color=color, lw=2, label=label)
    ax.set(title="A. Same architecture, initialization and training images",
           xlabel="Test noise σ", ylabel="10-class accuracy (%)", ylim=(0, 100))
    ax.axhline(10, ls=":", color="gray", lw=1)
    ax.legend(loc="upper right")
    center, lower, upper = np.array([r["delta_ci95"] for r in points.values()]).T * 100
    diff.axhline(0, ls=":", color="gray", lw=1)
    diff.errorbar(x, center, yerr=[center - lower, upper - center], fmt="o-", capsize=4,
                  color=COLORS["teal"], lw=1.7, label="Paired 95% CI across images")
    i = list(x).index(PRIMARY)
    diff.scatter([x[i]], [center[i]], color=COLORS["persimmon"], zorder=4)
    diff.annotate(f"σ = {PRIMARY:g}    {center[i]:+.2f} pp", (x[i], center[i]),
                  xytext=(12, -18), textcoords="offset points", color=COLORS["persimmon"])
    diff.margins(y=0.17)
    diff.set(title="B. Augmented minus clean training", xlabel="Test noise σ",
             ylabel="Accuracy difference (percentage points)")
    diff.legend(loc="lower right")
    for panel in (ax, diff):
        panel.set_xticks([0, 0.05, 0.1, 0.2, 0.3, 0.4], ["0", "0.05", "0.1", "0.2", "0.3", "0.4"])
    fig.suptitle("Matched ResNet-20 training   |   1,500 shared test images, one training seed")
    save_fig(fig, "fig19_matched_training.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    device = ap.parse_args().device
    pair = torch.load(PAIR_PATH, map_location="cpu", weights_only=True)
    validate_pair(pair)
    meta = load_meta()
    test = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=False, download=False)
    labels = np.asarray(test.targets)
    check_splits(meta, labels)
    images = torch.from_numpy(test.data).permute(0, 3, 1, 2).contiguous().float() / 255
    predictions, hashes = {}, {}
    model = build_model(pretrained=False, device=device)
    for k in ARMS:
        print("Evaluating", k, flush=True)
        model.load_state_dict(pair["models"][k])
        hashes[k] = state_hash(model)
        predictions[k] = evaluate_model(model, meta, images, labels, device)
    history = pair["history"]
    training = {k: pair[k] for k in ("initial_sha256", "device", "num_workers", "torch_version")}
    training.update(RECIPE, final_sha256=hashes,
                    sigma_counts=np.sum([r["sigma_counts"] for r in history], axis=0).tolist(),
                    training_seconds=round(sum(r["seconds"] for r in history), 2))
    result = summarize(predictions["clean"], predictions["aug"])
    result.update(training=training, primary_sigma=PRIMARY, noise_seed=NOISE_SEED_BASE + 1000,
                  split_hashes={k: meta["split_hashes"][k] for k in ("noisy", "clean_train")},
                  fixed_probe_C=LR_C_CLEAN, evaluation_device=device,
                  interval="Pointwise 95% paired t across images, conditional on one trained pair.")
    plot_matched(result)
    save_json(ACT_DIR / "matched_noise_results.json", result)
    log = ROOT / "audit" / "matched_train_log.jsonl"
    log.write_bytes("".join(json.dumps(r, allow_nan=False) + "\n" for r in history).encode("utf8"))
    print("Matched primary endpoint:", result["by_sigma"][f"{PRIMARY:g}"])


if __name__ == "__main__":
    main()
