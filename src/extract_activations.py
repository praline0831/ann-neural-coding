# -*- coding: utf-8 -*-
"""
L4 project, step 1: extract "artificial neuron responses" from a pretrained CIFAR-10 ResNet-20.

Pass A (clean):  200 images/class, no noise        -> tuning curves (deck Basics: <r|s> = f(s))
Pass B (noisy):  100 images/class x N trials,      -> Fano factor / noise correlations / SDT
                 Gaussian input noise at --sigma
                 (same image + fresh noise each trial == same stimulus, repeated presentation)

Usage:
  python src/extract_activations.py --all                # clean + all eight noise levels
  python src/extract_activations.py                      # clean + noisy(0.1) full run
  python src/extract_activations.py --tag s02 --sigma 0.2   # extra noisy pass only -> activations/noisy_s02.npz

Image subsets and noise seeds are deterministic: identical across runs, so different-sigma
files are directly comparable (same images, same noise realizations).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision import transforms
from experiment import NOISE_RUNS, noisy_filename

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CONV_LAYERS = ["relu", "layer1", "layer2", "layer3"]
N_UNITS_PER_LAYER = 512
BATCH = 512
MODEL_REVISION = "786c16252c0fc58ee9adac063f8337cc4a7a497a"
UNIT_SEED = 1234


def build_model():
    # An explicit revision lets Torch Hub reuse the cache without probing the default branch.
    model = torch.hub.load(f"chenyaofo/pytorch-cifar-models:{MODEL_REVISION}",
                           "cifar10_resnet20", pretrained=True, trust_repo=True)
    model.eval()
    return model


def sample_unit_indices(model, seed=UNIT_SEED):
    """Deterministic subsample of (channel, position) units per conv layer."""
    named = dict(model.named_modules())
    rng = np.random.default_rng(seed)
    unit_idx = {}
    shapes = {}
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 32, 32)
        feats = {}
        hooks = []
        for name in CONV_LAYERS:
            hooks.append(named[name].register_forward_hook(
                lambda m, i, o, k=name: feats.__setitem__(k, o.shape[1:])))
        hooks.append(named["fc"].register_forward_hook(
            lambda m, i, o: feats.__setitem__("fc", (i[0].shape[1],))))
        model(dummy)
        for h in hooks:
            h.remove()
    for name in CONV_LAYERS + ["fc"]:
        n_units = int(np.prod(feats[name])) if len(feats[name]) > 0 else 0
        shapes[name] = list(feats[name])
        if name == "fc":
            unit_idx[name] = np.arange(n_units)
        else:
            unit_idx[name] = np.sort(rng.choice(n_units, N_UNITS_PER_LAYER, replace=False))
    return unit_idx, shapes


class Recorder:
    def __init__(self, model, unit_idx):
        named = dict(model.named_modules())
        self.feats = {}
        self.handles = []
        for name in CONV_LAYERS:
            self.handles.append(named[name].register_forward_hook(self._conv_hook(name)))
        self.handles.append(named["fc"].register_forward_hook(self._fc_hook()))
        self.unit_idx = unit_idx

    def _conv_hook(self, name):
        def fn(module, inp, out):
            flat = out.reshape(out.shape[0], -1)
            self.feats[name] = flat[:, self.unit_idx[name]].detach()
        return fn

    def _fc_hook(self):
        def fn(module, inp, out):
            self.feats["pool"] = inp[0].detach()
            self.feats["logits"] = out.detach()
        return fn

    def pop(self):
        f = self.feats
        self.feats = {}
        return {k: v.numpy().astype(np.float32) for k, v in f.items()}

    def remove(self):
        for h in self.handles:
            h.remove()


def balanced_indices(labels, per_class, rng):
    idx = []
    for c in range(10):
        cand = np.flatnonzero(labels == c)
        idx.append(rng.choice(cand, size=per_class, replace=False))
    return np.sort(np.concatenate(idx))


def run_pass(model, rec, dataset, img_idx, normalize, sigma, trials, seed):
    """sigma=0 & trials=1 -> clean pass; sigma>0 -> noisy trials."""
    rng = np.random.default_rng(seed)
    stored = {k: [] for k in CONV_LAYERS + ["pool", "logits"]}
    row_img, row_trial, row_label = [], [], []
    n_img = len(img_idx)
    for t in range(trials):
        if sigma > 0:
            torch.manual_seed(seed + 1000 + t)  # fresh noise per trial
        perm = rng.permutation(n_img)
        for b0 in range(0, n_img, BATCH):
            sel = img_idx[perm[b0:b0 + BATCH]]
            raw = torch.stack([dataset[i][0] for i in sel])      # [0,1] pixel space
            if sigma > 0:
                raw = (raw + sigma * torch.randn_like(raw)).clamp(0.0, 1.0)
            x = normalize(raw)
            with torch.no_grad():
                model(x)
            f = rec.pop()
            for k in stored:
                stored[k].append(f[k])
            row_img.append(sel)
            row_trial.append(np.full(len(sel), t, dtype=np.int16))
            row_label.append(np.asarray(dataset.targets)[sel].astype(np.int8))
    out = {k: np.concatenate(v, axis=0) for k, v in stored.items()}
    out["image_idx"] = np.concatenate(row_img).astype(np.int32)
    out["trial_idx"] = np.concatenate(row_trial)
    out["labels"] = np.concatenate(row_label)
    return out


def save_pass(path, arrays):
    # A partial write must not replace an earlier, usable run.
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def record_run(meta_path, meta, tag, sigma):
    """Publish the run only after its NPZ was successfully written."""
    runs = {r["tag"]: r for r in meta.get("runs", [])}
    runs[None] = {"tag": None, "sigma": meta["sigma"], "trials": meta["trials"]}
    runs[tag] = {"tag": tag, "sigma": sigma, "trials": meta["trials"]}
    meta["runs"] = sorted(runs.values(), key=lambda r: r["sigma"])
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(meta_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-clean-per-class", type=int, default=200)
    ap.add_argument("--n-noisy-per-class", type=int, default=100)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--sigma", type=float, help="noise level for a single pass")
    ap.add_argument("--seed", type=int, default=0)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="extract clean and all eight standard noise levels")
    mode.add_argument("--tag", help="extra noisy-only run -> activations/noisy_<tag>.npz")
    args = ap.parse_args()
    if args.all and args.sigma is not None:
        ap.error("--sigma is for a single pass only")
    if args.tag is not None and not args.tag.replace("_", "").replace("-", "").isalnum():
        ap.error("--tag must contain a name without path separators")
    sigma = args.sigma if args.sigma is not None else NOISE_RUNS.get(args.tag, 0.1)
    if not np.isfinite(sigma) or sigma <= 0 or min(args.trials, args.n_noisy_per_class, args.n_clean_per_class) < 1:
        ap.error("sigma, trials and per-class sample counts must be positive")

    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("TORCH_HOME", str(root / "data" / "torch"))
    output = root / "activations"
    output.mkdir(exist_ok=True)
    meta_path = output / "meta.json"
    if args.tag is not None:
        if not meta_path.exists() or not (output / "noisy.npz").exists():
            ap.error("extract the default pass before adding a tag")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("seed", "trials", "n_noisy_per_class"):
            if meta[key] != getattr(args, key):
                ap.error(f"{key} must match the default pass ({meta[key]})")

    model = build_model()
    unit_idx, shapes = sample_unit_indices(model)
    rec = Recorder(model, unit_idx)

    tf = transforms.Compose([transforms.ToTensor()])  # keep pixel space, normalize manually
    dataset = torchvision.datasets.CIFAR10(root=str(root / "data"), train=False,
                                           download=True, transform=tf)
    labels = np.asarray(dataset.targets)
    norm = transforms.Normalize(MEAN, STD)

    t0 = time.time()
    noisy_idx = balanced_indices(labels, args.n_noisy_per_class,
                                 np.random.default_rng(args.seed + 77))

    if args.tag is None:
        # ---- Pass A: clean ----
        clean_idx = balanced_indices(labels, args.n_clean_per_class,
                                     np.random.default_rng(args.seed))
        clean = run_pass(model, rec, dataset, clean_idx, norm, sigma=0.0, trials=1, seed=args.seed)
        acc = float((clean["logits"].argmax(1) == clean["labels"]).mean())
        print(f"[clean] n={len(clean_idx)}  model accuracy on subset = {acc:.3f}  ({time.time()-t0:.0f}s)")
        save_pass(output / "clean.npz", clean)
        meta = {
            "model": "cifar10_resnet20 (chenyaofo/pytorch-cifar-models)",
            "model_revision": MODEL_REVISION, "unit_seed": UNIT_SEED,
            "classes": CLASSES,
            "mean": MEAN, "std": STD,
            "conv_layers": CONV_LAYERS,
            "shapes": shapes,
            "unit_idx": {k: v.tolist() for k, v in unit_idx.items()},
            "n_clean_per_class": args.n_clean_per_class,
            "n_noisy_per_class": args.n_noisy_per_class,
            "trials": args.trials,
            "sigma": sigma,
            "seed": args.seed,
            "clean_subset_accuracy": acc,
        }
        if not args.all and meta_path.exists():
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
            keys = ("seed", "trials", "n_noisy_per_class", "unit_idx", "model_revision")
            if all(previous.get(k) == meta[k] for k in keys):
                meta["runs"] = [r for r in previous["runs"] if (output / noisy_filename(r["tag"])).exists()]

    # ---- noisy pass (same subset/seeds in every run) ----
    runs = NOISE_RUNS if args.all else {args.tag: sigma}
    for tag, level in runs.items():
        noisy = run_pass(model, rec, dataset, noisy_idx, norm, sigma=level,
                         trials=args.trials, seed=args.seed + 7)
        path = output / noisy_filename(tag)
        save_pass(path, noisy)
        record_run(meta_path, meta, tag, level)
        del noisy
        print(f"[noisy sigma={level}] n={len(noisy_idx)} x {args.trials} trials"
              f"  -> {path.name}  ({time.time()-t0:.0f}s)", flush=True)
    rec.remove()
    print("done.")


if __name__ == "__main__":
    main()
