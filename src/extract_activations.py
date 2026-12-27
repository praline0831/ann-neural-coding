# -*- coding: utf-8 -*-
"""Extract all clean, noisy, mask, robustness, and rotation activation datasets.

Writes activation bundles to ACT_DIR as uncompressed .npy directory bundles (each containing
<key>.npy plus manifest.json, gitignored via activations/*/). meta.json maps dataset keys to file
stems (legacy `.npz` suffixes are stripped by load_dataset to locate each bundle directory).
"""
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import sklearn
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms.functional import gaussian_blur

from config import (
    ACT_DIR, CLASSES, CONV_LAYERS, MASK_PS, MASK_SEED_BASE, MASK_TRIALS, MEAN,
    MODEL_REVISION, N_CLEAN_PER_CLASS, N_NOISY_PER_CLASS, N_ROB_PER_CLASS,
    NOISE_SEED_BASE, PIXEL_SIGMAS, ROB_SIGMAS, ROB_TRIALS, ROOT, ROT_PER_CLASS,
    SPLIT_SEED, STD, TRIALS_NOISY, UNIF_SIGMAS, UNIF_TRIALS,
)
from data_utils import (
    LAYER_KEYS, Recorder, build_model, run_image_pass, sample_unit_indices,
    save_npz, validate_dataset_bundle, weight_sha256,
)

ROT_ANGLES_DEG = np.linspace(0.0, 350.0, 36).tolist()
ROT_SIGMAS = [0.02, 0.05]
ROT_TRIALS = 30
ROT_BLUR_SIGMA = 0.8


def sigma_tag(s):
    return "s" + ("%03d" % int(round(float(s) * 100)))


def ids_hash(ids):
    arr = np.sort(np.asarray(ids, dtype=np.int64)).tobytes()
    return hashlib.sha256(arr).hexdigest()


def make_splits(labels):
    rng = np.random.default_rng(SPLIT_SEED)
    clean_tr, clean_val, clean_all = [], [], []
    noisy_a, noisy_b, noisy_all = [], [], []
    rob_all, rot_all = [], []
    labels = np.asarray(labels)
    for c in range(10):
        pool_c = np.sort(np.flatnonzero(labels == c))
        perm = rng.permutation(pool_c)
        n_cl = N_CLEAN_PER_CLASS
        n_no = N_NOISY_PER_CLASS
        n_ro = N_ROB_PER_CLASS
        n_rt = ROT_PER_CLASS
        seg_cl = perm[:n_cl]
        seg_no = perm[n_cl:n_cl + n_no]
        seg_ro = perm[n_cl + n_no:n_cl + n_no + n_ro]
        seg_rt = perm[n_cl + n_no + n_ro:n_cl + n_no + n_ro + n_rt]
        clean_tr.extend(seg_cl[:140].tolist())
        clean_val.extend(seg_cl[140:].tolist())
        clean_all.extend(seg_cl.tolist())
        noisy_a.extend(seg_no[:n_no // 2].tolist())
        noisy_b.extend(seg_no[n_no // 2:].tolist())
        noisy_all.extend(seg_no.tolist())
        rob_all.extend(seg_ro.tolist())
        rot_all.extend(seg_rt.tolist())
    splits = {
        "clean": sorted(clean_all), "clean_train": sorted(clean_tr), "clean_val": sorted(clean_val),
        "noisy": sorted(noisy_all), "noisy_halfA": sorted(noisy_a), "noisy_halfB": sorted(noisy_b),
        "rob": sorted(rob_all), "rot": sorted(rot_all),
    }
    for k, v in splits.items():
        splits[k] = [int(x) for x in v]
    # Strict pairwise disjointness across major split groups
    for a_name, b_name in [("clean", "noisy"), ("clean", "rob"), ("clean", "rot"),
                           ("noisy", "rob"), ("noisy", "rot"), ("rob", "rot")]:
        inter = set(splits[a_name]) & set(splits[b_name])
        assert len(inter) == 0, "Split overlap between %s and %s: %d" % (a_name, b_name, len(inter))
    return splits


def run_rotation_pass(model, unit_idx, dataset_images, dataset_labels, rot_base_ids,
                      angles_deg, sigma, trials, noise_seed, blur_sigma=0.8,
                      batch_size=256, device="cuda"):
    base_cpu = torch.stack([dataset_images[int(i)] for i in rot_base_ids]).float()
    K = len(rot_base_ids)
    A = len(angles_deg)
    pre_cpu = gaussian_blur(base_cpu, kernel_size=[5, 5], sigma=[blur_sigma, blur_sigma])

    stim_base_pos = np.repeat(np.arange(K), A).astype(np.int64)      # n_stim = K*A, row-major (k, a)
    stim_ang_pos = np.tile(np.arange(A), K).astype(np.int64)
    n_stim = len(stim_base_pos)

    rad = torch.deg2rad(torch.tensor(angles_deg, dtype=torch.float32))
    cos_t, sin_t = torch.cos(rad), torch.sin(rad)
    mats = torch.zeros(A, 2, 3, dtype=torch.float32)
    mats[:, 0, 0] = cos_t
    mats[:, 0, 1] = -sin_t
    mats[:, 1, 0] = sin_t
    mats[:, 1, 1] = cos_t

    dev = torch.device(device)
    pre_dev = pre_cpu.to(dev)
    mats_dev = mats.to(dev)
    grid = F.affine_grid(mats_dev, size=(A, 3, 32, 32), align_corners=False)
    mean_t = torch.tensor(MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)

    model.eval()
    rec = Recorder(model, unit_idx)
    stored = {k: [] for k in LAYER_KEYS}
    row_stim, row_tr = [], []
    rng_perm = np.random.default_rng(noise_seed + 12345)

    for t in range(trials):
        gen = torch.Generator(device="cpu").manual_seed(int(noise_seed) * 100003 + int(t) + 17)
        z_norm = torch.randn(n_stim, 3, 32, 32, generator=gen, dtype=torch.float32)
        perm = rng_perm.permutation(n_stim)
        for b0 in range(0, n_stim, batch_size):
            bs = perm[b0:b0 + batch_size]
            img_b = pre_dev[stim_base_pos[bs]]
            g_b = grid[stim_ang_pos[bs]]
            rot = F.grid_sample(img_b, g_b, mode="bilinear", padding_mode="reflection", align_corners=False)
            raw = (rot + float(sigma) * z_norm.to(dev)[bs]).clamp(0.0, 1.0)
            x = (raw - mean_t) / std_t
            with torch.no_grad():
                model(x)
            f = rec.pop()
            for k in LAYER_KEYS:
                stored[k].append(f[k])
            row_stim.append(bs)
            row_tr.append(np.full(len(bs), t, dtype=np.int32))
    rec.remove()

    stim_arr = np.concatenate(row_stim).astype(np.int32)
    out = {k: np.concatenate(v, axis=0) for k, v in stored.items()}
    out["stim_idx"] = stim_arr
    out["image_idx"] = np.asarray(rot_base_ids, dtype=np.int32)[stim_base_pos[stim_arr]]
    out["angle_idx"] = stim_ang_pos[stim_arr].astype(np.int32)
    out["theta_deg"] = np.asarray(angles_deg, dtype=np.float64)
    out["trial_idx"] = np.concatenate(row_tr).astype(np.int32)
    labs = np.asarray([dataset_labels[int(i)] for i in rot_base_ids], dtype=np.int64)
    out["labels"] = labs[stim_base_pos[stim_arr]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--resume", action="store_true", help="Skip datasets already present on disk")
    ap.add_argument("--only", default=None, help="Comma-separated group or keys: masks (internal masks only) or specific dataset keys")
    args = ap.parse_args()

    t0 = time.time()
    ACT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    print("Device:", dev, torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU", flush=True)

    model = build_model(pretrained=True, device=dev)
    unit_idx, shapes = sample_unit_indices(model)

    dataset = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=False, download=False,
                                           transform=torchvision.transforms.ToTensor())
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])  # keep tensor of all test imgs once
    targets = [int(y) for y in dataset.targets]
    labels_arr = np.asarray(targets)

    # quick clean sanity accuracy on 2000-image clean split
    splits = make_splits(labels_arr)
    meta_path = ACT_DIR / "meta.json"
    datasets_meta = {}

    jobs = []  # list of (key, ds_desc, callable returning dict)
    jobs.append(("clean", {"file": "clean.npz", "split": "clean", "sigma": 0.0, "noise_type": "clean",
                           "trials": 1, "n_images": len(splits["clean"])},
                 lambda: run_image_pass(model, unit_idx, images, targets, splits["clean"],
                                        sigma=0.0, trials=1, noise_type="pixel_gauss",
                                        noise_seed=NOISE_SEED_BASE, batch_size=args.batch_size, device=args.device)))

    for s in PIXEL_SIGMAS:
        key = "pix_" + sigma_tag(s)
        fn = "noisy_" + sigma_tag(s) + ".npz"
        jobs.append((key, {"file": fn, "split": "noisy", "sigma": float(s), "noise_type": "pixel_gauss",
                           "trials": TRIALS_NOISY, "n_images": len(splits["noisy"]), "seed": NOISE_SEED_BASE + 1000},
                     lambda s=s, seed=NOISE_SEED_BASE + 1000: run_image_pass(
                         model, unit_idx, images, targets, splits["noisy"], sigma=s, trials=TRIALS_NOISY,
                         noise_type="pixel_gauss", noise_seed=seed, batch_size=args.batch_size, device=args.device)))

    for s in UNIF_SIGMAS:
        key = "unif_" + sigma_tag(s)
        fn = "unif_" + sigma_tag(s) + ".npz"
        jobs.append((key, {"file": fn, "split": "noisy", "sigma": float(s), "noise_type": "pixel_uniform",
                           "trials": UNIF_TRIALS, "n_images": len(splits["noisy"]), "seed": NOISE_SEED_BASE + 2000},
                     lambda s=s, seed=NOISE_SEED_BASE + 2000: run_image_pass(
                         model, unit_idx, images, targets, splits["noisy"], sigma=s, trials=UNIF_TRIALS,
                         noise_type="pixel_uniform", noise_seed=seed, batch_size=args.batch_size, device=args.device)))

    for kind in ("elem", "channel"):
        for p in MASK_PS:
            tag = "p%02d" % int(round(p * 100))
            key = "mask_%s_%s" % (kind, tag)
            fn = "mask_%s_%s.npz" % (kind, tag)
            jobs.append((key, {"file": fn, "split": "noisy", "sigma": 0.0, "noise_type": "internal_mask",
                               "mask_layer": "layer3", "mask_kind": kind, "mask_p": float(p),
                               "trials": MASK_TRIALS, "n_images": len(splits["noisy"]), "seed": MASK_SEED_BASE},
                         lambda kind=kind, p=p, seed=MASK_SEED_BASE: run_image_pass(
                             model, unit_idx, images, targets, splits["noisy"], sigma=0.0, trials=MASK_TRIALS,
                             noise_type="pixel_gauss", noise_seed=seed, batch_size=args.batch_size,
                             device=args.device, mask_layer="layer3", mask_kind=kind, mask_p=p)))

    for s in ROB_SIGMAS:
        key = "rob_" + sigma_tag(s)
        fn = "rob_" + sigma_tag(s) + ".npz"
        jobs.append((key, {"file": fn, "split": "rob", "sigma": float(s), "noise_type": "pixel_gauss",
                           "trials": ROB_TRIALS, "n_images": len(splits["rob"]), "seed": NOISE_SEED_BASE + 3000},
                     lambda s=s, seed=NOISE_SEED_BASE + 3000: run_image_pass(
                         model, unit_idx, images, targets, splits["rob"], sigma=s, trials=ROB_TRIALS,
                         noise_type="pixel_gauss", noise_seed=seed, batch_size=args.batch_size, device=args.device)))

    for s in ROT_SIGMAS:
        key = "rot_" + sigma_tag(s)
        fn = "rot_" + sigma_tag(s) + ".npz"
        n_stim_rot = len(splits["rot"]) * len(ROT_ANGLES_DEG)
        jobs.append((key, {"file": fn, "split": "rot", "sigma": float(s), "noise_type": "rotation_gauss",
                           "trials": ROT_TRIALS, "n_images": len(splits["rot"]), "n_stim": n_stim_rot,
                           "angles_deg": ROT_ANGLES_DEG, "blur_sigma": ROT_BLUR_SIGMA,
                           "seed": NOISE_SEED_BASE + 4000},
                     lambda s=s, seed=NOISE_SEED_BASE + 4000: run_rotation_pass(
                         model, unit_idx, images, targets, splits["rot"], ROT_ANGLES_DEG, s, ROT_TRIALS,
                         seed, blur_sigma=ROT_BLUR_SIGMA, batch_size=args.batch_size, device=args.device)))

    # Optional subset selection with merge-safe meta update
    only_keys = None
    if args.only:
        parts = [x.strip() for x in args.only.split(",") if x.strip()]
        if parts == ["masks"]:
            only_keys = {j[0] for j in jobs if j[1]["noise_type"] == "internal_mask"}
        else:
            only_keys = set(parts)
        jobs = [j for j in jobs if j[0] in only_keys]
        print("Running subset of jobs (%d): %s" % (len(jobs), sorted(only_keys)), flush=True)

    # Reuse only bundles produced by the same model, unit sample, splits and exact dataset settings.
    reusable_meta = None
    if args.resume and meta_path.exists():
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        if (prev.get("model_revision") == MODEL_REVISION
                and prev.get("weight_sha256") == weight_sha256()
                and prev.get("splits") == splits
                and prev.get("unit_idx") == unit_idx
                and prev.get("shapes") == shapes):
            reusable_meta = prev
        else:
            print("Existing metadata is incompatible; previously saved datasets will not be skipped.", flush=True)

    # clean accuracy from clean pass
    clean_acc = None
    for idx, (key, desc, maker) in enumerate(jobs):
        out_path = ACT_DIR / desc["file"]
        if (reusable_meta is not None
                and reusable_meta.get("datasets", {}).get(key) == desc):
            try:
                validate_dataset_bundle(reusable_meta, key)
            except (ValueError, TypeError, KeyError, OSError, EOFError) as exc:
                print("[%d/%d] regenerate invalid bundle %s: %s" % (idx + 1, len(jobs), key, exc), flush=True)
            else:
                datasets_meta[key] = desc
                print("[%d/%d] skip validated %s" % (idx + 1, len(jobs), key), flush=True)
                continue
        ts = time.time()
        d = maker()
        save_npz(out_path, d)
        datasets_meta[key] = desc
        if key == "clean":
            clean_acc = float((d["logits"].argmax(1) == d["labels"]).mean())
        print("[%d/%d] %-20s n_rows=%d sigma=%s -> %s (%.1fs, total %.0fs)" % (
            idx + 1, len(jobs), key, len(d["labels"]), desc["sigma"], desc["file"],
            time.time() - ts, time.time() - t0), flush=True)
        # persist partial meta for crash-safe --resume
        if only_keys is not None and meta_path.exists():
            prev_m = json.loads(meta_path.read_text(encoding="utf-8"))
            mds = dict(prev_m.get("datasets", {}))
            mds.update(datasets_meta)
            _write_meta(meta_path, unit_idx, shapes, splits, mds, args, dev, ts, clean_acc=clean_acc)
        else:
            _write_meta(meta_path, unit_idx, shapes, splits, datasets_meta, args, dev, ts, clean_acc=clean_acc)

    # compute clean accuracy from saved clean bundle or npz
    if (ACT_DIR / "clean").exists():
        from data_utils import load_bundle_from_dir
        cd = load_bundle_from_dir(ACT_DIR / "clean")
        clean_acc = float((cd["logits"].argmax(1) == cd["labels"]).mean())
    else:
        with np.load(ACT_DIR / "clean.npz") as zf:
            clean_acc = float((zf["logits"].argmax(1) == zf["labels"]).mean())
    if only_keys is not None and meta_path.exists():
        prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        merged_ds = dict(prev_meta.get("datasets", {}))
        merged_ds.update(datasets_meta)
        _write_meta(meta_path, unit_idx, shapes, splits, merged_ds, args, dev, t0, clean_acc=clean_acc)
    else:
        _write_meta(meta_path, unit_idx, shapes, splits, datasets_meta, args, dev, t0, clean_acc=clean_acc)
    print("ALL EXTRACTION DONE. clean subset accuracy = %.4f, total %.1fs" % (clean_acc, time.time() - t0), flush=True)


def _write_meta(meta_path, unit_idx, shapes, splits, datasets_meta, args, dev, t_start, clean_acc=None):
    import data_utils as du
    meta = {
        "model": "cifar10_resnet20 (chenyaofo/pytorch-cifar-models, local cache)",
        "model_revision": MODEL_REVISION,
        "weight_sha256": weight_sha256() if Path_exists_ckpt() else None,
        "classes": CLASSES,
        "mean": MEAN, "std": STD,
        "conv_layers": CONV_LAYERS,
        "shapes": shapes,
        "unit_idx": unit_idx,
        "n_units_per_layer": len(unit_idx["layer3"]),
        "splits": splits,
        "split_hashes": {k: ids_hash(v) for k, v in splits.items()},
        "split_seed": SPLIT_SEED,
        "unit_seed": 1234,
        "batch_size": args.batch_size,
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "datasets": datasets_meta,
        "clean_subset_accuracy": clean_acc if clean_acc is not None else meta_clean(meta_path),
        "rotation_angles_deg": ROT_ANGLES_DEG,
    }
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(meta_path)


def meta_clean(meta_path):
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8")).get("clean_subset_accuracy")
        except Exception:
            return None
    return None


def Path_exists_ckpt():
    from data_utils import get_checkpoint_path
    try:
        return get_checkpoint_path().exists()
    except Exception:
        return False


if __name__ == "__main__":
    main()
