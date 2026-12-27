# -*- coding: utf-8 -*-
"""Model loading, deterministic forward extraction, and alignment utilities."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

from config import (
    ACT_DIR, CLASSES, CONV_LAYERS, MEAN, MODEL_REVISION, N_POOL_UNITS,
    N_UNITS_PER_LAYER, PRETRAINED_WEIGHT_SHA256, ROOT, SPLIT_SEED, STD, UNIT_SEED,
)

LAYER_KEYS = CONV_LAYERS + ["gap_" + c for c in CONV_LAYERS] + ["pool", "logits"]


def get_hub_repo_dir():
    hub_dir = Path(torch.hub.get_dir())
    cand = hub_dir / ("chenyaofo_pytorch-cifar-models_" + MODEL_REVISION)
    if cand.is_dir() and (cand / "hubconf.py").is_file():
        return cand
    raise FileNotFoundError(
        "Pinned torch hub repo cache not found: %s. Prepare it with "
        "torch.hub.load('chenyaofo/pytorch-cifar-models:%s', 'cifar10_resnet20', pretrained=True)."
        % (cand, MODEL_REVISION)
    )


def get_checkpoint_path():
    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    cands = sorted(ckpt_dir.glob("cifar10_resnet20-*.pt"))
    if not cands:
        raise FileNotFoundError("cifar10_resnet20 checkpoint not found in " + str(ckpt_dir))
    return cands[0]


def build_model(pretrained=True, device=None):
    """Load the pinned ResNet-20 source and verify pretrained weights before use."""
    repo_dir = get_hub_repo_dir()
    model = torch.hub.load(str(repo_dir), "cifar10_resnet20", source="local",
                           pretrained=pretrained, trust_repo=True)
    if pretrained and weight_sha256() != PRETRAINED_WEIGHT_SHA256:
        raise RuntimeError("Pretrained checkpoint SHA-256 does not match the pinned experiment weight")
    if device is not None:
        model.to(device)
    model.eval()
    return model


def weight_sha256():
    p = get_checkpoint_path()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_unit_indices(model):
    named = dict(model.named_modules())
    shapes = {}
    feats = {}
    hooks = []

    def mk(nm):
        def hk(m, i, o):
            feats[nm] = tuple(o.shape[1:])
        return hk

    for name in CONV_LAYERS:
        hooks.append(named[name].register_forward_hook(mk(name)))
    hooks.append(named["fc"].register_forward_hook(lambda m, i, o: feats.__setitem__("fc", (i[0].shape[1],))))
    with torch.no_grad():
        dev = next(model.parameters()).device
        dummy = torch.zeros(2, 3, 32, 32, device=dev)
        model(dummy)
    for h in hooks:
        h.remove()
    unit_idx = {}
    rng = np.random.default_rng(UNIT_SEED)
    for name in CONV_LAYERS:
        shapes[name] = list(feats[name])
        n_flat = int(np.prod(feats[name]))
        unit_idx[name] = np.sort(rng.choice(n_flat, N_UNITS_PER_LAYER, replace=False)).tolist()
    shapes["fc"] = list(feats["fc"])
    unit_idx["pool"] = list(range(int(feats["fc"][0])))
    return unit_idx, shapes


class Recorder:
    """Hooks on conv layers, GAP of each conv layer, and fc input/output.

    Optional internal mask injection on one conv layer's output (after computing output,
    before downstream layers consume it). Inverted scaling keeps expected activation unchanged.
    """

    def __init__(self, model, unit_idx, mask_layer=None, mask_kind="elem", mask_p=0.0):
        self.feats = {}
        self.handles = []
        self.unit_idx = {k: torch.tensor(v, dtype=torch.long) for k, v in unit_idx.items()}
        self.mask_layer = mask_layer
        self.mask_kind = mask_kind
        self.mask_p = float(mask_p)
        named = dict(model.named_modules())
        for name in CONV_LAYERS:
            self.handles.append(named[name].register_forward_hook(self._conv_hook(name)))
        self.handles.append(named["fc"].register_forward_hook(self._fc_hook()))

    def _conv_hook(self, name):
        def fn(module, inp, out):
            out_rec = out
            if name == self.mask_layer and self.mask_p > 0:
                p = self.mask_p
                if self.mask_kind == "channel":
                    shape = (out.shape[0], out.shape[1], 1, 1)
                else:
                    shape = tuple(out.shape)
                mask = (torch.rand(shape, device=out.device, dtype=out.dtype) >= p).to(out.dtype)
                out_rec = out * mask / (1.0 - p)
            uidx = self.unit_idx[name].to(out.device)
            flat = out_rec.reshape(out_rec.shape[0], -1)
            self.feats[name] = flat[:, uidx].detach().cpu().numpy().astype(np.float32)
            self.feats["gap_" + name] = out_rec.mean(dim=(2, 3)).detach().cpu().numpy().astype(np.float32)
            # Returning tensor replaces module output for downstream layers (PyTorch hook contract).
            # Essential so internal masks propagate to GAP/pool/logits, not only recorded features.
            return out_rec
        return fn

    def _fc_hook(self):
        def fn(module, inp, out):
            self.feats["pool"] = inp[0].detach().cpu().numpy().astype(np.float32)
            self.feats["logits"] = out.detach().cpu().numpy().astype(np.float32)
        return fn

    def pop(self):
        f = self.feats
        self.feats = {}
        return f

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def run_image_pass(model, unit_idx, dataset_images, dataset_labels, img_indices,
                  sigma=0.0, trials=1, noise_type="pixel_gauss", noise_seed=50000,
                  batch_size=256, device="cuda", mask_layer=None, mask_kind="elem", mask_p=0.0):
    """Run forward passes with deterministic per-(trial, canonical-image-position) noise.

    Noise tensor for trial t is generated once in sorted-image order from a CPU generator seeded
    solely by (noise_seed, t), then indexed by batch position. Hence noise is independent of
    batch_size and permutation order, and identical across sigma values for the same noise_seed.
    """
    img_indices = np.asarray(img_indices, dtype=np.int64)
    order_idx = np.argsort(img_indices, kind="stable")
    canon_ids = img_indices[order_idx]  # sorted unique image indices
    n_img = len(canon_ids)
    labels_sorted = np.asarray([dataset_labels[int(i)] for i in canon_ids], dtype=np.int64)
    base_cpu = torch.stack([dataset_images[int(i)] for i in canon_ids]).float()  # (n_img,3,32,32) in [0,1]

    dev = torch.device(device)
    mean_t = torch.tensor(MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    base_dev = base_cpu.to(dev)

    model.eval()
    if mask_p > 0 and mask_layer is None:
        mask_layer = "layer3"
    rec = Recorder(model, unit_idx, mask_layer=mask_layer, mask_kind=mask_kind, mask_p=mask_p)

    stored = {k: [] for k in LAYER_KEYS}
    row_img, row_tr = [], []
    rng_perm = np.random.default_rng(noise_seed + 99991)

    for t in range(trials):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(noise_seed) * 100003 + int(t) + 17)
        z_norm = torch.randn(n_img, 3, 32, 32, generator=gen, dtype=torch.float32)
        u_unif = torch.rand(n_img, 3, 32, 32, generator=gen, dtype=torch.float32) * 2.0 - 1.0  # U(-1,1)

        if mask_p > 0:
            # Deterministic seed per trial for mask RNG on device
            torch.manual_seed(int(noise_seed) * 1009 + int(t) + 31)

        perm = rng_perm.permutation(n_img)
        for b0 in range(0, n_img, batch_size):
            bpos = perm[b0:b0 + batch_size]
            raw = base_dev[bpos].clone()
            if noise_type == "pixel_gauss" and sigma > 0:
                raw = (raw + float(sigma) * z_norm.to(dev)[bpos]).clamp(0.0, 1.0)
            elif noise_type == "pixel_uniform" and sigma > 0:
                amp = float(sigma) * np.sqrt(3.0)  # pre-clamp uniform std equals sigma
                raw = (raw + amp * u_unif.to(dev)[bpos]).clamp(0.0, 1.0)
            elif noise_type != "pixel_gauss" and noise_type != "pixel_uniform":
                raise ValueError("Unknown noise_type " + noise_type)
            x = (raw - mean_t) / std_t
            with torch.no_grad():
                model(x)
            f = rec.pop()
            for k in LAYER_KEYS:
                stored[k].append(f[k])
            row_img.append(canon_ids[bpos])
            row_tr.append(np.full(len(bpos), t, dtype=np.int32))

    rec.remove()
    out = {k: np.concatenate(v, axis=0) for k, v in stored.items()}
    out["image_idx"] = np.concatenate(row_img).astype(np.int32)
    out["trial_idx"] = np.concatenate(row_tr).astype(np.int32)
    out["labels"] = labels_sorted[np.searchsorted(canon_ids, out["image_idx"])].astype(np.int64)
    return out


def to_aligned(d, key, id_key="image_idx"):
    """Return ndarray of shape (n_ids, T, ...) aligned by sorted unique id_key then trial_idx.

    Uses PyTorch index_select (torch memory allocator) for large array gathering to avoid slow
    large numpy temporary allocations on hosts with heavy THP / memory-reclaim pressure.
    """
    A = np.asarray(d[key])
    ids = np.asarray(d[id_key], dtype=np.int64)
    tr = np.asarray(d["trial_idx"], dtype=np.int64)
    u_ids = np.unique(ids)
    n_img = len(u_ids)
    T = int(tr.max()) + 1
    if len(A) != n_img * T:
        raise ValueError("Row count mismatch: %d vs %d" % (len(A), n_img * T))
    i_rank = np.searchsorted(u_ids, ids)
    lin_t = torch.from_numpy(i_rank * T + tr)
    s_lin, order_t = torch.sort(lin_t)
    if not bool(torch.all(torch.diff(s_lin) > 0).item()):
        raise ValueError("Duplicate (%s, trial_idx) pairs found" % id_key)
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter('ignore', UserWarning)
        t_src = torch.from_numpy(A)
    sel_t = torch.index_select(t_src, 0, order_t)
    out_shape = (n_img, T) + tuple(A.shape[1:])
    out = sel_t.reshape(out_shape).numpy()
    return out, u_ids


def aligned_labels(d):
    """Labels aligned with axis 0 of to_aligned output; asserts label constant across trials."""
    A_lab, _ = to_aligned(d, "labels")
    if A_lab.ndim == 3:
        A_lab = A_lab[:, :, 0]
    if not np.all(A_lab == A_lab[:, :1]):
        raise ValueError("Inconsistent labels across trials of the same image")
    return A_lab[:, 0].astype(np.int64)


_DS_MMAP_CACHE = {}


def save_npz(path, d):
    """Save activation dictionary as an uncompressed .npy bundle directory for fast mmap loading.

    Accepts legacy path ending in .npz; writes bundle directory at path.with_suffix('') containing
    <key>.npy and manifest.json, atomically swapped into place. Never writes .npz zip archives.
    """
    import os
    import shutil
    path = Path(path)
    bundle_dir = path.with_suffix("")
    tmp_dir = bundle_dir.with_name(bundle_dir.name + "_writing_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    keys = list(d.keys())
    shapes = {}
    for k in keys:
        arr = np.asarray(d[k])
        shapes[k] = list(arr.shape)
        np.save(str(tmp_dir / (k + ".npy")), arr)
    (tmp_dir / "manifest.json").write_text(json.dumps({"keys": keys, "shapes": shapes}), encoding="utf-8")
    backup_old = None
    if bundle_dir.exists():
        backup_old = bundle_dir.with_name(bundle_dir.name + "_old_tmp")
        if backup_old.exists():
            shutil.rmtree(backup_old)
        os.rename(str(bundle_dir), str(backup_old))
    os.rename(str(tmp_dir), str(bundle_dir))
    if backup_old is not None and backup_old.exists():
        shutil.rmtree(backup_old)
    # Remove legacy .npz file if present at `path` to avoid duplicate disk usage on server
    if path.exists() and path.is_file():
        path.unlink()


def validate_dataset_bundle(meta, ds_key, act_dir=ACT_DIR):
    """Validate one committed bundle description against its on-disk arrays without modifying it."""
    info = meta["datasets"][ds_key]
    bundle_dir = (Path(act_dir) / info["file"]).with_suffix("")
    if not bundle_dir.is_dir():
        raise ValueError("Missing activation bundle for %s: %s" % (ds_key, bundle_dir))
    man = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    keys, shapes = man["keys"], man["shapes"]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate manifest keys in " + ds_key)
    required = set(LAYER_KEYS + ["image_idx", "trial_idx", "labels"])
    is_rotation = info.get("noise_type") == "rotation_gauss"
    if is_rotation:
        required.update(["stim_idx", "angle_idx", "theta_deg"])
    missing = required - set(keys)
    if missing:
        raise ValueError("Missing arrays for %s: %s" % (ds_key, sorted(missing)))

    arrays = {}
    for key in keys:
        path = bundle_dir / (key + ".npy")
        if not path.is_file():
            raise ValueError("Missing array file for %s: %s" % (ds_key, path))
        arr = np.load(path, mmap_mode="r")
        if list(arr.shape) != shapes[key]:
            raise ValueError("Manifest shape mismatch for %s/%s" % (ds_key, key))
        arrays[key] = arr

    trials = int(info["trials"])
    n_groups = int(info.get("n_stim", info["n_images"]))
    n_rows = n_groups * trials
    for key in LAYER_KEYS:
        if key in CONV_LAYERS:
            width = len(meta["unit_idx"][key])
        elif key.startswith("gap_"):
            width = int(meta["shapes"][key[4:]][0])
        elif key == "pool":
            width = len(meta["unit_idx"]["pool"])
        else:
            width = len(meta["classes"])
        if arrays[key].shape != (n_rows, width):
            raise ValueError("Unexpected shape for %s/%s: %s" % (ds_key, key, arrays[key].shape))
    for key in required - set(LAYER_KEYS) - {"theta_deg"}:
        if arrays[key].shape != (n_rows,):
            raise ValueError("Unexpected shape for %s/%s: %s" % (ds_key, key, arrays[key].shape))

    group_key = "stim_idx" if is_rotation else "image_idx"
    group = np.asarray(arrays[group_key])
    trial = np.asarray(arrays["trial_idx"])
    labels = np.asarray(arrays["labels"])
    unique, first, inverse = np.unique(group, return_index=True, return_inverse=True)
    if len(unique) != n_groups or not np.array_equal(labels, labels[first][inverse]):
        raise ValueError("Inconsistent stimuli or labels in " + ds_key)
    if trial.min() < 0 or trial.max() >= trials:
        raise ValueError("Trial index outside expected range in " + ds_key)
    if not np.array_equal(np.sort(inverse * trials + trial), np.arange(n_rows)):
        raise ValueError("Missing or duplicate stimulus/trial rows in " + ds_key)
    expected_images = np.asarray(meta["splits"][info["split"]], dtype=np.int64)
    if not np.array_equal(np.unique(arrays["image_idx"]), expected_images):
        raise ValueError("Image split mismatch in " + ds_key)
    if is_rotation and not np.allclose(arrays["theta_deg"], info["angles_deg"], rtol=0.0, atol=0.0):
        raise ValueError("Rotation angle grid mismatch in " + ds_key)
    return info


def load_dataset(meta, ds_key):
    """Load dataset as dict of numpy arrays / memmaps (mmap_mode='r' on bundle dirs).

    Cached per process by (ds_key, directory mtime). Works with bundle dirs and legacy .npz fallback.
    """
    info = meta["datasets"][ds_key]
    p = ACT_DIR / info["file"]
    bundle_dir = p.with_suffix("")
    if bundle_dir.is_dir():
        mtime = bundle_dir.stat().st_mtime
        ck = (str(bundle_dir), mtime)
        if ck in _DS_MMAP_CACHE:
            return _DS_MMAP_CACHE[ck], info
        man = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        d = {k: np.load(str(bundle_dir / (k + ".npy")), mmap_mode="r") for k in man["keys"]}
        _DS_MMAP_CACHE.clear()  # keep only latest dataset mmaps in cache (small metadata, OS page cache holds data)
        _DS_MMAP_CACHE[ck] = d
        return d, info
    # Legacy fallback: convert once to bundle dir then mmap
    with np.load(p) as zf:
        raw = {k: zf[k] for k in zf.files}
    save_npz(p, raw)
    return load_dataset(meta, ds_key)


def load_meta():
    return json.loads((ACT_DIR / "meta.json").read_text(encoding="utf-8"))


def trial_shuffle(arr, seed):
    """Permute trials (axis 1) independently per unit within each base image (axis 0) using torch."""
    t = torch.from_numpy(np.asarray(arr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.argsort(torch.rand(arr.shape, generator=gen, dtype=torch.float32), dim=1)
    out = torch.gather(t, 1, perm).numpy()
    return out


def load_bundle_from_dir(bundle_dir):
    """Load a saved .npy bundle directory into a plain dict of ndarrays."""
    bundle_dir = Path(bundle_dir)
    man = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    return {k: np.load(str(bundle_dir / (k + ".npy"))) for k in man["keys"]}
