# -*- coding: utf-8 -*-
"""Train ResNet-20 from scratch with Gaussian pixel-noise augmentation (M10-D).

Architecture and training recipe follow standard CIFAR-10 training (SGD + momentum + cosine LR,
random crop + horizontal flip), with per-sample random sigma drawn uniformly from a discrete set
including 0. Uses 45,000 train images + 5,000 held-out train-split validation images for monitoring;
CIFAR-10 test set is NEVER used for training or checkpoint selection. Primary checkpoint is the
pre-specified final epoch (final.pt). Checkpoints save full RNG/optimizer state for exact resume.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms

from config import CKPT_DIR, LOG_DIR, MEAN, ROOT, SPLIT_SEED, STD
from data_utils import build_model

AUG_SIGMA_CHOICES = [0.0, 0.02, 0.05, 0.1, 0.2]


def make_train_val_loaders(root, batch_size=128, num_workers=8, seed=SPLIT_SEED):
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    tf_val = transforms.ToTensor()
    full_train = torchvision.datasets.CIFAR10(root=str(root / "data"), train=True, download=False, transform=tf_train)
    targets = np.asarray(full_train.targets)
    rng = np.random.default_rng(seed)
    tr_idx, val_idx = [], []
    for c in range(10):
        ids_c = np.flatnonzero(targets == c)
        perm = rng.permutation(ids_c)
        tr_idx.extend(perm[:4500].tolist())
        val_idx.extend(perm[4500:].tolist())
    tr_idx, val_idx = sorted(tr_idx), sorted(val_idx)

    tr_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(full_train, tr_idx),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0, drop_last=False)

    raw_ds = torchvision.datasets.CIFAR10(root=str(root / "data"), train=True, download=False, transform=tf_val)
    val_imgs = torch.stack([raw_ds[i][0] for i in val_idx]).numpy()
    val_labels = np.asarray([int(targets[i]) for i in val_idx], dtype=np.int64)
    return tr_loader, val_imgs, val_labels


@torch.no_grad()
def eval_tensors(model, imgs_np, labels_np, sigma=0.0, seed=12345, device="cuda"):
    model.eval()
    mean_t = torch.tensor(MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    correct, total = 0, 0
    for b0 in range(0, len(imgs_np), 512):
        xb = torch.from_numpy(imgs_np[b0:b0 + 512]).float().to(device)
        if sigma > 0:
            gen = torch.Generator(device="cpu").manual_seed(seed + b0)
            z = torch.randn(xb.shape, generator=gen).to(device)
            xb = (xb + sigma * z).clamp(0.0, 1.0)
        xb = (xb - mean_t) / std_t
        logits = model(xb)
        yb = torch.from_numpy(labels_np[b0:b0 + 512]).to(device)
        correct += int((logits.argmax(1) == yb).sum().item())
        total += len(yb)
    model.train()
    return correct / max(total, 1)


def train_step(model, opt, scaler, inputs, labels):
    """One supervised update, shared by the original and matched experiments."""
    opt.zero_grad(set_to_none=True)
    if scaler is not None:
        with torch.amp.autocast("cuda"):
            out = model(inputs)
            loss = F.cross_entropy(out, labels)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    else:
        out = model(inputs)
        loss = F.cross_entropy(out, labels)
        loss.backward()
        opt.step()
    return out.detach(), loss.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="m10d")
    args = ap.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SPLIT_SEED)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(SPLIT_SEED)
        torch.backends.cudnn.benchmark = True

    model = build_model(pretrained=False, device=dev)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None

    last_path = CKPT_DIR / ("%s_last.pt" % args.tag)
    final_path = CKPT_DIR / ("%s_final.pt" % args.tag)
    best_path = CKPT_DIR / ("%s_best_val.pt" % args.tag)
    log_path = LOG_DIR / ("%s_train_log.jsonl" % args.tag)

    start_epoch = 0
    best_val_clean = 0.0
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_clean = float(ck.get("best_val_clean", 0.0))
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"].cpu())
        if dev.type == "cuda" and "cuda_rng" in ck and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        print("Resumed from epoch %d" % start_epoch, flush=True)

    tr_loader, val_imgs, val_labels = make_train_val_loaders(ROOT, batch_size=args.batch_size,
                                                                num_workers=args.num_workers)
    sig_tensor = torch.tensor(AUG_SIGMA_CHOICES, dtype=torch.float32, device=dev)
    mean_t = torch.tensor(MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        te = time.time()
        loss_sum, correct, n_seen = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb = xb.to(dev, non_blocking=True).float()
            yb = yb.to(dev, non_blocking=True)
            # per-sample sigma drawn uniformly from discrete choices (includes 0 clean fraction)
            idx_sig = torch.randint(0, len(AUG_SIGMA_CHOICES), (xb.shape[0], 1, 1, 1), device=dev)
            sig_b = sig_tensor[idx_sig]
            z = torch.randn_like(xb)
            xn = (xb + sig_b * z).clamp(0.0, 1.0)
            xn = (xn - mean_t) / std_t
            out, loss = train_step(model, opt, scaler, xn, yb)
            loss_sum += float(loss.item()) * len(yb)
            correct += int((out.argmax(1) == yb).sum().item())
            n_seen += len(yb)
        sched.step()

        val_clean = eval_tensors(model, val_imgs, val_labels, sigma=0.0, device=dev)
        val_s01 = eval_tensors(model, val_imgs, val_labels, sigma=0.1, seed=9876, device=dev)
        rec = {
            "epoch": epoch + 1, "train_loss": loss_sum / max(n_seen, 1),
            "train_acc": correct / max(n_seen, 1), "val_clean_acc": val_clean,
            "val_s01_acc": val_s01, "lr": float(opt.param_groups[0]["lr"]),
            "epoch_seconds": round(time.time() - te, 2), "elapsed_seconds": round(time.time() - t_start, 1),
        }
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

        best_val_clean = max(best_val_clean, val_clean)
        ck = {
            "epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(), "scaler": scaler.state_dict() if scaler is not None else None,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None,
            "best_val_clean": best_val_clean, "args": vars(args),
            "aug_sigma_choices": AUG_SIGMA_CHOICES,
        }
        torch.save(ck, last_path)
        if val_clean >= best_val_clean - 1e-12:
            torch.save({"epoch": epoch, "model": model.state_dict(), "val_clean": val_clean,
                        "aug_sigma_choices": AUG_SIGMA_CHOICES}, best_path)

    torch.save({"epoch": args.epochs - 1, "model": model.state_dict(),
                "aug_sigma_choices": AUG_SIGMA_CHOICES, "args": vars(args)}, final_path)
    done_marker = LOG_DIR / ("%s_train_done.json" % args.tag)
    done_marker.write_text(json.dumps({"done": True, "epochs": args.epochs,
                                       "total_seconds": round(time.time() - t_start, 1),
                                       "final_ckpt": str(final_path)}, indent=2), encoding="utf-8")
    print("TRAINING DONE in %.1fs -> %s" % (time.time() - t_start, final_path), flush=True)


if __name__ == "__main__":
    main()
