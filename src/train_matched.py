"""Train two CIFAR-10 ResNet-20s on the very same batches, with and without noise."""
import argparse
import copy
import hashlib
import json
import time

import torch

from config import CKPT_DIR, MATCHED_SEEDS, MEAN, MODEL_REVISION, ROOT, SPLIT_SEED, STD, matched_suffix
from data_utils import build_model
from extract_activations import ids_hash
from train_noise_aug import AUG_SIGMA_CHOICES, eval_tensors, make_train_val_loaders, train_step

RECIPE = dict(epochs=160, batch_size=128, lr=0.1, momentum=0.9, wd=5e-4, seed=MATCHED_SEEDS[0],
              model_revision=MODEL_REVISION, noisy_sigmas=AUG_SIGMA_CHOICES, clean_sigma=0.0)
ARMS = ("clean", "aug")


def checkpoint_path(seed):
    # Preserve the original pair and never resume one seed from another.
    return CKPT_DIR / f"matched_noise{matched_suffix(seed)}.pt"


def state_hash(model):
    digest = hashlib.sha256()
    for name, arr in model.state_dict().items():
        digest.update(name.encode())
        digest.update(arr.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def paired_inputs(x, sigmas, mean, std):
    # x is a single, already cropped/flipped batch. No in-place operations on x.
    idx = torch.randint(len(sigmas), (len(x), 1, 1, 1), device=x.device)
    perturbed = (x + sigmas[idx] * torch.randn_like(x)).clamp(0, 1)
    return {"clean": (x - mean) / std, "aug": (perturbed - mean) / std}, idx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=MATCHED_SEEDS[0], choices=MATCHED_SEEDS,
                        help="Training randomness only. CIFAR-10 splits remain fixed.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Continue both arms from the same completed epoch")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dev = torch.device(args.device)
    recipe = dict(RECIPE, seed=args.seed)
    path = checkpoint_path(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    model = build_model(pretrained=False, device=dev)
    models = {"clean": model, "aug": copy.deepcopy(model)}
    initial = {k: state_hash(m) for k, m in models.items()}
    if len(set(initial.values())) != 1:
        raise RuntimeError("Initial parameters differ")
    optim = {k: torch.optim.SGD(m.parameters(), lr=RECIPE["lr"], momentum=RECIPE["momentum"],
                               weight_decay=RECIPE["wd"]) for k, m in models.items()}
    sched = {k: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RECIPE["epochs"])
             for k, opt in optim.items()}
    scalers = {k: torch.amp.GradScaler("cuda") if dev.type == "cuda" else None for k in ARMS}
    history = []
    if path.exists() and args.resume:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["recipe"] != recipe or ck["initial_sha256"] != initial:
            raise ValueError("Matched checkpoint has different training settings or initialization")
        history = ck["history"]
        if len(history) == RECIPE["epochs"]:
            print("Both final models already available", flush=True)
            return
        for k in ARMS:
            models[k].load_state_dict(ck["models"][k])
            optim[k].load_state_dict(ck["optimizers"][k])
            sched[k].load_state_dict(ck["schedulers"][k])
            if scalers[k] is not None:
                scalers[k].load_state_dict(ck["scalers"][k])
        torch.set_rng_state(ck["torch_rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        print("Resuming both arms after epoch", len(history), flush=True)

    loader, val_x, val_y = make_train_val_loaders(ROOT, recipe["batch_size"], args.num_workers, seed=SPLIT_SEED)
    split_hash = ids_hash(loader.dataset.indices)
    if history and ck.get("train_ids_sha256", split_hash) != split_hash:
        raise ValueError("Training split differs from the checkpoint")
    sigmas = torch.tensor(AUG_SIGMA_CHOICES, device=dev)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    CKPT_DIR.mkdir(exist_ok=True)
    print("Matched training", args.seed, dev, initial, flush=True)
    for epoch in range(len(history) + 1, RECIPE["epochs"] + 1):
        started = time.monotonic()
        record = {"epoch": epoch, "lr": optim["clean"].param_groups[0]["lr"]}
        totals = {k: torch.zeros(2, device=dev) for k in ARMS}
        counts = torch.zeros(len(sigmas), dtype=torch.long, device=dev)
        for m in models.values():
            m.train()
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            inputs, idx = paired_inputs(x, sigmas, mean, std)
            counts.scatter_add_(0, idx.flatten(), torch.ones_like(y))
            for k in ARMS:
                out, loss = train_step(models[k], optim[k], scalers[k], inputs[k], y)
                totals[k][0] += loss * len(y)
                totals[k][1] += (out.argmax(1) == y).sum()
        record["sigma_counts"] = counts.tolist()
        for k in ARMS:
            sched[k].step()
            loss, acc = (totals[k] / len(loader.dataset)).tolist()
            record[k] = dict(train_loss=loss, train_acc=acc,
                             val_clean=eval_tensors(models[k], val_x, val_y, device=dev),
                             val_s01=eval_tensors(models[k], val_x, val_y, sigma=0.1, seed=9876, device=dev))
        record["seconds"] = round(time.monotonic() - started, 2)
        print(json.dumps(record, allow_nan=False), flush=True)
        history.append(record)
        # One atomic checkpoint keeps the two models at exactly the same epoch.
        pair = dict(recipe=recipe, initial_sha256=initial, history=history,
                    split_seed=SPLIT_SEED, train_ids_sha256=split_hash,
                    models={k: m.state_dict() for k, m in models.items()},
                    optimizers={k: o.state_dict() for k, o in optim.items()},
                    schedulers={k: s.state_dict() for k, s in sched.items()},
                    scalers={k: s.state_dict() if s else None for k, s in scalers.items()},
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                    device=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                    num_workers=args.num_workers, torch_version=str(torch.__version__))
        tmp = path.with_suffix(".tmp")
        torch.save(pair, tmp)
        tmp.replace(path)


if __name__ == "__main__":
    main()
