"""Descriptive comparisons of independent training runs paired within each seed."""
import json
import math
import statistics
from pathlib import Path

from config import (CLASSES, MATCHED_SEEDS, N_NOISY_PER_CLASS, PIXEL_SIGMAS, SPLIT_SEED,
                    TRIALS_NOISY, matched_suffix)


def describe(values):
    """Sample SD across seeds. No pooling of trials or image-level confidence limits."""
    return {"mean": statistics.mean(values), "sd": round(statistics.stdev(values), 14),
            "min": min(values), "max": max(values)}


def summarize_metric(rows, trials=TRIALS_NOISY, n=N_NOISY_PER_CLASS * len(CLASSES)):
    for row in rows:
        if (row["n_images"], row["trials"]) != (n, trials):
            raise ValueError("Unexpected image or trial counts for matched evaluation")
        if not math.isclose(row["aug"] - row["clean"], row["delta_ci95"][0], abs_tol=1e-12):
            raise ValueError("Expected paired gain in the direction augmented minus clean")
    return {"n_images": n, "trials": trials,
            "clean": statistics.mean(r["clean"] for r in rows),
            "aug": statistics.mean(r["aug"] for r in rows),
            "gain": describe([r["delta_ci95"][0] for r in rows])}


def summarize_runs(runs):
    seeds = [r["training"]["seed"] for r in runs]
    if tuple(seeds) != MATCHED_SEEDS:
        raise ValueError("Missing, duplicate, or incorrectly assigned training seed")
    first = runs[0]
    recipe = ("epochs", "batch_size", "lr", "momentum", "wd", "model_revision", "noisy_sigmas",
              "clean_sigma", "split_seed", "train_ids_sha256", "num_workers", "torch_version")
    protocol = ("noise_seed", "split_hashes", "primary_sigma", "fixed_probe_C", "evaluation_device")
    initial = set()
    for run in runs:
        tr = run["training"]
        if (tr["split_seed"] != SPLIT_SEED or any(tr[k] != first["training"][k] for k in recipe)
                or any(run[k] != first[k] for k in protocol)):
            raise ValueError("Training settings, data splits or evaluation protocols differ")
        if (tr["initial_sha256"]["clean"] != tr["initial_sha256"]["aug"]
                or tr["final_sha256"]["clean"] == tr["final_sha256"]["aug"]):
            raise ValueError("Invalid matched model weights")
        initial.add(tr["initial_sha256"]["clean"])
        change = run["by_sigma"]["0.1"]["delta_ci95"][0] - run["by_sigma"]["0"]["delta_ci95"][0]
        if not math.isclose(change, run["gain_change_ci95"][0], abs_tol=1e-12):
            raise ValueError("Inconsistent gain change on the shared images")
    if len(initial) != len(seeds):
        raise ValueError("Repeated initialization across training seeds")
    return {
        "seeds": seeds,
        "training": {k: first["training"][k] for k in recipe},
        "devices": sorted({r["training"]["device"] for r in runs}),
        "training_seconds": round(sum(r["training"]["training_seconds"] for r in runs), 2),
        **{k: first[k] for k in protocol},
        "statistic": "Unweighted mean, sample SD (ddof=1), min and max of augmented minus clean across seeds.",
        "per_seed": [{"seed": s, "primary": r["by_sigma"]["0.1"],
                      "full_clean": r["full_clean_test"]} for s, r in zip(seeds, runs)],
        "full_clean_test": summarize_metric([r["full_clean_test"] for r in runs], trials=1, n=10000),
        "by_sigma": {f"{s:g}": summarize_metric([r["by_sigma"][f"{s:g}"] for r in runs],
                                               trials=TRIALS_NOISY if s else 1)
                     for s in [0.0, *PIXEL_SIGMAS]},
        "fixed_probes": {k: summarize_metric([r["fixed_probes"][k] for r in runs])
                         for k in ("layer3", "pool")},
        "gain_change": describe([r["gain_change_ci95"][0] for r in runs]),
    }


def load_summary(act_dir):
    runs = []
    for seed in MATCHED_SEEDS:
        path = Path(act_dir) / f"matched_noise{matched_suffix(seed)}_results.json"
        runs.append(json.loads(path.read_text(encoding="utf8")))
    return summarize_runs(runs)
