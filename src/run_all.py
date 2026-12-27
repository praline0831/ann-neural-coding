"""Reproduce the project from the raw images or from a complete activation set."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiment import NOISE_RUNS, SIGMA_FILES

ROOT = Path(__file__).resolve().parents[1]
ANALYSES = ("basics", "sdt", "info", "noise", "decoding", "corr_sweep")


def check_inputs(folder):
    """Reject incomplete or mixed runs before overwriting any analysis results."""
    files = ["meta.json", "clean.npz", *SIGMA_FILES.values()]
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        raise ValueError("Missing inputs: " + ", ".join(missing))
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    runs = meta["runs"]
    trials = meta["trials"]
    if (meta["sigma"] != NOISE_RUNS[None] or trials < 2
            or len(runs) != len(NOISE_RUNS) or {r["tag"]: r["sigma"] for r in runs} != NOISE_RUNS
            or any(r["trials"] != trials for r in runs)):
        raise ValueError("meta.json does not describe the eight expected noise levels")

    reference = None
    for name in files[1:]:
        clean = name == "clean.npz"
        repeats = 1 if clean else trials
        per_class = meta["n_clean_per_class" if clean else "n_noisy_per_class"]
        with np.load(folder / name) as data:
            ids = np.stack([data[k] for k in ("image_idx", "trial_idx", "labels")])
            img, trial, labels = ids
            unique, first, inverse = np.unique(img, return_index=True, return_inverse=True)
            if (len(unique) != per_class * len(meta["classes"])
                    or not np.all(np.bincount(labels[first], minlength=len(meta["classes"])) == per_class)
                    or not np.array_equal(labels, labels[first][inverse])
                    or trial.min() < 0 or trial.max() >= repeats
                    or not np.array_equal(np.sort(inverse * repeats + trial), np.arange(len(unique) * repeats))):
                raise ValueError(f"Inconsistent images, trials or labels in {name}")
            if not clean:
                if reference is None:
                    reference = ids
                elif not np.array_equal(ids, reference):
                    raise ValueError(f"Image or trial order differs in {name}")
            for key, units in meta["unit_idx"].items():
                layer = "pool" if key == "fc" else key
                if data[layer].shape != (len(img), len(units)):
                    raise ValueError(f"Unexpected shape for {layer} in {name}")
            if data["logits"].shape != (len(img), len(meta["classes"])):
                raise ValueError(f"Unexpected logits shape in {name}")


def run(script, *args):
    print(f"\n--- {script} {' '.join(args)} ---", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", "-u", str(ROOT / "src" / script), *args],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-only", action="store_true", help="reuse the nine local NPZ files")
    args = parser.parse_args()
    start = time.monotonic()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "8")
    if not args.analysis_only:
        run("extract_activations.py", "--all")
    try:
        check_inputs(ROOT / "activations")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(f"{exc}. Regenerate inputs with python src/extract_activations.py --all")
    print("Validated clean and eight noisy passes.", flush=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    for name in ANALYSES:
        run(f"analyze_{name}.py")
    print(f"Completed all six analyses in {time.monotonic() - start:.1f} s (total).")


if __name__ == "__main__":
    main()
