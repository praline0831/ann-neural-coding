# -*- coding: utf-8 -*-
"""End-to-end one-command reproduction pipeline for the rigorous L4 ANN project.

Usage from repo root:
  python src/run_all.py                      # full pipeline (extraction -> training -> analyses -> report)
  python src/run_all.py --skip-extract       # reuse existing activation bundle directories in activations/
  python src/run_all.py --skip-train         # reuse m10d_final.pt and all three matched pairs

Notes on cache/disk hygiene:
  * Large activation bundles (.npy dirs under activations/<name>/) and model checkpoints are
    gitignored and are meant to live on large storage (e.g. server /data0). Nothing heavy is
    committed to git.
  * Matplotlib/TMP caches default to .cache_runtime/ inside repo (gitignored) unless already set
    in environment (so on servers set TMPDIR/MPLCONFIGDIR to a /data0 path to avoid small root disk).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from config import MATCHED_SEEDS, matched_suffix

ROOT = Path(__file__).resolve().parents[1]


def run_step(script_name, extra_args=None, log_name=None):
    script = ROOT / "src" / script_name
    cmd = [sys.executable, "-u", str(script)] + list(extra_args or [])
    t0 = time.time()
    print("=== [run_all] Running %s (args=%s) ===" % (script_name, extra_args or []), flush=True)
    env = dict(os.environ)
    cache_rt = ROOT / ".cache_runtime"
    for sub in ("mpl", "tmp", "xdg"):
        (cache_rt / sub).mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(cache_rt / "mpl"))
    env.setdefault("TMPDIR", str(cache_rt / "tmp"))
    env.setdefault("XDG_CACHE_HOME", str(cache_rt / "xdg"))
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if log_name:
        log_dir = ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        with open(log_dir / log_name, "w", encoding="utf-8") as lf:
            res = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        # Also mirror last lines to stdout
        txt = (log_dir / log_name).read_text(encoding="utf-8", errors="replace")
        for line in txt.strip().splitlines()[-8:]:
            print("   ", line, flush=True)
    else:
        res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    dt = time.time() - t0
    if res.returncode != 0:
        raise RuntimeError("Step %s failed with exit code %d" % (script_name, res.returncode))
    print("=== [run_all] Finished %s in %.1fs ===" % (script_name, dt), flush=True)
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--device", default=None, help="cuda or cpu (default auto: cuda if available else cpu)")
    args = ap.parse_args()

    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    if args.skip_train:
        pairs = [f"matched_noise{matched_suffix(s)}.pt" for s in MATCHED_SEEDS]
        for name in ["m10d_final.pt", *pairs]:
            if not (ROOT / "checkpoints" / name).is_file():
                raise FileNotFoundError("--skip-train requires checkpoints/" + name)
    summary = {"device_for_forward": device, "steps": {}}
    t_start = time.time()

    if not args.skip_extract:
        summary["steps"]["extract"] = run_step("extract_activations.py",
                                               ["--device", device, "--batch-size", "256", "--resume"],
                                               "extract.log")

    from data_utils import validate_dataset_bundle
    meta = json.loads((ROOT / "activations" / "meta.json").read_text(encoding="utf-8"))
    for ds_key in sorted(meta["datasets"]):
        validate_dataset_bundle(meta, ds_key)
    summary["validated_datasets"] = len(meta["datasets"])
    print("[run_all] Validated %d activation bundles." % len(meta["datasets"]), flush=True)

    if not args.skip_train:
        final_ck = ROOT / "checkpoints" / "m10d_final.pt"
        if final_ck.exists():
            print("[run_all] Existing m10d_final.pt found; pass fresh checkout without checkpoints to retrain. Using --resume for missing epochs.", flush=True)
        summary["steps"]["train_noise_aug"] = run_step(
            "train_noise_aug.py",
            ["--epochs", "160", "--batch-size", "128", "--num-workers", "8", "--tag", "m10d", "--resume"],
            "train_noise_aug.log")
        for seed in MATCHED_SEEDS:
            summary["steps"][f"train_matched_{seed}"] = run_step(
                "train_matched.py", ["--device", device, "--seed", str(seed), "--resume"],
                f"train_matched_{seed}.log")

    # Analyses ordered by data dependencies (decoding_results.json before robustness report cross-ref; build_report last)
    analysis_scripts = [
        "analyze_basics.py",
        "analyze_sdt.py",
        "analyze_decoding.py",
        "analyze_info.py",
        "analyze_noise.py",
        "analyze_corr_sweep.py",
        "analyze_internal_noise.py",
        "analyze_continuous_stimulus.py",
        "analyze_noise_aug.py",
        "analyze_matched.py",
        "analyze_robustness.py",
    ]
    for s in analysis_scripts:
        extra = ["--device", device] if s == "analyze_matched.py" else []
        summary["steps"][s] = run_step(s, extra, log_name=s.replace(".py", ".log"))

    summary["steps"]["export_tables"] = run_step("export_tables.py")
    if (ROOT / "src" / "build_report.py").exists():
        summary["steps"]["build_report"] = run_step("build_report.py")

    summary["total_seconds"] = round(time.time() - t_start, 1)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "run_all_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ALL PIPELINE STEPS COMPLETED in %.1fs" % summary["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
