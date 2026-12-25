# -*- coding: utf-8 -*-
"""
L4 project, step 7: noise-correlation strength vs population information —
the ANN analogue of the deck's "Noise structure affects neural coding"
(deck p66-68, Zohary et al. 1994 style sweep).

  Fig 15: population information vs population size N, for imposed noise
          correlation strengths c, with the real sigma=0.1 ANN data overlaid.

Method (Gaussian moment-matching approximation):
  * signal covariance  S_sig = Cov over the 10 class means, estimated from the
    SAME noisy sigma=0.1 pass (so constructed and real curves share one signal);
  * response scale sigma_i = mean trial-to-trial std of unit i (real);
  * imposed noise covariance  Cov(eta_i, eta_j) = sigma_i^2 delta_ij + c * [S_sig]_ij,
    i.e. the shared noise is proportional to the signal covariance — the "bad
    noise" case, noise lying along the signal manifold (deck p64-65);
  * I(N, c) = 0.5 * log det(S_sig + Cov_noise) / det(Cov_noise)   (continuous,
    Gaussian approximation — note this is NOT bounded by log2(10), unlike the
    discrete word-bits of Fig 8/9/11);
  * c in {-0.005, 0, 0.01, 0.1, 0.3, 0.8} (the deck's values plus a strong-c case);
  * "real" curve: same formula with the empirical trial covariance at sigma=0.1.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_basics import align_trials

MIN_MEAN = 1e-4
N_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
N_DRAWS = 10
C_VALUES = [-0.005, 0.0, 0.01, 0.1, 0.3, 0.8]
N_IMG_SUB = 400


def info_curve(rng, Ssig, cov_noise, n_units):
    """I(N) = 0.5 log det(Ssig+Cov)/det(Cov) for random unit subsets."""
    vals = []
    for N in N_GRID:
        if N > n_units:
            vals.append(float("nan"))
            continue
        xs = []
        for _ in range(N_DRAWS):
            idx = rng.choice(n_units, N, replace=False)
            T = Ssig[np.ix_(idx, idx)] + cov_noise[np.ix_(idx, idx)]
            xs.append(0.5 * (np.linalg.slogdet(T)[1] - np.linalg.slogdet(cov_noise[np.ix_(idx, idx)])[1]))
        vals.append(float(np.mean(xs)))
    return vals


def main():
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(3)
    d01 = np.load(root / "activations" / "noisy.npz")          # sigma = 0.1
    res = {"c_values": C_VALUES, "N": N_GRID, "layers": {}}

    tr, img, lab = d01["trial_idx"], d01["image_idx"], d01["labels"]
    i0 = np.flatnonzero(tr == 0)
    yimg = lab[i0][np.argsort(img[i0], kind="stable")]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, name in zip(axes, ["layer3", "pool"]):
        arr = align_trials(d01, name)                           # (n_img, trials, units)
        # signal: class means of the SAME noisy pass (self-consistent with "real")
        f = np.stack([arr[yimg == c].mean(0).mean(0) for c in range(10)], axis=1)
        fc = f - f.mean(1, keepdims=True)
        Ssig = fc @ fc.T / 9.0
        # response scale: per-unit trial std
        sig = arr.std(axis=1).mean(axis=0)
        # real noise covariance (subsample of images)
        sub = arr[:N_IMG_SUB]
        dm = sub - sub.mean(axis=1, keepdims=True)
        Sreal = np.einsum("itj,itk->jk", dm, dm) / (N_IMG_SUB * (sub.shape[1] - 1))

        keep = f.mean(1) > MIN_MEAN
        Ssig, Sreal, sig = Ssig[np.ix_(keep, keep)], Sreal[np.ix_(keep, keep)], sig[keep]
        U = int(keep.sum())
        base = np.diag(sig ** 2)

        layer_res = {"n_units": U, "corr": {}, "real": {}}
        for c in C_VALUES:
            cov = base + c * Ssig
            vals = info_curve(rng, Ssig, cov, U)
            layer_res["corr"][str(c)] = vals
            ax.plot(N_GRID, vals, "o-", lw=1.4, label=f"c={c:g}")
            print(f"[fig15] {name} c={c:>6}: " + "  ".join(
                f"N={N}:{v:.2f}" for N, v in zip(N_GRID, vals) if not np.isnan(v)))

        vals = info_curve(rng, Ssig, Sreal, U)
        layer_res["real"] = vals
        ax.plot(N_GRID, vals, "s-", color="k", lw=2.4, label="real σ=0.1")
        print(f"[fig15] {name} REAL : " + "  ".join(
            f"N={N}:{v:.2f}" for N, v in zip(N_GRID, vals) if not np.isnan(v)))

        res["layers"][name] = layer_res
        ax.set_title(f"{name} ({U} units)")
        ax.set_xlabel("population size N (random units)")
        ax.set_ylabel("population information  [bits, Gaussian approx]")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.3)

    fig.suptitle("Fig 15. Noise-correlation strength vs population information\n"
                 "(signal = noisy class means; shared noise ∝ signal covariance; "
                 "Gaussian moment-matching)", y=1.03)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig15_info_vs_N_corr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (root / "activations" / "corr_sweep_results.json").write_text(json.dumps(res, indent=2))
    print("figures -> fig15, stats -> activations/corr_sweep_results.json")


if __name__ == "__main__":
    main()
