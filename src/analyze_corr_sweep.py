# -*- coding: utf-8 -*-
"""
Fig 15: Gaussian information proxy for signal-aligned noise (deck pp. 66-68).

S is the sample covariance of the ten class means at input sigma=0.1.
E is the average within-image trial covariance, D its diagonal part.
Compare E with C(c) = D + c*S. The scale c changes variances as well as
cross-covariances. Only E vs D holds each unit's variance fixed.
The continuous Gaussian proxy can exceed the entropy of the class labels.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_basics import CLASSES, MIN_MEAN, align_trials
from analyze_sdt import image_labels

N_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
N_DRAWS = 10
C_VALUES = [-0.005, 0.0, 0.01, 0.1, 0.3, 0.8]
SEED = 3


def covariances(arr, labels):
    """Use all images for both the class means and the within-image residuals."""
    n_images, trials, n_units = arr.shape
    if trials < 2:
        raise ValueError("Estimating trial covariance requires repeated presentations")
    if not np.isfinite(arr).all():
        raise ValueError("Trial responses must be finite")
    if len(labels) != n_images or not np.array_equal(np.unique(labels), np.arange(len(CLASSES))):
        raise ValueError("Expected one label per image and all ten classes")
    arr = arr.astype(np.float64)
    means = arr.mean(axis=1)
    tuning = np.stack([means[labels == c].mean(0) for c in range(len(CLASSES))])
    keep = tuning.mean(axis=0) > MIN_MEAN
    if not keep.any():
        raise ValueError("No active units in this layer")
    centered = tuning[:, keep]
    centered -= centered.mean(0)
    signal = centered.T @ centered / (len(CLASSES) - 1)

    arr -= means[:, None, :]
    residuals = arr.reshape(-1, n_units)[:, keep]
    empirical = residuals.T @ residuals / (n_images * (trials - 1))
    return signal, empirical


def spectrum(matrix, label, *, positive_definite):
    """Signal may be low rank. Noise must have positive variance in every direction."""
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-14):
        raise ValueError(f"{label} must be finite and symmetric")
    eig = np.linalg.eigvalsh(matrix)
    tol = len(eig) * np.finfo(eig.dtype).eps * np.max(np.abs(eig))
    if positive_definite and eig[0] <= 0:
        raise ValueError(f"{label} is not positive definite (min eigenvalue {eig[0]:.3g})")
    if eig[0] < -tol:
        raise ValueError(f"{label} is not positive semidefinite (min eigenvalue {eig[0]:.3g})")
    return eig


def info_curve(signal, noise, orders):
    """Mean 0.5 log2(det(signal + noise) / det(noise)) for matched unit subsets."""
    curves = []
    for order in orders:
        # Each leading block of a Cholesky factor is the factor for that unit prefix.
        # det(L @ L.T) = prod(diag(L))**2, so the 0.5 cancels the exponent.
        idx = np.ix_(order, order)
        cov = noise[idx]
        L_noise = np.linalg.cholesky(cov)
        L_total = np.linalg.cholesky(signal[idx] + cov)
        gains = np.log2(L_total.diagonal()) - np.log2(L_noise.diagonal())
        curves.append(np.cumsum(gains))
    mean = np.mean(curves, axis=0)
    return [float(mean[n - 1]) if n <= len(mean) else None for n in N_GRID]


def main():
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(SEED)
    d01 = np.load(root / "activations" / "noisy.npz")
    labels = image_labels(d01)
    res = {"metric": "Gaussian information proxy", "units": "bits", "log_base": 2,
           "sigma": 0.1, "n_images": len(labels), "trials_per_image": int(d01["trial_idx"].max()) + 1,
           "model": "C(c) = diag(diag(E)) + c*S", "seed": SEED, "n_draws": N_DRAWS,
           "c_values": C_VALUES, "N": N_GRID, "layers": {}}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    for ax, name in zip(axes, ["layer3", "pool"]):
        signal, empirical = covariances(align_trials(d01, name), labels)
        n_units = len(signal)
        spectrum(signal, name + " signal", positive_definite=False)
        base = np.diag(empirical.diagonal())
        orders = [rng.permutation(n_units) for _ in range(N_DRAWS)]
        layer = {"n_units": n_units, "corr": {}, "min_noise_eigenvalue": {}}
        # Retain the original JSON keys: "corr" is the model sweep, "real" uses E.
        conditions = {str(c): base + c * signal for c in C_VALUES}
        conditions["real"] = empirical
        sizes = [n for n in N_GRID if n <= n_units]
        for key, noise in conditions.items():
            eig = spectrum(noise, f"{name} noise ({key})", positive_definite=True)
            layer["min_noise_eigenvalue"][key] = float(eig[0])
            vals = info_curve(signal, noise, orders)
            visible = vals[:len(sizes)]
            if key == "real":
                layer["real"] = vals
                ax.plot(sizes, visible, "s-", color="black", lw=2.2, zorder=3,
                        ms=4.5, label="Empirical covariance")
            else:
                layer["corr"][key] = vals
                if key == "0.0":
                    ax.plot(sizes, visible, "D--", lw=2, ms=4, zorder=2.1, label="c=0 (diagonal)")
                else:
                    ax.plot(sizes, visible, "o-", ms=4, lw=1.6, label=f"c={key}")
            print(f"[fig15] {name} {key}: min eigenvalue={eig[0]:.4g}   "
                  f"N={sizes[-1]}: {visible[-1]:.3f} bits")

        res["layers"][name] = layer
        ax.set_title(f"{name} ({n_units} units)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, labels=sizes)
        ax.set_xlabel("Population size N")
        ax.set_ylabel("Gaussian information proxy (bits)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)

    fig.suptitle("Fig 15. Signal-aligned noise in a Gaussian model   ·   σ = 0.1\n"
                 f"C(c) = D + cS   ·   Mean over {N_DRAWS} matched draws of units", fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=7,
               fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(root / "figures" / "fig15_info_vs_N_corr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (root / "activations" / "corr_sweep_results.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    print("figure -> fig15, stats -> activations/corr_sweep_results.json")


if __name__ == "__main__":
    main()
