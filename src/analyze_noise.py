# -*- coding: utf-8 -*-
"""
L4 project, step 5 (week 4): noise structure and its effect on population information —
the ANN analogue of the deck's Noise section (signal vs noise correlation,
"noise structure affects neural coding", information vs population size).

  Fig 10: signal correlation (tuning similarity) vs noise correlation
          (trial-to-trial co-fluctuation on the same image), per layer
  Fig 11: paired trial-shuffle comparisons with image-level permutation controls
          and image-held-out decoding at sigma=0.1; sigma=0.01 reference in JSON

Trial shuffle: within each image, permute the 20 trial samples independently per unit —
breaks cross-unit noise correlations while preserving each unit's stimulus conditioning
(the deck's / Pan et al. 2024 shuffle control).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB

from analyze_basics import align_trials
from analyze_info import (MAX_PRIMARY_N, N_DRAWS, N_PERM, binary_word_ids,
                          label_controls, population_mi, summarize_mi)
from analyze_sdt import image_labels

MIN_MEAN = 1e-4
MIN_TRIAL_STD = 1e-5
N_GRID = [1, 2, 4, 8, 12, 16]
N_FOLDS = 5
SCATTER_PAIRS = 15000


def noise_corr_matrix(arr):
    """Average per-image trial-to-trial correlation across units (arr: n_img x trials x units)."""
    n_img, T, U = arr.shape
    acc = np.zeros((U, U))
    cnt = np.zeros(U)
    for i in range(n_img):
        X = arr[i] - arr[i].mean(axis=0, keepdims=True)
        sd = X.std(axis=0, ddof=1)
        ok = sd > 1e-8
        cnt += ok
        Z = np.zeros_like(X)
        Z[:, ok] = X[:, ok] / sd[ok]
        acc += (Z.T @ Z) / (T - 1)
    return acc / n_img, cnt / n_img


def signal_corr_matrix(T):
    """Correlation of class-tuning curves between units (T: units x classes)."""
    sd = T.std(axis=1)
    ok = sd > 1e-8
    Z = np.zeros_like(T)
    Z[ok] = (T[ok] - T[ok].mean(axis=1, keepdims=True)) / sd[ok, None]
    return Z @ Z.T / T.shape[1], ok


def sample_pairs(mat_ok_idx, n_pairs, rng):
    iu = np.triu_indices(len(mat_ok_idx), k=1)
    a = mat_ok_idx[iu[0]]
    b = mat_ok_idx[iu[1]]
    pick = rng.choice(len(a), size=min(n_pairs, len(a)), replace=False)
    return a[pick], b[pick]


def heldout_accuracy(original, shuffled, yimg, folds):
    """Fit a binary-feature classifier on training images only, then score both test conditions."""
    n_img, trials, n_units = original.shape
    # With boolean features, sklearn can accumulate counts in the label dtype.
    yimg = yimg.astype(np.int64, copy=False)
    correct = np.zeros(2, dtype=int)
    for train, test in folds:
        x = original[train].reshape(-1, n_units)
        threshold = np.median(x, axis=0)
        # Trial shuffling preserves the per-class bit counts used by this classifier.
        clf = BernoulliNB(binarize=None).fit(x > threshold, np.repeat(yimg[train], trials))
        target = np.repeat(yimg[test], trials)
        for j, condition in enumerate((original, shuffled)):
            pred = clf.predict(condition[test].reshape(-1, n_units) > threshold)
            correct[j] += np.count_nonzero(pred == target)
    return correct / (n_img * trials)


def paired_population(arr, ref, yimg, controls, folds, rng):
    """Each draw uses the same units, images and label permutations across conditions."""
    X = arr.reshape(-1, arr.shape[-1])
    X0 = ref.reshape(-1, ref.shape[-1])
    medians, medians0 = np.median(X, axis=0), np.median(X0, axis=0)
    raw, shuffled, reference = np.empty((3, len(N_GRID), N_DRAWS, 3))
    decode_grid = [n for n in N_GRID if n >= MAX_PRIMARY_N]
    acc = np.empty((len(decode_grid), N_DRAWS, 2))
    for i, n in enumerate(N_GRID):
        for j in range(N_DRAWS):
            # Draw without looking at test responses. All layer3 and pool units are eligible.
            units = rng.choice(arr.shape[-1], size=n, replace=False)
            original = arr[:, :, units]
            # Each (image, unit) has its own permutation along the trial axis.
            permuted = rng.permuted(original, axis=1)
            ids = binary_word_ids(X, units, medians)
            ids_sh = binary_word_ids(permuted.reshape(-1, n), np.arange(n), medians[units])
            ids0 = binary_word_ids(X0, units, medians0)
            raw[i, j] = population_mi(ids, controls)
            shuffled[i, j] = population_mi(ids_sh, controls)
            reference[i, j] = population_mi(ids0, controls)
            if n in decode_grid:
                acc[decode_grid.index(n), j] = heldout_accuracy(original, permuted, yimg, folds)

    delta = shuffled[:, :, 2] - raw[:, :, 2]
    acc_delta = acc[:, :, 1] - acc[:, :, 0]
    return {
        "orig_s01": summarize_mi(N_GRID, raw),
        "shuf_s01": summarize_mi(N_GRID, shuffled),
        "orig_s001": summarize_mi(N_GRID, reference),
        "paired_s01": {"N": N_GRID, "delta_mean": delta.mean(1).tolist(),
                        "delta_std": delta.std(1).tolist()},
        "heldout_s01": {"N": decode_grid, "original_accuracy": acc[:, :, 0].mean(1).tolist(),
                         "shuffled_accuracy": acc[:, :, 1].mean(1).tolist(),
                         "delta_mean": acc_delta.mean(1).tolist(), "delta_std": acc_delta.std(1).tolist()},
    }


def plot_paired(root, results):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), layout="constrained")
    for ax, name, panel in zip(axes[0], ("layer3", "pool"), "AB"):
        for key, label, color in [("orig_s01", "Original", "#246490"),
                                  ("shuf_s01", "Trial-shuffled", "#c46023")]:
            r = results[name][key]
            ax.plot(N_GRID, r["mi_mean"], "o-", color=color, label=label)
            ax.plot(N_GRID, r["null_mean"], "x--", color=color, label=label + " null")
        ax.set(title=f"{panel}   {name}   ·   Observed and permuted labels",
               xticks=N_GRID, ylabel="Estimated MI (bits)")
        ax.axvspan(MAX_PRIMARY_N, max(N_GRID), color="0.5", alpha=0.08)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    for ax, key, title, ylabel, scale in [
        (axes[1, 0], "paired_s01", "C   Change in excess over label baseline", "Paired difference (bits)", 1),
        (axes[1, 1], "heldout_s01", "D   Change in held-out accuracy", "Paired difference (percentage points)", 100),
    ]:
        ax.axhline(0, color="0.4", lw=1)
        for name, offset, color, marker in [("layer3", -0.08, "#6a51a3", "o"), ("pool", 0.08, "#14836b", "s")]:
            r = results[name][key]
            grid = np.asarray(r["N"])
            keep = grid <= MAX_PRIMARY_N if key == "paired_s01" else np.ones_like(grid, bool)
            ax.errorbar(grid[keep] + offset, scale * np.asarray(r["delta_mean"])[keep],
                        yerr=scale * np.asarray(r["delta_std"])[keep], color=color, marker=marker,
                        capsize=4, label=name, linestyle="none")
        ax.set(title=title, ylabel=ylabel, xticks=grid[keep])
        ax.legend(fontsize=9, loc="upper left")
    for ax in axes.flat:
        ax.set_xlabel("Population size N")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Fig 11. Trial shuffling within images at σ = 0.1\n"
                 f"Shaded region: sparse words (diagnostic only)    ·    C–D: shuffled minus original, mean ± SD over {N_DRAWS} draws",
                 fontsize=11)
    fig.savefig(root / "figures" / "fig11_information_vs_population.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(11)
    res = {"fig10": {}, "fig11": {}}

    d1 = np.load(root / "activations" / "noisy.npz")        # sigma = 0.1
    d0 = np.load(root / "activations" / "noisy_s001.npz")   # sigma = 0.01
    clean = np.load(root / "activations" / "clean.npz")
    yc = clean["labels"]

    for field in ("image_idx", "trial_idx", "labels"):
        if not np.array_equal(d0[field], d1[field]):
            raise ValueError(f"Noise conditions disagree on {field}")

    # ---------------- Fig 10: signal vs noise correlation ----------------
    layers10 = ["layer2", "layer3", "pool"]
    fig, axes = plt.subplots(1, len(layers10), figsize=(4.2 * len(layers10), 4.2))
    for k, (ax, name) in enumerate(zip(axes, layers10)):
        arr = align_trials(d1, name)
        keep = (arr.mean(axis=(0, 1)) > MIN_MEAN) & \
               (np.median(arr.std(axis=1), axis=0) > MIN_TRIAL_STD)
        idx = np.flatnonzero(keep)
        nc, frac = noise_corr_matrix(arr[:, :, idx])
        T = np.stack([clean[name][yc == c].mean(0) for c in range(10)], axis=1)[idx]
        sc, sc_ok = signal_corr_matrix(T)
        ok2 = (frac > 0.5) & sc_ok
        good_idx = idx[ok2]
        nc_m = nc[np.ix_(ok2, ok2)]
        sc_m = sc[np.ix_(ok2, ok2)]
        a, b = sample_pairs(good_idx, SCATTER_PAIRS, rng)
        ia = np.searchsorted(good_idx, a)
        ib = np.searchsorted(good_idx, b)
        xs, ys = sc_m[ia, ib], nc_m[ia, ib]
        r = float(np.corrcoef(xs, ys)[0, 1])
        res["fig10"][name] = {"n_units": int(len(good_idx)),
                              "mean_abs_nc": float(np.mean(np.abs(ys))),
                              "median_nc": float(np.median(ys)),
                              "corr_sc_nc": r}
        ax.scatter(xs, ys, s=4, alpha=0.25, color="steelblue", lw=0)
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.set_title(f"{name}  (r(SC,NC)={r:.2f},  mean|NC|={np.mean(np.abs(ys)):.3f})", fontsize=10)
        ax.set_xlabel("signal correlation (tuning similarity)")
        if k == 0:
            ax.set_ylabel("noise correlation (same-image trials)")
        ax.grid(alpha=0.3)
        print(f"[fig10] {name}: n={len(good_idx)}  median NC={np.median(ys):+.3f}  "
              f"corr(SC,NC)={r:+.2f}")
    fig.suptitle("Fig 10. Signal vs noise correlation of artificial neuron pairs (σ=0.1)", y=1.0)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig10_signal_vs_noise_corr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---------------- Fig 11: I vs N, original vs shuffled ----------------
    yimg = image_labels(d1)
    controls = label_controls(yimg, int(d1["trial_idx"].max()) + 1, np.random.default_rng(71))
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=111)
    folds = list(splitter.split(yimg, yimg))
    res.update(n_draws=N_DRAWS, n_image_permutations=N_PERM,
               max_primary_N=MAX_PRIMARY_N, n_image_folds=N_FOLDS)
    for name in ("layer3", "pool"):
        stats = paired_population(align_trials(d1, name), align_trials(d0, name),
                                  yimg, controls, folds, rng)
        res["fig11"][name] = stats
        for key in ("paired_s01", "heldout_s01"):
            r = stats[key]
            print(f"[fig11] {name} {key}: " + "  ".join(
                f"N={n}:{m:+.4f}" for n, m in zip(r["N"], r["delta_mean"])))
    plot_paired(root, res["fig11"])

    (root / "activations" / "noise_results.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    print("figures -> fig10/fig11, stats -> activations/noise_results.json")


if __name__ == "__main__":
    main()
