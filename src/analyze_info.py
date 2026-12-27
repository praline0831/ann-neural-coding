# -*- coding: utf-8 -*-
"""
L4 project, step 4 (week 3): information theory on artificial neurons.
The direct method of the deck ("Spike train information", Reinagel & Reid 2000;
HW exercise SpikeTrainInfo) adapted from spike words to activation words:

  Fig 8: I(unit; class) of single artificial neurons, by layer       (clean pass)
  Fig 9: I(class; population of N units) vs N, by layer              (sigma=0.01 trials)

Estimation: Miller-Madow entropy correction and an image-label permutation
baseline. The signed excess over that baseline is not an unbiased MI estimate.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_basics import align_trials
from analyze_sdt import image_labels

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
LAYERS = ["relu", "layer1", "layer2", "layer3", "pool"]
MIN_MEAN = 1e-4
N_DRAWS = 20
N_PERM = 50
MAX_PRIMARY_N = 8
N_GRID = [1, 2, 3, 4, 6, 8, 10]


def entropy_mm(counts):
    counts = np.asarray(counts)
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts[counts > 0] / n
    H = float(-(p * np.log2(p)).sum())
    K = len(p)
    if K > 1:
        H += (K - 1) / (2 * n * np.log(2))
    return H


def mi_words(ids, labels, n_classes, n_patterns):
    # Count class-word pairs in one pass. Cast before multiplying int8 labels.
    counts = np.bincount(labels.astype(np.int64) * n_patterns + ids,
                         minlength=n_classes * n_patterns).reshape(n_classes, n_patterns)
    H_r = entropy_mm(counts.sum(axis=0))
    H_rs = sum((row.sum() / len(labels)) * entropy_mm(row) for row in counts)
    return max(H_r - H_rs, 0.0)


def quantile_word_ids(x, n_bins=4):
    edges = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
    return np.searchsorted(edges, x, side="right")


def binary_word_ids(X, units, medians):
    bits = (X[:, units] > medians[units]).astype(np.int64)
    m = len(units)
    return bits @ (1 << np.arange(m, dtype=np.int64))


def label_controls(yimg, trials, rng):
    """Row zero contains true labels. Keep each image's trials together in every permutation."""
    rows = [yimg] + [rng.permutation(yimg) for _ in range(N_PERM)]
    return np.repeat(np.stack(rows), trials, axis=1)


def population_mi(ids, controls):
    """Score the same words against the true and permuted image labels."""
    # Unobserved words do not contribute to either entropy or its MM correction.
    words, codes = np.unique(ids, return_inverse=True)
    scores = [mi_words(codes, labels, len(CLASSES), len(words)) for labels in controls]
    null = np.mean(scores[1:])
    return scores[0], null, scores[0] - null  # keep negative contrasts


def summarize_mi(grid, draws):
    """draws has axes (population size, unit draw, observed/null/excess)."""
    out = {"N": grid}
    for key, values in zip(("mi", "null", "excess"), np.moveaxis(draws, 2, 0)):
        out[key + "_mean"] = values.mean(axis=1).tolist()
        out[key + "_std"] = values.std(axis=1).tolist()
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(7)
    res = {"fig8": {}, "fig9": {}, "n_draws": N_DRAWS,
           "n_image_permutations": N_PERM, "max_primary_N": MAX_PRIMARY_N}

    # ---------------- Fig 8: per-unit MI with class (clean pass) ----------------
    clean = np.load(root / "activations" / "clean.npz")
    y = clean["labels"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data, positions = [], []
    for k, name in enumerate(LAYERS):
        A = clean[name]
        active = np.flatnonzero(A.mean(0) > MIN_MEAN)
        mis = np.array([mi_words(quantile_word_ids(A[:, u]), y, 10, 16) for u in active])
        best_u = int(active[np.argmax(mis)])
        # preferred class of the best unit
        T = np.stack([A[y == c].mean(0) for c in range(10)], axis=1)
        pref = int(np.argmax(T[best_u]))
        res["fig8"][name] = {"n_active": int(len(active)),
                             "mi_median": float(np.median(mis)),
                             "mi_q1": float(np.quantile(mis, 0.25)),
                             "mi_q3": float(np.quantile(mis, 0.75)),
                             "mi_max": float(mis.max()),
                             "best_unit": best_u, "best_unit_pref": CLASSES[pref]}
        data.append(mis)
        positions.append(k)
        # Single-unit control only. Larger word spaces require their own baseline.
        y_sh = rng.permutation(y)
        mis_sh = [mi_words(quantile_word_ids(A[:, u]), y_sh, 10, 16)
                  for u in rng.choice(active, size=min(100, len(active)), replace=False)]
        res["fig8"][name]["shuffle_median"] = float(np.median(mis_sh))
        print(f"[fig8] {name}: MI median={np.median(mis):.3f} bits  max={mis.max():.3f} "
              f"(unit#{best_u} pref={CLASSES[pref]})  shuffle-median={np.median(mis_sh):.4f}")
    ax.boxplot(data, positions=positions, tick_labels=LAYERS, showfliers=False,
               patch_artist=True, boxprops=dict(facecolor="#b3cde3"),
               medianprops=dict(color="firebrick"))
    for k, mis in zip(positions, data):
        ax.scatter(rng.normal(k, 0.06, len(mis)), mis, s=5, alpha=0.3, color="navy", lw=0)
    ax.set_ylabel("I(unit; class)  [bits]")
    ax.set_title("Fig 8. Single-artificial-neuron information about the stimulus class\n"
                 "(clean pass, 4 activation bins, Miller-Madow corrected)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig8_perunit_mi.png", dpi=150)
    plt.close(fig)

    # ---------------- Fig 9: population MI vs N, by layer (sigma=0.01) ----------------
    d = np.load(root / "activations" / "noisy_s001.npz")
    controls = label_controls(image_labels(d), int(d["trial_idx"].max()) + 1,
                              np.random.default_rng(71))
    fig, (ax_null, ax_excess) = plt.subplots(1, 2, figsize=(11.6, 4.8))
    primary = np.array(N_GRID) <= MAX_PRIMARY_N
    n = np.array(N_GRID)[primary]
    for marker, name in zip("osD^v", LAYERS):
        arr = align_trials(d, name)               # (n_img, trials, units)
        X = arr.reshape(-1, arr.shape[2])
        active = np.flatnonzero(X.mean(0) > MIN_MEAN)
        medians = np.median(X, axis=0)
        draws = np.empty((len(N_GRID), N_DRAWS, 3))
        for i, N in enumerate(N_GRID):
            for j in range(N_DRAWS):
                units = rng.choice(active, size=N, replace=False)
                ids = binary_word_ids(X, units, medians)
                draws[i, j] = population_mi(ids, controls)
        stats = res["fig9"][name] = summarize_mi(N_GRID, draws)
        ax_null.plot(N_GRID, stats["null_mean"], marker=marker, label=name)
        mean = np.array(stats["excess_mean"])[primary]
        sd = np.array(stats["excess_std"])[primary]
        line, = ax_excess.plot(n, mean, marker=marker, label=name)
        ax_excess.fill_between(n, mean - sd, mean + sd, color=line.get_color(), alpha=0.14)
        print(f"[fig9] {name} excess: " + "  ".join(f"N={k}:{m:.3f}" for k, m in zip(n, mean)))
    ax_null.set(title="A   Permuted image labels", ylabel="Mean estimated MI (bits)", xticks=N_GRID)
    ax_excess.set(title="B   Observed minus permutation baseline", ylabel="Excess (bits)", xticks=n)
    for ax in (ax_null, ax_excess):
        ax.set_xlabel("Population size N")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.grid(alpha=0.25)
    ax_null.legend(fontsize=9)
    fig.suptitle(f"Fig 9. Population responses at σ = 0.01   ·   {N_PERM} label permutations"
                 f"   ·   Shading shows ±1 SD over {N_DRAWS} unit draws")
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig9_population_mi_by_layer.png", dpi=150)
    plt.close(fig)

    (root / "activations" / "info_results.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    print("figures -> fig8/fig9, stats -> activations/info_results.json")


if __name__ == "__main__":
    main()
