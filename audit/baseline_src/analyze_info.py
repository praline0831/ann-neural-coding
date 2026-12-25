# -*- coding: utf-8 -*-
"""
L4 project, step 4 (week 3): information theory on artificial neurons.
The direct method of the deck ("Spike train information", Reinagel & Reid 2000;
HW exercise SpikeTrainInfo) adapted from spike words to activation words:

  Fig 8: I(unit; class) of single artificial neurons, by layer       (clean pass)
  Fig 9: I(class; population of N units) vs N, by layer              (sigma=0.01 trials)

Estimation: I = H(word) - <H(word|class)>_class; Miller-Madow finite-sample
correction; label-shuffle control (should be ~0 bits).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_basics import align_trials

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
LAYERS = ["relu", "layer1", "layer2", "layer3", "pool"]
MIN_MEAN = 1e-4
N_DRAWS = 20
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
    total = np.bincount(ids, minlength=n_patterns)
    H_r = entropy_mm(total)
    H_rs = 0.0
    n = len(labels)
    for c in range(n_classes):
        m = labels == c
        if m.sum() == 0:
            continue
        H_rs += (m.sum() / n) * entropy_mm(np.bincount(ids[m], minlength=n_patterns))
    return max(H_r - H_rs, 0.0)


def quantile_word_ids(x, n_bins=4):
    edges = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
    return np.searchsorted(edges, x, side="right")


def binary_word_ids(X, units, medians):
    bits = (X[:, units] > medians[units]).astype(np.int64)
    m = len(units)
    return bits @ (1 << np.arange(m, dtype=np.int64))


def main():
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(7)
    res = {"fig8": {}, "fig9": {}}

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
        T = A[y == 0].mean(0)  # placeholder, recompute properly below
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
        # shuffle control on a subsample: MI must collapse to ~0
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
    yimg = None
    tr, img, lab = d["trial_idx"], d["image_idx"], d["labels"]
    i0 = np.flatnonzero(tr == 0)
    yimg = lab[i0][np.argsort(img[i0], kind="stable")]
    trials = int(tr.max()) + 1
    labels_rep = np.repeat(yimg, trials)          # image-major flattening
    fig, ax = plt.subplots(figsize=(7, 4.8))
    colors = plt.cm.plasma(np.linspace(0, 0.85, len(LAYERS)))
    for col, name in zip(colors, LAYERS):
        arr = align_trials(d, name)               # (n_img, trials, units)
        X = arr.reshape(-1, arr.shape[2])
        active = np.flatnonzero(X.mean(0) > MIN_MEAN)
        medians = np.median(X, axis=0)
        curve_m, curve_s = [], []
        for N in N_GRID:
            mis = []
            for _ in range(N_DRAWS):
                units = rng.choice(active, size=N, replace=False)
                ids = binary_word_ids(X, units, medians)
                mis.append(mi_words(ids, labels_rep, 10, 2 ** N))
            curve_m.append(float(np.mean(mis)))
            curve_s.append(float(np.std(mis)))
        res["fig9"][name] = {"N": N_GRID, "mi_mean": curve_m, "mi_std": curve_s}
        ax.plot(N_GRID, curve_m, "o-", color=col, lw=1.8, label=name)
        ax.fill_between(N_GRID, np.array(curve_m) - np.array(curve_s),
                        np.array(curve_m) + np.array(curve_s), color=col, alpha=0.18)
        print(f"[fig9] {name}: " + "  ".join(f"N={N}:{m:.2f}" for N, m in zip(N_GRID, curve_m)))
    ax.set_xlabel("population size N (random active units, binary words)")
    ax.set_ylabel("I(class; population response)  [bits]")
    ax.set_title("Fig 9. Population class information vs population size\n"
                 "(σ=0.01 trials, direct method + Miller-Madow, 20 random draws)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig9_population_mi_by_layer.png", dpi=150)
    plt.close(fig)

    (root / "activations" / "info_results.json").write_text(json.dumps(res, indent=2))
    print("figures -> fig8/fig9, stats -> activations/info_results.json")


if __name__ == "__main__":
    main()
