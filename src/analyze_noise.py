# -*- coding: utf-8 -*-
"""
L4 project, step 5 (week 4): noise structure and its effect on population information —
the ANN analogue of the deck's Noise section (signal vs noise correlation,
"noise structure affects neural coding", information vs population size).

  Fig 10: signal correlation (tuning similarity) vs noise correlation
          (trial-to-trial co-fluctuation on the same image), per layer
  Fig 11: I(class; population) vs N — original trials vs trial-shuffled
          (decorrelated within each image, per unit), sigma=0.1; sigma=0.01 as reference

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

from analyze_basics import align_trials
from analyze_info import entropy_mm, mi_words

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MIN_MEAN = 1e-4
MIN_TRIAL_STD = 1e-5
N_DRAWS = 20
N_GRID = [1, 2, 4, 8, 12, 16]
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


def main():
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(11)
    res = {"fig10": {}, "fig11": {}}

    d1 = np.load(root / "activations" / "noisy.npz")        # sigma = 0.1
    d0 = np.load(root / "activations" / "noisy_s001.npz")   # sigma = 0.01
    clean = np.load(root / "activations" / "clean.npz")
    yc = clean["labels"]

    def per_image_labels(d):
        tr, img, lab = d["trial_idx"], d["image_idx"], d["labels"]
        i0 = np.flatnonzero(tr == 0)
        return lab[i0][np.argsort(img[i0], kind="stable")]

    def image_ids(d):
        return np.sort(np.unique(d["image_idx"]))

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
    labels_rep = {}
    arrs = {}
    for d, tag in [(d1, "s01"), (d0, "s001")]:
        yimg = per_image_labels(d)
        labels_rep[tag] = np.repeat(yimg, int(d["trial_idx"].max()) + 1)
        arrs[tag] = {name: align_trials(d, name) for name in ["layer3", "pool"]}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, name in zip(axes, ["layer3", "pool"]):
        X = arrs["s01"][name].reshape(-1, arrs["s01"][name].shape[2])
        active = np.flatnonzero(X.mean(0) > MIN_MEAN)
        medians = np.median(X, axis=0)

        # shuffled version: permute trials independently per (image, unit)
        arr_sh = np.take_along_axis(
            arrs["s01"][name],
            np.argsort(rng.random(arrs["s01"][name].shape), axis=1),
            axis=1)
        X_sh = arr_sh.reshape(-1, arr_sh.shape[2])

        X0 = arrs["s001"][name].reshape(-1, arrs["s001"][name].shape[2])

        for label, XX, ls, col, lw in [
                ("original σ=0.1", X, "-", "seagreen", 2.0),
                ("trial-shuffled σ=0.1", X_sh, "--", "firebrick", 2.0),
                ("original σ=0.01 (reference)", X0, "-", "gray", 1.2)]:
            mus, sds = [], []
            for N in N_GRID:
                mis = []
                for _ in range(N_DRAWS):
                    units = rng.choice(active, size=N, replace=False)
                    ids = (XX[:, units] > medians[units]).astype(np.int64) @ \
                          (1 << np.arange(N, dtype=np.int64))
                    mis.append(mi_words(ids, labels_rep["s01" if "σ=0.1" in label else "s001"],
                                        10, 2 ** N))
                mus.append(float(np.mean(mis)))
                sds.append(float(np.std(mis)))
            key = {"original σ=0.1": "orig_s01", "trial-shuffled σ=0.1": "shuf_s01",
                   "original σ=0.01 (reference)": "orig_s001"}[label]
            res["fig11"].setdefault(name, {})[key] = {"N": N_GRID, "mi_mean": mus, "mi_std": sds}
            ax.plot(N_GRID, mus, ls, marker="o", color=col, lw=lw, label=label)
            if "reference" not in label:
                ax.fill_between(N_GRID, np.array(mus) - np.array(sds),
                                np.array(mus) + np.array(sds), color=col, alpha=0.15)
        ax.set_title(name)
        ax.set_xlabel("population size N")
        ax.set_ylabel("I(class; population)  [bits]")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
        for key in ("orig_s01", "shuf_s01"):
            r = res["fig11"][name][key]["mi_mean"]
            print(f"[fig11] {name}/{key}: " + "  ".join(f"N={N}:{m:.2f}"
                  for N, m in zip(N_GRID, r)))
    fig.suptitle("Fig 11. Noise correlations limit population information\n"
                 "(direct method + Miller-Madow, 20 random unit draws)", y=1.0)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig11_information_vs_population.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    (root / "activations" / "noise_results.json").write_text(json.dumps(res, indent=2))
    print("figures -> fig10/fig11, stats -> activations/noise_results.json")


if __name__ == "__main__":
    main()
