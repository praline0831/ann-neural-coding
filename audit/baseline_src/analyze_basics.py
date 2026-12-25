# -*- coding: utf-8 -*-
"""
L4 project, step 2: Basics analyses on the extracted activations.
  Fig 1: example tuning curves per layer          (deck: "Tuning curve", <r|s> = f(s))
  Fig 2: lifetime sparseness by layer             (how selective are artificial neurons?)
  Fig 3: variance vs mean scatter per layer       (deck: O'Keefe 1997 Monkey MT, Poisson line y=x)
  Fig 4: Fano factor by layer                     (deck: Fano factor = sigma^2 / <n>)
Outputs: figures/*.png + activations/results.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
LAYERS = ["relu", "layer1", "layer2", "layer3", "pool"]
LAYER_TITLES = {"relu": "stem (conv1->relu)", "layer1": "layer1 (16ch,32x32)",
                "layer2": "layer2 (32ch,16x16)", "layer3": "layer3 (64ch,8x8)",
                "pool": "pooled features (64d)"}
MIN_MEAN = 1e-4  # ignore dead ReLU units


def load(root):
    clean = np.load(root / "activations" / "clean.npz")
    noisy = np.load(root / "activations" / "noisy.npz")
    meta = json.loads((root / "activations" / "meta.json").read_text())
    return clean, noisy, meta


def align_trials(noisy, name):
    """rows are trial-major with permuted image order -> realign to (n_img, trials, units)."""
    A = noisy[name]
    img, tr = noisy["image_idx"], noisy["trial_idx"]
    trials = int(tr.max()) + 1
    n_img = len(np.unique(img))
    units = A.shape[1]
    out = np.empty((trials, n_img, units), dtype=np.float32)
    for t in range(trials):
        blk, ids = A[tr == t], img[tr == t]
        out[t] = blk[np.argsort(ids, kind="stable")]
    return np.transpose(out, (1, 0, 2))  # (n_img, trials, units)


def tuning_and_sparseness(root, clean, results):
    y = clean["labels"]
    fig, axes = plt.subplots(len(LAYERS), 3, figsize=(11, 2.2 * len(LAYERS)))
    for r, name in enumerate(LAYERS):
        A = clean[name]                                   # (n_img, units)
        T = np.stack([A[y == c].mean(0) for c in range(10)], axis=1)  # (units, classes)
        N = T.shape[1]
        mean_act = T.mean(1)
        active = mean_act > MIN_MEAN
        with np.errstate(divide="ignore", invalid="ignore"):
            S = 1.0 - (T.sum(1) ** 2) / (N * (T ** 2).sum(1))
        S = np.where(active, S, np.nan)
        results[name] = {
            "n_units": int(A.shape[1]),
            "n_active": int(active.sum()),
            "sparseness_median": float(np.nanmedian(S)),
            "sparseness_q1": float(np.nanquantile(S, 0.25)),
            "sparseness_q3": float(np.nanquantile(S, 0.75)),
        }
        top = np.argsort(np.nan_to_num(S))[::-1][:3]
        for j, u in enumerate(top):
            ax = axes[r, j]
            pref = int(np.argmax(T[u]))
            ax.plot(range(10), T[u], marker="o", ms=4, lw=1.5)
            ax.set_xticks(range(10))
            ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7)
            if r == 0:
                ax.set_title(f"top-selective units", fontsize=9)
            ax.set_ylabel(f"{name} #{u}\nrate", fontsize=8)
            ax.text(0.97, 0.92, f"pref={CLASSES[pref]}\nS={S[u]:.2f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    bbox=dict(fc="lemonchiffon", ec="none", alpha=0.8))
    fig.suptitle("Fig 1. Class tuning curves of example artificial neurons (clean pass)", y=1.0)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig1_tuning_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = []
    for name in LAYERS:
        A = clean[name]
        T = np.stack([A[y == c].mean(0) for c in range(10)], axis=1)
        S = 1.0 - (T.sum(1) ** 2) / (T.shape[1] * (T ** 2).sum(1))
        data.append(S[T.mean(1) > MIN_MEAN])
    ax.boxplot(data, tick_labels=LAYERS, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color="firebrick"))
    ax.set_ylabel("lifetime sparseness  S = 1 - (<r>^2 / <r^2>)")
    ax.set_title("Fig 2. Sparseness of class-tuning across depth (active units)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig2_sparseness.png", dpi=150)
    plt.close(fig)


def fano_analysis(root, noisy, meta, results):
    trials = meta["trials"]
    fig3, axes3 = plt.subplots(1, len(LAYERS), figsize=(3.2 * len(LAYERS), 3.4))
    fig4, ax4 = plt.subplots(figsize=(6.5, 4))
    fanos = []
    for k, name in enumerate(LAYERS):
        arr = align_trials(noisy, name)               # (n_img, trials, units)
        mean_t = arr.mean(axis=1)                     # per (image, unit) mean over trials
        var_t = arr.var(axis=1, ddof=1)
        u_mean = mean_t.mean(axis=0)                  # per unit
        u_var = var_t.mean(axis=0)
        good = u_mean > 1e-6
        fano = (u_var[good] / u_mean[good])
        fanos.append(fano)
        results[name]["fano_median"] = float(np.median(fano))
        results[name]["fano_q1"] = float(np.quantile(fano, 0.25))
        results[name]["fano_q3"] = float(np.quantile(fano, 0.75))
        ax = axes3[k]
        ax.scatter(u_mean[good], u_var[good], s=6, alpha=0.35, color="#4878cf", lw=0)
        lim = [max(u_mean[good].min(), 1e-5), u_var[good].max() * 1.5]
        ax.plot(lim, lim, "k--", lw=1, label="Poisson (var = mean)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(LAYER_TITLES[name], fontsize=9)
        ax.set_xlabel("mean activation"); ax.grid(alpha=0.3, which="both")
        if k == 0:
            ax.set_ylabel("variance across trials"); ax.legend(fontsize=7, loc="upper left")
        med = np.median(fano)
        ax.text(0.97, 0.05, f"median FF={med:.2f}", transform=ax.transAxes,
                ha="right", fontsize=8, bbox=dict(fc="wheat", ec="none", alpha=0.8))
    fig3.suptitle(f"Fig 3. Variance vs mean across noisy trials (sigma={meta['sigma']}, "
                  f"{trials} trials/image) — dashed line: Poisson", y=1.02)
    fig3.tight_layout()
    fig3.savefig(root / "figures" / "fig3_variance_vs_mean.png", dpi=150, bbox_inches="tight")
    plt.close(fig3)

    ax4.boxplot(fanos, tick_labels=LAYERS, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#fdbf6f"), medianprops=dict(color="firebrick"))
    ax4.axhline(1.0, color="k", ls="--", lw=1)
    ax4.text(0.99, 1.0, "Poisson FF=1", ha="right", va="bottom", fontsize=8)
    ax4.set_yscale("log")
    ax4.set_ylabel("Fano factor  (sigma^2 / <n>)")
    ax4.set_title("Fig 4. Fano factor of artificial neurons across depth")
    ax4.grid(axis="y", alpha=0.3, which="both")
    fig4.tight_layout()
    fig4.savefig(root / "figures" / "fig4_fano_by_layer.png", dpi=150)
    plt.close(fig4)


def main():
    root = Path(__file__).resolve().parents[1]
    clean, noisy, meta = load(root)
    results = {"model": meta["model"],
               "clean_subset_accuracy": meta["clean_subset_accuracy"],
               "sigma": meta["sigma"], "trials": meta["trials"]}
    tuning_and_sparseness(root, clean, results)
    fano_analysis(root, noisy, meta, results)
    for name in LAYERS:
        results[name].pop("_S_list", None)
    (root / "activations" / "results.json").write_text(json.dumps(results, indent=2))

    print(f"model accuracy on clean subset: {results['clean_subset_accuracy']:.3f}")
    print(f"{'layer':>8} {'S median':>10} {'Fano median':>12} {'Fano IQR':>16}")
    for name in LAYERS:
        r = results[name]
        print(f"{name:>8} {r['sparseness_median']:>10.3f} {r['fano_median']:>12.3f} "
              f"[{r['fano_q1']:.2f},{r['fano_q3']:.2f}]")
    print("figures -> figures/fig1..fig4, stats -> activations/results.json")


if __name__ == "__main__":
    main()
