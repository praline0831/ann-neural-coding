# -*- coding: utf-8 -*-
"""
L4 project, step 2: Basics analyses on the extracted activations.
  Fig 1: example tuning curves per layer          (deck: "Tuning curve", <r|s> = f(s))
  Fig 2: lifetime sparseness by layer             (how selective are artificial neurons?)
  Fig 3: within-image trial variance vs mean activation (y=x is a scale reference)
  Fig 4: Fano ratio by layer and within-image CV² across input noise levels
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
CV2_SENSITIVITY_FRACTION = 0.01  # relative to each unit's mean at the same noise level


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
    data = []
    for r, name in enumerate(LAYERS):
        A = clean[name]                                   # (n_img, units)
        T = np.stack([A[y == c].mean(0) for c in range(10)], axis=1)  # (units, classes)
        N = T.shape[1]
        mean_act = T.mean(1)
        active = mean_act > MIN_MEAN
        S = np.full_like(mean_act, np.nan)
        S[active] = 1.0 - (T[active].sum(1) ** 2) / (N * (T[active] ** 2).sum(1))
        data.append(S[active])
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
    ax.boxplot(data, tick_labels=LAYERS, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color="firebrick"))
    ax.set_ylabel("lifetime sparseness  S = 1 - (<r>^2 / <r^2>)")
    ax.set_title("Fig 2. Sparseness of class-tuning across depth (active units)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig2_sparseness.png", dpi=150)
    plt.close(fig)


def cv2_summary(means, variances):
    """Within-image CV², summarized over images first and then over units."""
    # Nonnegative activations: a zero mean means all trials were silent.
    active = (means > 0).any(axis=0)
    if not active.any():
        raise ValueError("CV² is undefined for an entirely silent layer")
    mu = means[:, active].astype(np.float64)
    cv2 = np.full_like(mu, np.nan)
    np.divide(variances[:, active], mu ** 2, out=cv2, where=mu > 0)
    per_unit = np.nanmedian(cv2, axis=0)
    q1, median, q3 = np.quantile(per_unit, [0.25, 0.5, 0.75])

    # A relative cutoff preserves scale invariance in the sensitivity check.
    keep = mu > CV2_SENSITIVITY_FRACTION * mu.mean(axis=0)
    cv2[~keep] = np.nan
    return {
        "n_units": int(active.sum()),
        "n_pairs": int((mu > 0).sum()),
        "cv2_median": float(median), "cv2_q1": float(q1), "cv2_q3": float(q3),
        "n_pairs_filtered": int(keep.sum()),
        "cv2_median_filtered": float(np.median(np.nanmedian(cv2, axis=0))),
    }


def variability_analysis(root, meta, results):
    # The default pass is not listed in runs in older metadata.
    files = {r["sigma"]: f"noisy_{r['tag']}.npz" for r in meta.get("runs", []) if r["tag"]}
    files[meta["sigma"]] = "noisy.npz"
    if meta["trials"] < 2:
        raise ValueError("Trial variance requires at least two trials per image")
    by_sigma, baseline = {}, {}
    reference = None
    for sigma, filename in sorted(files.items()):
        with np.load(root / "activations" / filename) as noisy:
            ids = np.stack([noisy[k] for k in ("image_idx", "trial_idx", "labels")])
            if reference is None:
                reference = ids
            if not np.array_equal(ids, reference) or len(np.unique(ids[1])) != meta["trials"]:
                raise ValueError(f"Inconsistent images, trials or labels in {filename}")
            by_sigma[str(sigma)] = {}
            for name in LAYERS:
                arr = align_trials(noisy, name)
                mean_t = arr.mean(axis=1)
                var_t = arr.var(axis=1, ddof=1)
                summary = cv2_summary(mean_t, var_t)

                # Retain the original ratio of image-averaged variance and mean.
                u_mean, u_var = mean_t.mean(axis=0), var_t.mean(axis=0)
                good = u_mean > 1e-6
                fano = u_var[good] / u_mean[good]
                summary["fano_median"] = float(np.median(fano))
                by_sigma[str(sigma)][name] = summary
                if sigma == meta["sigma"]:
                    baseline[name] = u_mean[good], u_var[good], fano
                    results[name]["fano_median"] = summary["fano_median"]
                    results[name]["fano_q1"] = float(np.quantile(fano, 0.25))
                    results[name]["fano_q3"] = float(np.quantile(fano, 0.75))
    results["cv2_sensitivity_fraction"] = CV2_SENSITIVITY_FRACTION
    results["variability_by_sigma"] = by_sigma
    plot_variability(root, meta, baseline, by_sigma)


def plot_variability(root, meta, baseline, by_sigma):
    fig3, axes3 = plt.subplots(1, len(LAYERS), figsize=(15, 3.7), sharex=True, sharey=True)
    # Common limits include both coordinates so the reference line cannot crop the data.
    coords = np.concatenate([v for mean, var, _ in baseline.values() for v in (mean, var)])
    lim = [coords[coords > 0].min() * 0.7, coords.max() * 1.5]
    for k, name in enumerate(LAYERS):
        u_mean, u_var, fano = baseline[name]
        ax = axes3[k]
        ax.scatter(u_mean, u_var, s=10, alpha=0.48, color="#205f92", lw=0)
        ax.plot(lim, lim, "--", color="0.45", lw=1)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Mean activation")
        ax.set_title(LAYER_TITLES[name], fontsize=10)
        ax.grid(alpha=0.2)
        ax.text(0.04, 0.92, f"Median FF = {np.median(fano):.3f}", transform=ax.transAxes, fontsize=9)
    axes3[0].set_ylabel("Within-image trial variance")
    fig3.suptitle(f"Fig 3. Activation variance vs mean (σ = {meta['sigma']}, "
                  f"{meta['trials']} trials per image)   ·   Dashed line marks variance = mean")
    fig3.tight_layout()
    fig3.savefig(root / "figures" / "fig3_variance_vs_mean.png", dpi=150, bbox_inches="tight")
    plt.close(fig3)

    fig4, (ax4, ax_cv) = plt.subplots(1, 2, figsize=(12, 4.7), width_ratios=[1, 1.45])
    ax4.boxplot([baseline[n][2] for n in LAYERS], tick_labels=LAYERS, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#fdbf6f"), medianprops=dict(color="firebrick"))
    ax4.set_yscale("log")
    ax4.set_ylabel("Fano ratio (activation units)")
    ax4.set_title(f"A   Fano ratio by layer at σ = {meta['sigma']}", loc="left", fontsize=11)
    ax4.grid(axis="y", alpha=0.25)
    sigmas = [float(s) for s in by_sigma]
    for name, marker in zip(LAYERS, "osD^v"):
        medians = [stats[name]["cv2_median"] for stats in by_sigma.values()]
        ax_cv.plot(sigmas, medians, marker=marker, lw=1.8, ms=5, label=name)
    ax_cv.set(xscale="log", yscale="log", xlabel="Input noise σ", ylabel="Median within-image CV²")
    ax_cv.set_xticks(sigmas, labels=[f"{s:g}" for s in sigmas])
    ax_cv.set_title("B   Relative variability across noise levels", loc="left", fontsize=11)
    ax_cv.legend(fontsize=9, loc="lower right", ncol=2)
    ax_cv.grid(alpha=0.25)
    fig4.suptitle(f"Fig 4. Trial-to-trial variability of activations ({meta['trials']} trials per image)")
    fig4.tight_layout()
    fig4.savefig(root / "figures" / "fig4_fano_by_layer.png", dpi=150)
    plt.close(fig4)


def main():
    root = Path(__file__).resolve().parents[1]
    meta = json.loads((root / "activations" / "meta.json").read_text())
    results = {"model": meta["model"],
               "clean_subset_accuracy": meta["clean_subset_accuracy"],
               "sigma": meta["sigma"], "trials": meta["trials"]}
    with np.load(root / "activations" / "clean.npz") as clean:
        tuning_and_sparseness(root, clean, results)
    variability_analysis(root, meta, results)
    (root / "activations" / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))

    print(f"model accuracy on clean subset: {results['clean_subset_accuracy']:.3f}")
    print(f"{'layer':>8} {'S median':>10} {'Fano median':>12} {'Fano IQR':>16} {'CV^2 median':>12}")
    for name in LAYERS:
        r = results[name]
        print(f"{name:>8} {r['sparseness_median']:>10.3f} {r['fano_median']:>12.3f} "
              f"[{r['fano_q1']:.2f},{r['fano_q3']:.2f}]"
              f"{results['variability_by_sigma'][str(meta['sigma'])][name]['cv2_median']:>12.3f}")
    print("figures -> figures/fig1..fig4, stats -> activations/results.json")


if __name__ == "__main__":
    main()
