# -*- coding: utf-8 -*-
"""Signed Miller–Madow MI with shared label permutations for each reported statistic."""
import json
import math
from pathlib import Path

import numpy as np

from config import ACT_DIR, COLORS, MIN_MEAN_ACTIVE, SINGLE_LAYERS
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned
from stats_utils import (class_mi_permutations, image_mi_permutations, permutation_p,
                         save_fig, save_json, setup_matplotlib, zero_separated_4bin_ids)

N_PERM = 999
SEED = 20261226
WORD_LAYERS = ("layer3", "pool")
N_GRID = [1, 2, 3, 4]
N_DRAWS = 30
# One family of layer medians (clean/noisy) and word means (class/identity).
N_TESTS = 2 * len(SINGLE_LAYERS) + 2 * len(WORD_LAYERS) * len(N_GRID)


def summarize_test(statistics):
    """Compare like with like: first aggregate across columns within each permutation."""
    null = statistics[1:]
    p = float(permutation_p(statistics))
    return {"null_mean": float(null.mean()), "null_q05": float(np.quantile(null, 0.05)),
            "null_q95": float(np.quantile(null, 0.95)), "p_empirical": p,
            "p_bonferroni": min(1.0, N_TESTS * p)}


def per_unit_mi(activations, labels, rng):
    n_images, trials, n_units = activations.shape
    X = activations.reshape(-1, n_units)
    active = np.flatnonzero(X.mean(axis=0) > MIN_MEAN_ACTIVE)
    bins = np.empty((len(active), n_images, trials), dtype=np.uint8)
    for j, u in enumerate(active):
        ids, _ = zero_separated_4bin_ids(X[:, u])
        bins[j] = ids.reshape(n_images, trials)
    values = class_mi_permutations(bins, labels, 4, rng, N_PERM)
    observed = values[0]
    unit_p = np.full(n_units, np.nan)
    unit_p[active] = permutation_p(values)
    result = {
        "n_active": int(len(active)), "mi_median": float(np.median(observed)),
        "mi_q1": float(np.quantile(observed, 0.25)), "mi_q3": float(np.quantile(observed, 0.75)),
        "mi_max": float(observed.max()),
        "unit_p_empirical": unit_p.tolist(),
        **summarize_test(np.median(values, axis=1)),
    }
    return result, observed


def encode_words(X, medians, active, draws, size):
    units = np.asarray(draws, dtype=np.int64)
    if (units.shape != (N_DRAWS, size) or not np.isin(units, active).all()
            or np.any(np.diff(np.sort(units, axis=1), axis=1) == 0)):
        raise ValueError("Expected fixed draws of distinct active units for each word")
    return np.stack([(X[:, u] > medians[u]) @ (1 << np.arange(size)) for u in units])


def main():
    plt = setup_matplotlib()
    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    noisy, _ = load_dataset(meta, "pix_s010")
    y_clean = aligned_labels(clean)
    y_noisy = aligned_labels(noisy)
    n_img1 = len(y_noisy)
    # Reset the relevant stream for every layer/size to share each label shuffle.
    clean_seed, noisy_seed, identity_seed = np.random.SeedSequence(SEED).spawn(3)
    per_unit_res = {
        "binning_rule": "Separate zero at zero fraction >= 0.2, otherwise marginal quartiles.",
        "unit_p_note": "Unadjusted p by activation column, null for inactive units. "
                       "Layer tests use the median across all active units.",
        "clean": {}, "noisy_s01": {},
    }
    box_clean, box_noisy = [], []
    for layer in SINGLE_LAYERS:
        for key, dataset, labels, seed, box in [
            ("clean", clean, y_clean, clean_seed, box_clean),
            ("noisy_s01", noisy, y_noisy, noisy_seed, box_noisy),
        ]:
            res, observed = per_unit_mi(to_aligned(dataset, layer)[0], labels, np.random.default_rng(seed))
            per_unit_res[key][layer] = res
            box.append(observed)
        print("Single-unit MI complete:", layer, flush=True)

    # Freeze the original draws independently of the permutation budget.
    draws = json.loads(Path(__file__).with_name("info_word_draws.json").read_text(encoding="utf8"))
    small_word = {"N_grid": N_GRID, "n_draws": N_DRAWS, "draw_source": draws["source"], "layers": {}}
    for layer in WORD_LAYERS:
        arr = to_aligned(noisy, layer)[0]
        X = arr.reshape(-1, arr.shape[2])
        active = np.flatnonzero(X.mean(axis=0) > MIN_MEAN_ACTIVE)
        medians = np.median(X, axis=0)
        layer_res = {"class": {"N": N_GRID}, "image_stim": {"N": N_GRID},
                     "ceiling_class_bits": math.log2(10), "ceiling_image_stim_bits": math.log2(n_img1)}
        for N in N_GRID:
            words = encode_words(X, medians, active, draws[layer][str(N)], N).reshape(N_DRAWS, n_img1, -1)
            for tag, values in [
                ("class", class_mi_permutations(words, y_noisy, 2**N, np.random.default_rng(noisy_seed), N_PERM)),
                ("image_stim", image_mi_permutations(words, 2**N, np.random.default_rng(identity_seed), N_PERM)),
            ]:
                means = values.mean(axis=1)
                stats = {"mean": float(means[0]), "std_over_draws": float(values[0].std(ddof=1)),
                         **summarize_test(means)}
                for metric, value in stats.items():
                    layer_res[tag].setdefault(metric, []).append(value)
            print("Word MI complete:", layer, N, flush=True)
        small_word["layers"][layer] = layer_res

    res = {"per_unit": per_unit_res, "small_word": small_word,
           "permutation": {"n_perm": N_PERM, "seed": SEED, "n_tests": N_TESTS,
                           "class": "One label per base image, all trials kept together.",
                           "image_stim": "Shuffle trial IDs across responses, preserving trials per ID.",
                           "test": "Upper tail including ties, plus-one p. Bonferroni across layer medians and word means."},
           "activation_device": meta["device"], "torch_version": meta["torch_version"],
           "numpy_version": np.__version__}
    save_json(ACT_DIR / "info_results.json", res)

    # ---------------- Figures ----------------
    fig1, ax1 = plt.subplots(figsize=(10.5, 5.2))
    pos = np.arange(len(SINGLE_LAYERS))
    w = 0.36
    ax1.boxplot(box_clean, positions=pos - w / 2 - 0.02, widths=w, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color=COLORS["blue"], lw=2), tick_labels=SINGLE_LAYERS)
    ax1.boxplot(box_noisy, positions=pos + w / 2 + 0.02, widths=w, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#fdae61"), medianprops=dict(color=COLORS["vermillion"], lw=2), tick_labels=SINGLE_LAYERS)
    ax1.axhline(0.0, color="gray", ls="--", lw=1)
    ax1.set_ylim(top=1.14 * ax1.get_ylim()[1])
    max_p = max(v["p_bonferroni"] for key in ("clean", "noisy_s01") for v in per_unit_res[key].values())
    ax1.text(0.01, 0.97, f"{N_PERM} image-label permutations per layer median\n"
             f"Max. Bonferroni-adjusted p for medians = {max_p:.3f}",
             transform=ax1.transAxes, va="top", ha="left", fontsize=9)
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(facecolor="#9ecae1", label="Clean pass (2000 images, no added noise)"),
                        Patch(facecolor="#fdae61", label="Noisy trials at σ=0.1 (45,000 trials)")],
               fontsize=9, loc="upper right")
    ax1.set_xticks(pos, SINGLE_LAYERS)
    ax1.set_ylabel("I(unit; class) [bits, unclipped MM, zero-safe bins]")
    ax1.set_title("Fig 11. Single-unit class information on clean pass vs noisy trials (IQR boxes, outliers hidden)")
    fig1.tight_layout()
    save_fig(fig1, "fig11_perunit_mi_clean_vs_noisy.png")
    plt.close(fig1)

    fig2, axes2 = plt.subplots(2, 2, figsize=(11.5, 8.6), sharex=True)
    for col_i, layer in enumerate(["layer3", "pool"]):
        L = small_word["layers"][layer]
        Ns = L["class"]["N"]
        # Top row: class MI
        axc = axes2[0, col_i]
        axc.fill_between(Ns, L["class"]["null_q05"], L["class"]["null_q95"], color="gray", alpha=0.25, label="Block label-shuffle null 5–95%")
        axc.plot(Ns, L["class"]["null_mean"], "--", color="gray", lw=1.5, label="Null mean")
        axc.errorbar(Ns, L["class"]["mean"], yerr=L["class"]["std_over_draws"], fmt="o-", color=COLORS["green"], lw=2, capsize=4, label="Mean ± SD across draws")
        axc.set_ylabel("MI [bits, unclipped MM]")
        axc.set_title("%s: I(class; word), ceiling log2(10)=%.2f bits" % (layer, math.log2(10)))
        axc.legend(fontsize=8, loc="upper left")

        # Bottom row: image stimulus MI
        axi = axes2[1, col_i]
        axi.fill_between(Ns, L["image_stim"]["null_q05"], L["image_stim"]["null_q95"], color="gray", alpha=0.25, label="Trial-label shuffle null 5–95%")
        axi.plot(Ns, L["image_stim"]["null_mean"], "--", color="gray", lw=1.5, label="Null mean")
        axi.errorbar(Ns, L["image_stim"]["mean"], yerr=L["image_stim"]["std_over_draws"], fmt="s-", color=COLORS["blue"], lw=2, capsize=4, label="Mean ± SD across draws")
        axi.set_ylabel("MI [bits, unclipped MM]")
        axi.set_xlabel("Population size N (active units, binary words, small N)")
        axi.set_title("%s: I(image stimulus identity; word), stimuli = %d base images" % (layer, n_img1))
        axi.set_xticks(Ns)
        axi.legend(fontsize=8, loc="upper left")
    max_p = max(max(v[tag]["p_bonferroni"]) for v in small_word["layers"].values()
                for tag in ("class", "image_stim"))
    fig2.suptitle(f"Fig 12. Small-word MI at σ=0.1. Null bands for the mean of {N_DRAWS} draws\n"
                  f"{N_PERM} permutations per mean. Max. Bonferroni-adjusted p for means = {max_p:.3f}", y=1.0)
    fig2.tight_layout()
    save_fig(fig2, "fig12_smallword_mi_null.png")
    plt.close(fig2)


if __name__ == "__main__":
    main()
