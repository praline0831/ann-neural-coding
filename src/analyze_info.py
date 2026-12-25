# -*- coding: utf-8 -*-
"""Information theory (RQs): per-unit MI with zero-safe bins and small-word population MI with null bands.

Fixes relative to baseline:
  * Zero activations are never merged with positive activations (zero-separated binning).
  * Miller-Madow estimates are NOT clipped at 0; negative estimates can be seen and reported.
  * Every MI curve is plotted with its permutation-null band so estimator bias is directly visible.
  * Explicitly distinguishes I(class; word) from I(image_stimulus_identity; word), with the
    correct entropy ceiling for each (log2(10) vs log2(n_images)).
  * Single-unit MI is reported on both clean pass and noisy trials (different data regimes labeled).
"""
import json
import math

import numpy as np

from config import ACT_DIR, MIN_MEAN_ACTIVE, SINGLE_LAYERS
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned
from stats_utils import (mi_mm_words, mi_permutation_null, save_fig, setup_matplotlib, zero_separated_4bin_ids, save_json)


def main():
    plt = setup_matplotlib()
    from config import COLORS

    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    y_clean = aligned_labels(clean)
    rng = np.random.default_rng(20261226)

    # ---------------- Per-unit MI: clean pass and sigma=0.1 noisy trials ----------------
    d01, info01 = load_dataset(meta, "pix_s010")
    Tn = int(info01["trials"])
    yimg1 = aligned_labels(d01)
    y_rep1 = np.repeat(yimg1, Tn)
    img_groups1 = np.repeat(np.arange(len(yimg1)), Tn)
    n_img1 = len(yimg1)

    per_unit_res = {"binning_rule": "exact 0 gets its own bin when zero-fraction >= 0.2 (positive values split into 3 positive-quantile bins); otherwise standard 4 quantile bins with side='left'", "clean": {}, "noisy_s01": {}}
    box_clean, box_noisy = [], []

    for layer in SINGLE_LAYERS:
        Ac = to_aligned(clean, layer)[0][:, 0, :]
        act = np.flatnonzero(Ac.mean(axis=0) > MIN_MEAN_ACTIVE)
        mis_c, above95_c, null_means_c = [], [], []
        for u in act:
            ids, npat = zero_separated_4bin_ids(Ac[:, u])
            m_u = mi_mm_words(ids, y_clean, 10, npat, clip=False)
            null_arr = mi_permutation_null(ids, y_clean, 10, npat, rng, n_perm=15, mode="label")
            mis_c.append(m_u)
            null_means_c.append(float(np.mean(null_arr)))
            above95_c.append(bool(m_u > np.quantile(null_arr, 0.95)))
        # Noisy trials MI on sigma=0.1 (subsample 150 units or all active up to 200 for null speed)
        A1 = to_aligned(d01, layer)[0]
        X1 = A1.reshape(-1, A1.shape[2])
        act1 = np.flatnonzero(X1.mean(axis=0) > MIN_MEAN_ACTIVE)
        mis_n = []
        above95_n = []
        null_means_n = []
        sub_n = rng.choice(act1, size=min(120, len(act1)), replace=False)
        null_n_sample = []
        for u in act1:
            ids, npat = zero_separated_4bin_ids(X1[:, u])
            mis_n.append(mi_mm_words(ids, y_rep1, 10, npat, clip=False))
        for u in sub_n:
            ids, npat = zero_separated_4bin_ids(X1[:, u])
            m_u = mi_mm_words(ids, y_rep1, 10, npat, clip=False)
            null_arr = mi_permutation_null(ids, y_rep1, 10, npat, rng, n_perm=10, mode="block", groups_for_block=img_groups1)
            null_means_n.append(float(np.mean(null_arr)))
            null_n_sample.extend(null_arr.tolist())
            above95_n.append(bool(m_u > np.quantile(null_arr, 0.95)))

        per_unit_res["clean"][layer] = {
            "n_active": int(len(act)),
            "mi_median": float(np.median(mis_c)), "mi_q1": float(np.quantile(mis_c, 0.25)), "mi_q3": float(np.quantile(mis_c, 0.75)),
            "mi_max": float(np.max(mis_c)), "null_mean_across_units": float(np.mean(null_means_c)),
            "frac_units_above_null95": float(np.mean(above95_c)),
        }
        per_unit_res["noisy_s01"][layer] = {
            "n_active": int(len(act1)),
            "mi_median": float(np.median(mis_n)), "mi_q1": float(np.quantile(mis_n, 0.25)), "mi_q3": float(np.quantile(mis_n, 0.75)),
            "mi_max": float(np.max(mis_n)), "null_mean_subsample": float(np.mean(null_means_n)),
            "frac_units_above_null95_subsample": float(np.mean(above95_n)),
            "null_note": "Block label permutation at base-image level (permutes class labels among images, keeping 30 trials of each image together); null estimated on 120 random active units per layer",
        }
        box_clean.append(mis_c)
        box_noisy.append(mis_n)

    # ---------------- Small-word population MI on sigma=0.1 with null bands ----------------
    small_word = {"N_grid": [1, 2, 3, 4], "n_draws": 30, "n_null_permutations_per_draw": 8, "layers": {}}
    curve_cache = {}
    for layer in ["layer3", "pool"]:
        arr = to_aligned(d01, layer)[0]
        X = arr.reshape(-1, arr.shape[2])
        active = np.flatnonzero(X.mean(axis=0) > MIN_MEAN_ACTIVE)
        medians = np.median(X, axis=0)
        L_res = {"class": {"N": [1, 2, 3, 4], "mean": [], "std_over_draws": [], "null_mean": [], "null_q05": [], "null_q95": []},
                 "image_stim": {"N": [1, 2, 3, 4], "mean": [], "std_over_draws": [], "null_mean": [], "null_q05": [], "null_q95": []},
                 "ceiling_class_bits": math.log2(10), "ceiling_image_stim_bits": math.log2(n_img1)}
        for N in [1, 2, 3, 4]:
            npat = 2 ** N
            mc_list, nc_means, nc_q05, nc_q95 = [], [], [], []
            mi_list, ni_means, ni_q05, ni_q95 = [], [], [], []
            for _ in range(30):
                u = rng.choice(active, size=N, replace=False)
                w = (X[:, u] > medians[u]).astype(np.int64) @ (1 << np.arange(N, dtype=np.int64))
                mc = mi_mm_words(w, y_rep1, 10, npat, clip=False)
                nmc = mi_permutation_null(w, y_rep1, 10, npat, rng, n_perm=8, mode="block", groups_for_block=img_groups1)
                mc_list.append(mc)
                nc_means.append(float(np.mean(nmc)))
                nc_q05.append(float(np.quantile(nmc, 0.05)))
                nc_q95.append(float(np.quantile(nmc, 0.95)))

                mi = mi_mm_words(w, img_groups1, n_img1, npat, clip=False)
                nmi = mi_permutation_null(w, img_groups1, n_img1, npat, rng, n_perm=8, mode="label")
                mi_list.append(mi)
                ni_means.append(float(np.mean(nmi)))
                ni_q05.append(float(np.quantile(nmi, 0.05)))
                ni_q95.append(float(np.quantile(nmi, 0.95)))
            for tag_d, arr_list, n_mean, n05, n95 in [
                ("class", mc_list, nc_means, nc_q05, nc_q95),
                ("image_stim", mi_list, ni_means, ni_q05, ni_q95),
            ]:
                L_res[tag_d]["mean"].append(float(np.mean(arr_list)))
                L_res[tag_d]["std_over_draws"].append(float(np.std(arr_list, ddof=1)))
                L_res[tag_d]["null_mean"].append(float(np.mean(n_mean)))
                L_res[tag_d]["null_q05"].append(float(np.mean(n05)))
                L_res[tag_d]["null_q95"].append(float(np.mean(n95)))
        small_word["layers"][layer] = L_res
        curve_cache[layer] = L_res

    res = {"per_unit": per_unit_res, "small_word": small_word,
           "interpretation_note": "Unclipped Miller-Madow estimates; small-word N<=4 keeps word spaces (<=16 bins) well within sample support and paired null bands verify estimator behavior."}
    save_json(ACT_DIR / "info_results.json", res)

    # ---------------- Figures ----------------
    fig1, ax1 = plt.subplots(figsize=(10.5, 5.2))
    pos = np.arange(len(SINGLE_LAYERS))
    w = 0.36
    b1 = ax1.boxplot(box_clean, positions=pos - w / 2 - 0.02, widths=w, showfliers=False, patch_artist=True,
                     boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color=COLORS["blue"], lw=2), tick_labels=SINGLE_LAYERS)
    b2 = ax1.boxplot(box_noisy, positions=pos + w / 2 + 0.02, widths=w, showfliers=False, patch_artist=True,
                     boxprops=dict(facecolor="#fdae61"), medianprops=dict(color=COLORS["vermillion"], lw=2), tick_labels=SINGLE_LAYERS)
    ax1.axhline(0.0, color="gray", ls="--", lw=1, label="zero MI reference (null means listed in text)")
    nulls_txt = " ".join(["%s:%.4f" % (k, per_unit_res["clean"][k]["null_mean_across_units"]) for k in SINGLE_LAYERS])
    ax1.text(0.01, 0.97, "Clean label-shuffle null means (bits):\n" + nulls_txt, transform=ax1.transAxes,
             va="top", ha="left", fontsize=8, bbox=dict(fc="white", ec="#cccccc", alpha=0.92))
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
        L = curve_cache[layer]
        Ns = L["class"]["N"]
        # Top row: class MI
        axc = axes2[0, col_i]
        axc.fill_between(Ns, L["class"]["null_q05"], L["class"]["null_q95"], color="gray", alpha=0.25, label="Block label-shuffle null 5–95%")
        axc.plot(Ns, L["class"]["null_mean"], "--", color="gray", lw=1.5, label="Null mean")
        axc.errorbar(Ns, L["class"]["mean"], yerr=L["class"]["std_over_draws"], fmt="o-", color=COLORS["green"], lw=2, capsize=4, label="Observed I(class; word)")
        axc.set_ylabel("MI [bits, unclipped MM]")
        axc.set_title("%s: I(class; word), ceiling log2(10)=%.2f bits" % (layer, math.log2(10)))
        axc.legend(fontsize=8, loc="upper left")

        # Bottom row: image stimulus MI
        axi = axes2[1, col_i]
        axi.fill_between(Ns, L["image_stim"]["null_q05"], L["image_stim"]["null_q95"], color="gray", alpha=0.25, label="Trial-label shuffle null 5–95%")
        axi.plot(Ns, L["image_stim"]["null_mean"], "--", color="gray", lw=1.5, label="Null mean")
        axi.errorbar(Ns, L["image_stim"]["mean"], yerr=L["image_stim"]["std_over_draws"], fmt="s-", color=COLORS["blue"], lw=2, capsize=4, label="Observed I(image stimulus; word)")
        axi.set_ylabel("MI [bits, unclipped MM]")
        axi.set_xlabel("Population size N (active units, binary words, small N)")
        axi.set_title("%s: I(image stimulus identity; word), stimuli = %d base images" % (layer, n_img1))
        axi.set_xticks(Ns)
        axi.legend(fontsize=8, loc="upper left")
    fig2.suptitle("Fig 12. Small-word direct-method mutual information with permutation-null bands (σ=0.1)", y=1.0)
    fig2.tight_layout()
    save_fig(fig2, "fig12_smallword_mi_null.png")
    plt.close(fig2)

    print("Info analysis done.")
    for layer in SINGLE_LAYERS:
        print(" ", layer, "clean MI med=%.4f (null %.4f), noisy MI med=%.4f (null sub %.4f)" % (
            per_unit_res["clean"][layer]["mi_median"], per_unit_res["clean"][layer]["null_mean_across_units"],
            per_unit_res["noisy_s01"][layer]["mi_median"], per_unit_res["noisy_s01"][layer]["null_mean_subsample"]))
    for layer in ["layer3", "pool"]:
        L = curve_cache[layer]
        print(" ", layer, "small-word class I vs null at N=1..4:", [round(x, 4) for x in L["class"]["mean"]],
              "null:", [round(x, 4) for x in L["class"]["null_mean"]])


if __name__ == "__main__":
    main()
