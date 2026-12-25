# -*- coding: utf-8 -*-
"""RQ1 Basics: class tuning curves, two sparseness definitions, scale-invariant trial variability (CV^2).

Fixes relative to baseline:
  * Typical units shown near quartiles/median of S_class (not only top-3 extreme outliers), plus max-S reference.
  * Explicit headroom in y-limits so annotation boxes never cover peaks.
  * Separates lifetime sparseness of class means S = 1 - (sum mu_c)^2 / (10 sum mu_c^2) from single-image exact-zero fraction.
  * Reports scale-invariant CV^2 = Var_trial / mean^2 (and SNR variance ratio) across all pixel-noise sigma,
    tracking a fixed clean-active unit set per layer; compares single-position units with channel-GAP features.
"""
import json

import numpy as np

from config import (
    ACT_DIR, CLASSES, CONV_LAYERS, GAP_LAYERS, MIN_MEAN_ACTIVE, PIXEL_SIGMAS,
    SINGLE_LAYERS,
)
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned
from stats_utils import (save_fig, setup_matplotlib, save_json)

LAYER_LABELS = {
    "relu": "stem (relu)",
    "layer1": "layer1",
    "layer2": "layer2",
    "layer3": "layer3",
    "pool": "pool (= layer3 GAP)",
    "gap_relu": "stem GAP (16 ch)",
    "gap_layer1": "layer1 GAP (16 ch)",
    "gap_layer2": "layer2 GAP (32 ch)",
    "gap_layer3": "layer3 GAP (= pool)",
}


def clean_active_mask(A_clean):
    return A_clean.mean(axis=0) > MIN_MEAN_ACTIVE


def sparseness_class(T):
    # T: (n_units, 10) class-mean responses
    s1 = T.sum(axis=1)
    s2 = (T ** 2).sum(axis=1)
    out = np.full(T.shape[0], np.nan, dtype=np.float64)
    ok = s2 > 1e-20
    n_cls = T.shape[1]
    out[ok] = 1.0 - (s1[ok] ** 2) / (n_cls * s2[ok])
    return out


def main():
    plt = setup_matplotlib()
    from config import COLORS

    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    y_clean = aligned_labels(clean) if "image_idx" in clean else clean["labels"]
    # clean.npz has T=1 -> to_aligned returns (n_img,1,...); aligned_labels handles it
    A_clean_all = {}
    for key in SINGLE_LAYERS + GAP_LAYERS:
        arr_c, _ = to_aligned(clean, key)
        A_clean_all[key] = arr_c[:, 0, :]

    res = {
        "clean_accuracy_subset": float(meta["clean_subset_accuracy"]),
        "clean_n_images": int(len(y_clean)),
        "layer_order_single": SINGLE_LAYERS,
        "layer_order_gap": GAP_LAYERS,
        "clean_sparseness": {},
        "cv2_by_sigma": {"sigmas": PIXEL_SIGMAS, "single": {}, "gap": {}},
        "signal_to_noise_variance_ratio": {"sigmas": PIXEL_SIGMAS, "single": {}, "gap": {}},
        "active_definition": "unit mean activation on clean pass > 1e-4 (fixed unit set across sigma)",
        "cv2_formula": "mean_over_images(within-image trial variance ddof=1) divided by mean_over_images(trial mean)^2, per unit",
    }

    # ---------------- Clean sparseness & tuning examples ----------------
    fig1, axes1 = plt.subplots(len(SINGLE_LAYERS), 4, figsize=(15.5, 2.7 * len(SINGLE_LAYERS)), squeeze=False)
    s_data_box = []
    zero_frac_bar = []
    for r, name in enumerate(SINGLE_LAYERS):
        A = A_clean_all[name]
        T = np.stack([A[y_clean == c].mean(axis=0) for c in range(10)], axis=1)
        active = clean_active_mask(A)
        S = sparseness_class(T)
        S_act = S[active]
        act_indices = np.flatnonzero(active)
        order_s = np.argsort(S_act)
        q_targets = [0.25, 0.5, 0.75]
        chosen_cols = []
        for qt in q_targets:
            pos = int(round(qt * (len(order_s) - 1)))
            chosen_cols.append((act_indices[order_s[pos]], "quantile unit"))
        best_local = int(order_s[-1])
        chosen_cols.append((act_indices[best_local], "max S unit"))
        res["clean_sparseness"][name] = {
            "n_units": int(A.shape[1]), "n_active": int(active.sum()),
            "s_class_median": float(np.median(S_act)),
            "s_class_q1": float(np.quantile(S_act, 0.25)),
            "s_class_q3": float(np.quantile(S_act, 0.75)),
            "s_class_max": float(np.max(S_act)),
            "zero_fraction_clean_mean": float((A[:, active] == 0.0).mean()),
            "zero_fraction_clean_per_image_median": float(np.median((A[:, active] == 0.0).mean(axis=1))),
        }
        s_data_box.append(S_act)
        zero_frac_bar.append(res["clean_sparseness"][name]["zero_fraction_clean_mean"])
        for j, (u, tag) in enumerate(chosen_cols):
            ax = axes1[r, j]
            y_vals = T[u]
            ax.plot(range(10), y_vals, marker="o", ms=4.5, lw=1.8, color=COLORS["blue"])
            ax.set_xticks(range(10))
            ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8.5)
            ymax = max(float(np.max(y_vals)), 1e-3)
            ax.set_ylim(0.0, ymax * 1.42)
            pref_c = CLASSES[int(np.argmax(y_vals))]
            ax.text(0.5, 0.97, "%s #%d\npref=%s, S=%.3f" % (name, u, pref_c, S[u]),
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.8,
                    bbox=dict(fc="white", ec="#cccccc", alpha=0.9))
            if j == 0:
                ax.set_ylabel("%s\nmean act" % name, fontsize=9.5)
            if r == 0:
                ax.set_title(["Lower-mid unit", "Median unit", "Upper-mid unit", "Max-S example"][j], fontsize=10)
    fig1.suptitle("Fig 1. Class tuning curves at quartiles/median of class-mean sparseness S and max-S reference (clean pass)", y=1.0)
    fig1.tight_layout()
    save_fig(fig1, "fig01_tuning_typical.png")
    plt.close(fig1)

    fig2, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axL.boxplot(s_data_box, tick_labels=[LAYER_LABELS[k] for k in SINGLE_LAYERS], showfliers=False,
                patch_artist=True, boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color=COLORS["vermillion"], lw=2))
    axL.set_ylabel("Lifetime sparseness of class means $S$")
    axL.set_title("A. Class-mean sparseness across 10 classes (active units)")
    axL.tick_params(axis="x", rotation=15)
    bars = axR.bar(range(len(SINGLE_LAYERS)), zero_frac_bar, color="#9ecae1", edgecolor="#4878a8")
    axR.set_xticks(range(len(SINGLE_LAYERS)))
    axR.set_xticklabels([LAYER_LABELS[k] for k in SINGLE_LAYERS], rotation=15, fontsize=9)
    axR.set_ylabel("Mean fraction of exact-zero activations per image")
    axR.set_ylim(0, max(zero_frac_bar) * 1.25 + 0.02)
    axR.set_title("B. Single-image response silence on clean pass")
    for b, v in zip(bars, zero_frac_bar):
        axR.text(b.get_x() + b.get_width() / 2.0, v + 0.008, "%.2f" % v, ha="center", va="bottom", fontsize=9)
    fig2.tight_layout()
    save_fig(fig2, "fig02_sparseness_and_zeros.png")
    plt.close(fig2)

    # ---------------- CV^2 and SNR variance ratio across sigma ----------------
    all_track = SINGLE_LAYERS + GAP_LAYERS  # compute all keys; gap_layer3 equals pool
    active_masks = {k: clean_active_mask(A_clean_all[k]) for k in all_track}
    cv2_med = {k: [] for k in all_track}
    cv2_q1 = {k: [] for k in all_track}
    cv2_q3 = {k: [] for k in all_track}
    snr_rat = {k: [] for k in all_track}

    for s in PIXEL_SIGMAS:
        ds_key = "pix_" + ("s%03d" % int(round(s * 100)))
        d, _ = load_dataset(meta, ds_key)
        for k in all_track:
            import torch as _torch
            arr, _ = to_aligned(d, k)
            t_arr = _torch.from_numpy(arr)
            m_tr_t = t_arr.mean(dim=1)
            v_tr_t = t_arr.var(dim=1, unbiased=True)
            mk_t = _torch.from_numpy(active_masks[k])
            um = m_tr_t[:, mk_t].mean(dim=0)
            uv = v_tr_t[:, mk_t].mean(dim=0)
            cv2_t = uv / (um ** 2).clamp(min=1e-30)
            cv2_med[k].append(float(cv2_t.median().item()))
            cv2_q1[k].append(float(_torch.quantile(cv2_t.float(), 0.25).item()))
            cv2_q3[k].append(float(_torch.quantile(cv2_t.float(), 0.75).item()))
            sig_var = m_tr_t[:, mk_t].var(dim=0, unbiased=True)
            snr_rat[k].append(float((sig_var / uv.clamp(min=1e-30)).median().item()))

    for k in SINGLE_LAYERS:
        res["cv2_by_sigma"]["single"][k] = {"median": cv2_med[k], "q1": cv2_q1[k], "q3": cv2_q3[k]}
        res["signal_to_noise_variance_ratio"]["single"][k] = snr_rat[k]
    for k in GAP_LAYERS:
        res["cv2_by_sigma"]["gap"][k] = {"median": cv2_med[k],
                                        "q1": cv2_q1[k],
                                        "q3": cv2_q3[k]}
        res["signal_to_noise_variance_ratio"]["gap"][k] = snr_rat[k]

    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    cmap5 = ["#4878a8", "#2b8cbe", "#66c2a5", "#fdae61", "#d7191c"]
    for col, k in zip(cmap5, SINGLE_LAYERS):
        m = np.array(cv2_med[k])
        q1, q3 = np.array(cv2_q1[k]), np.array(cv2_q3[k])
        ax1.plot(PIXEL_SIGMAS, m, "o-", color=col, lw=2, label=LAYER_LABELS[k])
        ax1.fill_between(PIXEL_SIGMAS, q1, q3, color=col, alpha=0.12)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS])
    ax1.set_xlabel("Input Gaussian pixel noise sigma (pre-clamp std)")
    ax1.set_ylabel(r"Median CV^2 = within-image trial Var / mean^2")
    ax1.set_title("A. Single-position units (IQR across units)")
    ax1.legend(fontsize=8.5)

    g_keys = ["gap_relu", "gap_layer1", "gap_layer2", "gap_layer3"]
    for col, k in zip(["#4878a8", "#66c2a5", "#fdae61", "#d7191c"], g_keys):
        m = np.array(cv2_med[k])
        q1, q3 = np.array(cv2_q1[k]), np.array(cv2_q3[k])
        ax2.plot(PIXEL_SIGMAS, m, "s-", color=col, lw=2, label=LAYER_LABELS[k])
        ax2.fill_between(PIXEL_SIGMAS, q1, q3, color=col, alpha=0.12)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS])
    ax2.set_xlabel("Input Gaussian pixel noise sigma")
    ax2.set_title("B. Channel spatial-mean (GAP) features (IQR)")
    ax2.legend(fontsize=8.5)
    fig3.suptitle("Fig 3. Scale-invariant trial-to-trial relative variability (CV^2) vs input noise strength", y=1.02)
    fig3.tight_layout()
    save_fig(fig3, "fig03_cv2_vs_sigma.png")
    plt.close(fig3)

    fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for col, k in zip(cmap5, SINGLE_LAYERS):
        ax1.plot(PIXEL_SIGMAS, snr_rat[k], "o-", color=col, lw=2, label=LAYER_LABELS[k])
    ax1.axhline(1.0, color="black", ls="--", lw=1.2, label="signal var = noise var (1:1)")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS])
    ax1.set_xlabel("Input Gaussian pixel noise sigma"); ax1.set_ylabel("Var(image means) / mean trial variance")
    ax1.set_title("A. Single-position units: signal-to-noise variance ratio")
    ax1.legend(fontsize=8.5)
    for col, k in zip(["#4878a8", "#66c2a5", "#fdae61", "#d7191c"], g_keys):
        ax2.plot(PIXEL_SIGMAS, snr_rat[k], "s-", color=col, lw=2, label=LAYER_LABELS[k])
    ax2.axhline(1.0, color="black", ls="--", lw=1.2)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS])
    ax2.set_xlabel("Input Gaussian pixel noise sigma")
    ax2.set_title("B. Channel-GAP features")
    ax2.legend(fontsize=8.5)
    fig4.suptitle("Fig 4. Ratio of between-image response variance to within-image trial-noise variance (dimensionless)", y=1.02)
    fig4.tight_layout()
    save_fig(fig4, "fig04_signal_noise_variance_ratio.png")
    plt.close(fig4)

    save_json(ACT_DIR / "basics_results.json", res)
    print("Basics done. S_class medians:", {k: round(res["clean_sparseness"][k]["s_class_median"], 4) for k in SINGLE_LAYERS})
    print("CV2 medians @ sigma=0.1 single:", {k: round(res["cv2_by_sigma"]["single"][k]["median"][4], 4) for k in SINGLE_LAYERS})


if __name__ == "__main__":
    main()
