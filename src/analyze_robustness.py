# -*- coding: utf-8 -*-
"""M10-A and M10-B robustness checks:
  * M10-A: independent base-image pool (`rob` split: 1500 images disjoint from main clean/noisy/rot sets)
    at sigma in {0.01, 0.05, 0.1, 0.2}, T=20 trials.
  * M10-B: uniform pixel noise U(-sqrt(3)*sigma, +sqrt(3)*sigma) (pre-clamp std = sigma) on main noisy
    base images at sigma in {0.05, 0.1, 0.2}, T=20 trials.

Tests whether the RQ3 linear-probe findings (clean-fixed readout collapse vs noise-refit recovery)
hold on new base images and on a non-Gaussian noise distribution.
"""
import json

import numpy as np
import torch

from config import ACT_DIR, LR_C_CLEAN, LR_C_NOISY, ROB_SIGMAS, UNIF_SIGMAS
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned
from stats_utils import fit_scaler_lr, paired_t_ci, save_fig, setup_matplotlib, save_json
from spawn_cv import run_spawn_cv_jobs

PROB_LAYERS = ["pool", "layer3"]


def main():
    plt = setup_matplotlib()
    from config import COLORS

    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    clean_ids = np.unique(clean["image_idx"]).astype(np.int64)
    ct_ids = np.asarray(meta["splits"]["clean_train"], dtype=np.int64)
    m_ct = np.isin(clean_ids, ct_ids)
    y_clean = aligned_labels(clean)

    # Fixed clean-trained probes from main clean_train features (transferred unchanged to new datasets)
    fixed_models = {}
    for layer in PROB_LAYERS:
        Ac = to_aligned(clean, layer)[0][:, 0, :][m_ct]
        sc, clf, _ = fit_scaler_lr(Ac, y_clean[m_ct], C=LR_C_CLEAN)
        fixed_models[layer] = (sc, clf)

    main_dec = json.loads((ACT_DIR / "decoding_results.json").read_text(encoding="utf-8")) if (ACT_DIR / "decoding_results.json").exists() else None

    out = {"rob_pool_gaussian": {}, "uniform_noise": {}, "main_gaussian_reference": {}}

    # Main Gaussian reference at matching sigmas from decoding_results (1500 base images, T=30)
    if main_dec is not None:
        for layer in PROB_LAYERS:
            out["main_gaussian_reference"][layer] = {}
            for s in [0.05, 0.1, 0.2]:
                e = main_dec["by_layer"][layer]["per_sigma"][f"{s:g}"]
                out["main_gaussian_reference"][layer][f"{s:g}"] = {
                    "net": e["acc"]["net_logits"], "clean_fixed": e["acc"]["lr_clean_fixed"],
                    "noise_refit": e["acc"]["lr_noise_refit_cv"],
                    "refit_minus_net": e["diff_vs_net_ci95"]["lr_noise_refit_cv"],
                    "clean_minus_net": e["diff_vs_net_ci95"]["lr_clean_fixed"],
                }

    # Evaluate rob pool and uniform noise on pool and layer3 using spawn CV engine
    for group_tag, sig_list, ds_prefix in [
        ("rob_pool_gaussian", ROB_SIGMAS, "rob"),
        ("uniform_noise", UNIF_SIGMAS, "unif"),
    ]:
        for s in sig_list:
            ds_key = "%s_s%03d" % (ds_prefix, int(round(s * 100)))
            d, info = load_dataset(meta, ds_key)
            Tn = int(info["trials"])
            yimg = aligned_labels(d)
            n_img = len(yimg)
            labels_rep = np.repeat(yimg, Tn)
            lg = to_aligned(d, "logits")[0].reshape(-1, 10)
            p_net = torch.from_numpy(lg).argmax(dim=1).numpy()
            im_net = (p_net.reshape(n_img, Tn) == labels_rep.reshape(n_img, Tn)).astype(float).mean(axis=1)
            cond_s, tasks_s = {}, []
            for layer in PROB_LAYERS:
                arr_l = to_aligned(d, layer)[0]
                R_full = arr_l.reshape(-1, arr_l.shape[-1])
                cond_s[layer] = [R_full]
                tasks_s.append(("rf", layer, R_full.shape[1], 0, list(range(R_full.shape[1]))))
            res_rf, nc_rf = run_spawn_cv_jobs(cond_s, labels_rep, n_img, Tn, tasks_s, method="logreg", C=LR_C_NOISY,
                                              n_splits=3, max_workers=4, cache_dir=ACT_DIR / "_work", cache_tag=ds_key)
            for layer in PROB_LAYERS:
                arr_l = to_aligned(d, layer)[0]
                R_full = arr_l.reshape(-1, arr_l.shape[-1])
                sc_c, clf_c = fixed_models[layer]
                p_cf = clf_c.predict(sc_c.transform(R_full))
                im_cf = (p_cf.reshape(n_img, Tn) == labels_rep.reshape(n_img, Tn)).astype(float).mean(axis=1)
                im_rf = res_rf[("rf", layer, R_full.shape[1], 0)]
                out[group_tag].setdefault(layer, {})[f"{s:g}"] = {
                    "net": float(im_net.mean()), "clean_fixed": float(im_cf.mean()), "noise_refit": float(im_rf.mean()),
                    "refit_minus_net_ci95": list(paired_t_ci(im_rf - im_net)), "clean_minus_net_ci95": list(paired_t_ci(im_cf - im_net)),
                    "n_images": int(n_img), "trials": Tn, "cv_folds": 3, "train_trials_per_image": 4,
                }

    save_json(ACT_DIR / "robustness_results.json", out)

    # ---------------- Figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    # Panel A: main vs independent base-image pool at sigma=0.1 (pool and layer3)
    axA = axes[0]
    labels_bar = ["pool:\nmain imgs", "pool:\nindep imgs", "layer3:\nmain imgs", "layer3:\nindep imgs"]
    v_p_main = out["main_gaussian_reference"]["pool"]["0.1"]["refit_minus_net"]
    v_p_indep = out["rob_pool_gaussian"]["pool"]["0.1"]["refit_minus_net_ci95"]
    v_l_main = out["main_gaussian_reference"]["layer3"]["0.1"]["refit_minus_net"]
    v_l_indep = out["rob_pool_gaussian"]["layer3"]["0.1"]["refit_minus_net_ci95"]
    ordered = [v_p_main, v_p_indep, v_l_main, v_l_indep]
    means = [100 * v[0] for v in ordered]
    lo_err = [100 * (v[0] - v[1]) for v in ordered]
    hi_err = [100 * (v[2] - v[0]) for v in ordered]
    bars = axA.bar(range(4), means, yerr=[lo_err, hi_err], capsize=5, color=["#1F6E6C", "#7FB8B5", "#B8563F", "#D89A8B"], alpha=0.92)
    axA.axhline(0.0, color="black", ls="--", lw=1)
    axA.set_xticks(range(4), labels_bar, fontsize=8.5)
    axA.set_ylabel("Noise-refit LR minus network accuracy (pp)")
    axA.set_title("A. Readout-refit advantage at σ=0.1: main vs new images", fontsize=9.8)
    for b, m in zip(bars, means):
        axA.text(b.get_x() + b.get_width() / 2, b.get_height() + (2 if m >= 0 else -4), "%+.1f" % m, ha="center", va="bottom" if m >= 0 else "top", fontsize=8.5)

    # Panel B: Gaussian vs uniform noise on net and refit curves (pool)
    axB = axes[1]
    s_common = [0.05, 0.1, 0.2]
    g_net_r = [out["main_gaussian_reference"]["pool"][f"{s:g}"]["net"] for s in s_common]
    u_net = [out["uniform_noise"]["pool"][f"{s:g}"]["net"] for s in s_common]
    g_rf = [out["main_gaussian_reference"]["pool"][f"{s:g}"]["noise_refit"] for s in s_common]
    u_rf = [out["uniform_noise"]["pool"][f"{s:g}"]["noise_refit"] for s in s_common]
    axB.plot(s_common, g_net_r, "o-", color=COLORS["teal"], lw=2.2, label="Gaussian net logits")
    axB.plot(s_common, g_rf, "^--", color=COLORS["teal"], lw=1.8, label="Gaussian refit LR (CV)")
    axB.plot(s_common, u_net, "s-", color=COLORS["persimmon"], lw=2.2, label="Uniform net logits")
    axB.plot(s_common, u_rf, "d--", color=COLORS["persimmon"], lw=1.8, label="Uniform refit LR (CV)")
    axB.axhline(0.1, color="gray", ls=":", lw=1)
    axB.set_xticks(s_common, labels=[f"{s:g}" for s in s_common])
    axB.set_xlabel("Pre-clamp noise std σ (matched std)")
    axB.set_ylabel("10-class accuracy (pool)")
    axB.set_ylim(0, 1.0)
    axB.set_title("B. Gaussian vs uniform pixel noise (same base images)", fontsize=9.8)
    axB.legend(fontsize=8)

    # Panel C: clean-fixed vs refit difference across all 3 conditions at sigma=0.1
    axC = axes[2]
    conds_lbl = ["Gaussian\nmain pool", "Gaussian\nindep pool", "Uniform\nmain pool"]
    net_vals = [out["main_gaussian_reference"]["pool"]["0.1"]["net"], out["rob_pool_gaussian"]["pool"]["0.1"]["net"], out["uniform_noise"]["pool"]["0.1"]["net"]]
    cf_vals = [out["main_gaussian_reference"]["pool"]["0.1"]["clean_fixed"], out["rob_pool_gaussian"]["pool"]["0.1"]["clean_fixed"], out["uniform_noise"]["pool"]["0.1"]["clean_fixed"]]
    rf_vals = [out["main_gaussian_reference"]["pool"]["0.1"]["noise_refit"], out["rob_pool_gaussian"]["pool"]["0.1"]["noise_refit"], out["uniform_noise"]["pool"]["0.1"]["noise_refit"]]
    xc = np.arange(3); wc = 0.26
    axC.bar(xc - wc, net_vals, width=wc, color=COLORS["black"], alpha=0.8, label="Network logits")
    axC.bar(xc, cf_vals, width=wc, color=COLORS["blue"], alpha=0.85, label="Clean-fixed LR probe")
    axC.bar(xc + wc, rf_vals, width=wc, color=COLORS["green"], alpha=0.85, label="Noise-refit LR (CV)")
    axC.set_xticks(xc, conds_lbl, fontsize=8.5)
    axC.set_ylabel("10-class accuracy at σ=0.1 (pool)")
    axC.set_ylim(0, 0.65)
    axC.set_title("C. Summary at σ=0.1 across 3 evaluation settings", fontsize=9.8)
    axC.legend(fontsize=7.8)

    fig.suptitle("Fig 20. Robustness across independent base images and non-Gaussian noise (M10-A / M10-B)", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig20_robustness_checks.png")
    plt.close(fig)

    print("Robustness analysis done.")
    print(json.dumps(out["rob_pool_gaussian"]["pool"], indent=1))


if __name__ == "__main__":
    main()
