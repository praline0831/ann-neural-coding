# -*- coding: utf-8 -*-
"""RQ3 Decoding: cross-validated 10-class linear probes and principled template decoders.

All evaluations use identical held-out noisy trials (1500 base images disjoint from clean_train).
Medium/large array operations are executed with PyTorch tensor ops (fast allocation path on server);
CV readouts run on the shared spawn-based parallel engine (fork-safe, no large pickling).
"""
import json

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from config import (
    ACT_DIR, CV_FOLDS, LR_C_CLEAN, LR_C_NOISY, LR_MAX_ITER, LR_TOL,
    MIN_MEAN_ACTIVE, N_BOOTSTRAP, PIXEL_SIGMAS,
)
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned
from spawn_cv import run_spawn_cv_jobs
from stats_utils import (fit_scaler_lr, save_fig, setup_matplotlib, save_json)

LAYERS_DEC = ["relu", "layer1", "layer2", "layer3", "pool"]
METHOD_KEYS = [
    "net_logits", "lr_clean_fixed", "lr_noise_refit_cv",
    "wta", "pref_vote_centered", "poisson_mle_full", "poisson_no_f_term",
    "gauss_clean_mle", "gauss_refit_cv_mle",
]


def per_image_acc(pred_np, y_np, n_img, T):
    p_t = torch.from_numpy(np.asarray(pred_np, dtype=np.int64)).reshape(n_img, T)
    y_t = torch.from_numpy(np.asarray(y_np, dtype=np.int64)).reshape(n_img, T)
    return (p_t == y_t).float().mean(dim=1).numpy().astype(np.float64)


def gauss_clean_predict(R_np, Tm_np, Vv_np):
    R_t = torch.from_numpy(np.asarray(R_np, dtype=np.float32))
    mu_t = torch.from_numpy(np.asarray(Tm_np.T, dtype=np.float32))
    var_t = torch.from_numpy(np.asarray(Vv_np.T, dtype=np.float32))
    const = 0.5 * torch.log(var_t).sum(dim=-1)
    out = []
    for b0 in range(0, R_t.shape[0], 1000):
        rb = R_t[b0:b0 + 1000][:, None, :]
        ll = -0.5 * ((rb - mu_t[None, :, :]) ** 2 / var_t[None, :, :]).sum(dim=-1) - const[None, :]
        out.append(ll.argmax(dim=1).numpy())
    return np.concatenate(out).astype(np.int64)


def main():
    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    y_clean = aligned_labels(clean)
    clean_ids = np.unique(clean["image_idx"]).astype(np.int64)
    ct_ids = np.asarray(meta["splits"]["clean_train"], dtype=np.int64)
    m_ct = np.isin(clean_ids, ct_ids)

    Tclean, Vclean, pref, active, eps_v = {}, {}, {}, {}, {}
    clean_lr = {}
    clean_probe_insample = {}
    for layer in LAYERS_DEC:
        Ac_full = to_aligned(clean, layer)[0][:, 0, :]
        Actr = Ac_full[m_ct]
        ytr = y_clean[m_ct]
        T = np.stack([Actr[ytr == c].mean(axis=0) for c in range(10)], axis=1)
        V = np.stack([Actr[ytr == c].var(axis=0, ddof=1) for c in range(10)], axis=1)
        Tclean[layer] = T
        Vclean[layer] = V
        pref[layer] = T.argmax(axis=1)
        active[layer] = Ac_full.mean(axis=0) > MIN_MEAN_ACTIVE
        mean_v = float(np.mean(V[V > 0])) if np.any(V > 0) else 1.0
        eps_v[layer] = max(1e-6, 1e-3 * mean_v)
        sc_c, clf_c, _ = fit_scaler_lr(Actr[:, active[layer]], ytr, C=LR_C_CLEAN)
        clean_lr[layer] = (sc_c, clf_c)
        clean_probe_insample[layer] = float(np.mean(clf_c.predict(sc_c.transform(Ac_full[:, active[layer]])) == y_clean))

    import gc
    import time as _time
    t_start = _time.time()
    by_layer = {layer: {"clean_pass_lr_probe_acc": clean_probe_insample[layer], "per_sigma": {}} for layer in LAYERS_DEC}
    nonconv_tot = 0
    n_img_ref, T_ref = None, None

    # Process one sigma at a time so peak RAM stays small (no 8-sigma feature cache in RAM)
    for s in PIXEL_SIGMAS:
        key = "pix_s%03d" % int(round(s * 100))
        d, info = load_dataset(meta, key)
        Tn = int(info["trials"])
        n_im = int(info["n_images"])
        n_img_ref, T_ref = n_im, Tn
        y_img = aligned_labels(d)
        y_rep = np.repeat(y_img, Tn)
        logits_s = to_aligned(d, "logits")[0].reshape(-1, 10)
        p_net = torch.from_numpy(logits_s).argmax(dim=1).numpy()
        im_net = per_image_acc(p_net, y_rep, n_img_ref, T_ref)

        cur_R = {}
        cond_s, tasks_s = {}, []
        for layer in LAYERS_DEC:
            arr_l = to_aligned(d, layer)[0]
            R_full = arr_l.reshape(-1, arr_l.shape[-1])
            cur_R[layer] = R_full
            act_idx = np.flatnonzero(active[layer]).tolist()
            cond_s[layer] = [R_full]
            tasks_s.append(("lr", layer, len(act_idx), 0, act_idx))

        res_lr_s, nc_s = run_spawn_cv_jobs(cond_s, y_rep, n_img_ref, T_ref, tasks_s,
                                           method="logreg", C=LR_C_NOISY, n_splits=3,
                                           max_workers=6, cache_dir=ACT_DIR / "_work",
                                           cache_tag="dec_lr_%g" % s)
        nonconv_tot += nc_s
        print("  sigma %g logreg CV done (%.1fs)" % (s, _time.time() - t_start), flush=True)

        tasks_gs = [("g", layer, int(np.sum(active[layer])), 0, np.flatnonzero(active[layer]).tolist()) for layer in LAYERS_DEC]
        res_g_s, _ = run_spawn_cv_jobs(cond_s, y_rep, n_img_ref, T_ref, tasks_gs,
                                       method="gauss", n_splits=3,
                                       max_workers=6, cache_dir=ACT_DIR / "_work",
                                       cache_tag="dec_g_%g" % s, eps_v=1e-3)

        rngb = np.random.default_rng(12345)
        boot_idx = rngb.integers(0, n_img_ref, size=(N_BOOTSTRAP, n_img_ref))

        for layer in LAYERS_DEC:
            act = active[layer]
            nu = int(np.sum(act))
            Ta = torch.from_numpy(Tclean[layer][act].astype(np.float32))
            Vv = torch.from_numpy((Vclean[layer][act] + eps_v[layer]).astype(np.float32))
            pa_np = pref[layer][act]
            pa_t = torch.from_numpy(pa_np.astype(np.int64))
            sc_c, clf_c = clean_lr[layer]
            OH_t = torch.zeros_like(Ta)
            OH_t[torch.arange(Ta.shape[0]), pa_t] = 1.0
            base_line = Ta.mean(dim=1)
            log_L = torch.log(Ta + 1e-3)
            f_sum = (Ta + 1e-3).sum(dim=0)

            R_full = cur_R[layer]
            Ra_np = R_full[:, act]
            Ra_t = torch.from_numpy(Ra_np.astype(np.float32))

            p_lr_clean = clf_c.predict(sc_c.transform(Ra_np))
            p_wta = pa_t[torch.from_numpy(Ra_np).argmax(dim=1)].numpy()
            p_vote = torch.mm(torch.clamp(Ra_t - base_line[None, :], min=0.0), OH_t).argmax(dim=1).numpy()
            p_pois = (Ra_t @ log_L - f_sum[None, :]).argmax(dim=1).numpy()
            p_pois_nof = (Ra_t @ log_L).argmax(dim=1).numpy()
            p_g_clean = gauss_clean_predict(Ra_np, Ta.numpy(), Vv.numpy())

            per_im = {
                "net_logits": im_net,
                "lr_clean_fixed": per_image_acc(p_lr_clean, y_rep, n_img_ref, T_ref),
                "lr_noise_refit_cv": res_lr_s[("lr", layer, nu, 0)],
                "wta": per_image_acc(p_wta, y_rep, n_img_ref, T_ref),
                "pref_vote_centered": per_image_acc(p_vote, y_rep, n_img_ref, T_ref),
                "poisson_mle_full": per_image_acc(p_pois, y_rep, n_img_ref, T_ref),
                "poisson_no_f_term": per_image_acc(p_pois_nof, y_rep, n_img_ref, T_ref),
                "gauss_clean_mle": per_image_acc(p_g_clean, y_rep, n_img_ref, T_ref),
                "gauss_refit_cv_mle": res_g_s[("g", layer, nu, 0)],
            }
            bm_cache = {k: per_im[k][boot_idx].mean(axis=1) for k in METHOD_KEYS}
            bm_net = bm_cache["net_logits"]
            acc, acc_ci, diff_net = {}, {}, {}
            for k in METHOD_KEYS:
                arr = per_im[k]
                acc[k] = float(arr.mean())
                bm = bm_cache[k]
                acc_ci[k] = [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))]
                if k != "net_logits":
                    dd = bm - bm_net
                    diff_net[k] = [float((arr - im_net).mean()), float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))]
            by_layer[layer]["per_sigma"][f"{s:g}"] = {"acc": acc, "acc_ci95": acc_ci, "diff_vs_net_ci95": diff_net}

        del cur_R, cond_s, d, logits_s, Ra_np, Ra_t
        gc.collect()
        print("sigma %g fully done (%.1fs), nonconv so far: %d, pool net=%.3f refit_lr=%.3f" % (
            s, _time.time() - t_start, nonconv_tot,
            by_layer["pool"]["per_sigma"][f"{s:g}"]["acc"]["net_logits"],
            by_layer["pool"]["per_sigma"][f"{s:g}"]["acc"]["lr_noise_refit_cv"]), flush=True)

    res = {
        "layers": LAYERS_DEC, "sigmas": PIXEL_SIGMAS,
        "n_noisy_base_images": n_img_ref, "trials_per_image": T_ref,
        "split_discipline": {
            "templates_and_clean_lr_fit_on": "clean_train (140 images/class, zero image overlap with noisy evaluation images)",
            "noise_refit_method": "3-fold GroupKFold by base image on noisy trials at each sigma (weights and scaler learned only on training-fold images, using first 4 trials per training image for LogReg and first 10 trials per training image for Gaussian estimates to reduce redundant within-image repetitions; tested on ALL 30 trials of held-out fold images). Computed on spawn process pool with single-thread BLAS.",
            "metric": "single-trial 10-class accuracy; per-image mean accuracy averaged over 30 trials per image; 95% CIs via paired image-cluster bootstrap over base images",
        },
        "lr_params": {"clean_C": LR_C_CLEAN, "noise_C": LR_C_NOISY, "tol": LR_TOL, "max_iter": LR_MAX_ITER, "cv_folds": 3, "train_trials_per_image_logreg": 4, "train_trials_per_image_gauss": 10},
        "gauss_eps_v_note": "clean Gaussian MLE uses per-layer variance floor eps_v (in by_layer formula); noise-refit Gaussian MLE uses fold-estimated variances + 1e-3 additive floor",
        "formulas": {
            "pref_vote_centered": "argmax_c sum_i max(r_i - mean_s f_i(s), 0) * 1[pref_i == c] (baseline-subtracted preference-class vote; discrete labels have no geometric center-of-mass coordinate)",
            "poisson_mle_full": "argmax_s sum_i [r_i ln(f_i(s)+1e-3) - (f_i(s)+1e-3)] (complete independent Poisson log-likelihood up to class-independent constant)",
            "poisson_no_f_term": "argmax_s sum_i [r_i ln(f_i(s)+1e-3)] (literal last-line formula on course slide L4 p45 which omits exp(-sum_i f_i(s)) in argmax)",
            "gauss_clean_mle": "argmax_s sum_i [-0.5*(r_i - mu_{i,s})^2/v_{i,s} - 0.5*ln(v_{i,s})] with mu, v from clean_train",
            "gauss_refit_cv_mle": "same Gaussian MLE with mu, v estimated within each training fold of noisy data (3-fold GroupKFold by base image)",
        },
        "by_layer": by_layer,
        "n_nonconverged_fits_total": int(nonconv_tot),
    }
    save_json(ACT_DIR / "decoding_results.json", res)

    # ---------------- Figures ----------------
    plt = setup_matplotlib()
    from config import COLORS

    fig8, (axL, axR) = plt.subplots(1, 2, figsize=(12.8, 5.0))
    for ax, layer in [(axL, "pool"), (axR, "layer3")]:
        get = lambda key: [by_layer[layer]["per_sigma"][f"{s:g}"]["acc"][key] for s in PIXEL_SIGMAS]
        ci_lo = lambda key: [by_layer[layer]["per_sigma"][f"{s:g}"]["acc_ci95"][key][0] for s in PIXEL_SIGMAS]
        ci_hi = lambda key: [by_layer[layer]["per_sigma"][f"{s:g}"]["acc_ci95"][key][1] for s in PIXEL_SIGMAS]
        ax.plot(PIXEL_SIGMAS, get("net_logits"), "o-", color=COLORS["black"], lw=2.3, label="Network logits (fixed)")
        ax.plot(PIXEL_SIGMAS, get("lr_clean_fixed"), "s--", color=COLORS["blue"], lw=2, label="Clean-trained fixed LogReg probe")
        ax.fill_between(PIXEL_SIGMAS, ci_lo("lr_clean_fixed"), ci_hi("lr_clean_fixed"), color=COLORS["blue"], alpha=0.12)
        ax.plot(PIXEL_SIGMAS, get("lr_noise_refit_cv"), "^-", color=COLORS["green"], lw=2, label="Noise-refit LogReg probe (3-fold CV)")
        ax.fill_between(PIXEL_SIGMAS, ci_lo("lr_noise_refit_cv"), ci_hi("lr_noise_refit_cv"), color=COLORS["green"], alpha=0.12)
        ax.axhline(0.1, color="gray", ls=":", lw=1, label="chance (0.10)")
        ax.set_xscale("log"); ax.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS], fontsize=8.5)
        ax.set_ylim(0.0, 1.03); ax.set_xlabel("Input Gaussian pixel noise σ"); ax.set_ylabel("10-class single-trial accuracy")
        ax.set_title("%s features" % layer)
        ax.legend(fontsize=8.5, loc="lower left")
    fig8.suptitle("Fig 8. Fixed vs noise-adapted 10-class linear readouts (95% CI bands over base images)", y=1.02)
    fig8.tight_layout()
    save_fig(fig8, "fig08_probe_curves_pool_layer3.png")
    plt.close(fig8)

    mat_c = np.array([[by_layer[l]["per_sigma"][f"{s:g}"]["acc"]["lr_clean_fixed"] for s in PIXEL_SIGMAS] for l in LAYERS_DEC])
    mat_n = np.array([[by_layer[l]["per_sigma"][f"{s:g}"]["acc"]["lr_noise_refit_cv"] for s in PIXEL_SIGMAS] for l in LAYERS_DEC])
    fig9, axes9 = plt.subplots(1, 2, figsize=(14.5, 4.8), sharey=True)
    for ax, mat, ttl in [(axes9[0], mat_c, "A. Clean-trained fixed linear probe"),
                         (axes9[1], mat_n, "B. Noise-refit linear probe (3-fold CV)")]:
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(PIXEL_SIGMAS)), labels=[f"{s:g}" for s in PIXEL_SIGMAS], fontsize=9)
        ax.set_yticks(range(len(LAYERS_DEC)), labels=LAYERS_DEC, fontsize=10)
        ax.set_xlabel("Input noise σ"); ax.set_title(ttl)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                ax.text(j, i, "%.2f" % val, ha="center", va="center", fontsize=8.5,
                        color="white" if (val < 0.55 or val > 0.85) else "black")
        ax.grid(False)
        fig9.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="10-class accuracy")
    fig9.suptitle("Fig 9. 10-class linear decodability by layer and noise level (disjoint base images)", y=1.02)
    fig9.tight_layout()
    save_fig(fig9, "fig09_probe_heatmaps.png")
    plt.close(fig9)

    fig10, (axL, axR) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    dec_series = [
        ("wta", "WTA (best unit's pref class)", COLORS["orange"], "o-"),
        ("pref_vote_centered", "Centered preference vote", COLORS["purple"], "v-"),
        ("poisson_mle_full", "Poisson MLE (with -f term)", COLORS["skyblue"], "s--"),
        ("gauss_clean_mle", "Gaussian MLE (clean templates)", COLORS["blue"], "^-"),
        ("gauss_refit_cv_mle", "Gaussian MLE (noise-refit, CV)", COLORS["green"], "s-"),
        ("lr_noise_refit_cv", "LogReg linear probe (noise-refit, CV)", COLORS["vermillion"], "D-"),
    ]
    for ax, layer in [(axL, "pool"), (axR, "layer3")]:
        ax.plot(PIXEL_SIGMAS, [by_layer[layer]["per_sigma"][f"{s:g}"]["acc"]["net_logits"] for s in PIXEL_SIGMAS],
                "-", color=COLORS["black"], lw=2.5, label="Network logits (reference)")
        for key, lab, col, fmt in dec_series:
            vals = [by_layer[layer]["per_sigma"][f"{s:g}"]["acc"][key] for s in PIXEL_SIGMAS]
            ax.plot(PIXEL_SIGMAS, vals, fmt, color=col, lw=1.7, ms=4.5, label=lab)
        ax.axhline(0.1, color="gray", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS], fontsize=8.5)
        ax.set_ylim(0.05, 1.02); ax.set_xlabel("Input noise σ"); ax.set_ylabel("10-class single-trial accuracy")
        ax.set_title("%s decoders" % layer)
        ax.legend(fontsize=7.5, loc="lower left")
    fig10.suptitle("Fig 10. Template decoders and cross-validated linear probes vs input noise", y=1.02)
    fig10.tight_layout()
    save_fig(fig10, "fig10_template_decoders.png")
    plt.close(fig10)

    print("Decoding analysis complete. nonconv =", nonconv_tot, flush=True)
    for s in ["0.05", "0.1"]:
        for layer in ["pool", "layer3"]:
            a = by_layer[layer]["per_sigma"][s]["acc"]
            print(f"  {layer} s={s}: net={a['net_logits']:.3f} clean_lr={a['lr_clean_fixed']:.3f} refit_lr={a['lr_noise_refit_cv']:.3f} pois={a['poisson_mle_full']:.3f}", flush=True)


if __name__ == "__main__":
    main()
