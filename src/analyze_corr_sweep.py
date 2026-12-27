# -*- coding: utf-8 -*-
"""M7 Controlled noise-correlation strength sweep vs cross-validated decoding accuracy.

Main experiment (replaces invalid log-det class-bits curve):
  * Signal anchors: each base image's mean response vector mu_i over trials at sigma=0.1
    (preserves exact image-specific signal strength and mean shift).
  * Empirical noise covariance Sigma_real from within-image trial residuals over ALL base images;
    diagonal D = diag(diag(Sigma_real)) matches each unit's marginal trial variance exactly.
  * Interpolated covariance Sigma(rho) = (1 - rho) * D + rho * Sigma_real (+ tiny numerical ridge),
    strictly positive definite on [0, 1]. rho = 0 is independent noise with matched variances;
    rho = 1 is Gaussian noise with exact empirical covariance.
  * Simulated responses r(i,t) = mu_i + L(rho) z(i,t) use COMMON standard-normal draws z across
    all rho (common random numbers). A decoder is trained and tested on simulated responses via
    GroupKFold by base image. Real original and real trial-shuffled responses serve as anchor points.

Appendix: Gaussian log-det channel bound converted properly to bits (/ln 2) with D diagonal and
shared unit subsets, plotted with H(S) = log2(10) ceiling reference line and explicit label.
"""
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import ACT_DIR, CORR_CV_FOLDS, MIN_MEAN_ACTIVE
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned, trial_shuffle
from spawn_cv import run_spawn_cv_jobs
from stats_utils import (paired_t_ci, save_fig, setup_matplotlib, save_json)

RHO_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]
N_GRID = [4, 8, 16, 32, 64]
N_DRAWS = 4

def main():
    plt = setup_matplotlib()
    from config import COLORS

    meta = load_meta()
    d1, info1 = load_dataset(meta, "pix_s010")
    T = int(info1["trials"])
    yimg = aligned_labels(d1)
    n_img = len(yimg)
    y_rep = np.repeat(yimg, T)
    groups_arr = np.repeat(np.arange(n_img), T)

    rng = np.random.default_rng(20261228)
    layer_results = {}
    plot_payload = {}

    for layer in ["layer3", "pool"]:
        arr = to_aligned(d1, layer)[0]
        keep = arr.mean(axis=(0, 1)) > MIN_MEAN_ACTIVE
        sub = arr[:, :, keep]
        U = sub.shape[2]
        mu_img = sub.mean(axis=1)  # (n_img, U)
        resid = sub - mu_img[:, None, :]
        S_real = np.einsum("itj,itk->jk", resid, resid) / float(n_img * (T - 1))
        D = np.diag(np.diag(S_real))
        mean_var = float(np.mean(np.diag(S_real)))
        ridge = 1e-6 * max(mean_var, 1e-8)

        import torch as _torch
        g_z = _torch.Generator(device="cpu").manual_seed(1234567)
        Z_t = _torch.randn((n_img, T, U), generator=g_z, dtype=_torch.float32)
        mu_t = _torch.from_numpy(np.ascontiguousarray(mu_img, dtype=np.float32))

        cond_arrays = {}
        for rho in RHO_VALUES:
            cov = (1.0 - rho) * D + rho * S_real + ridge * np.eye(U)
            L = np.linalg.cholesky(cov).astype(np.float32)
            L_t = _torch.from_numpy(np.ascontiguousarray(L.T))
            eps_t = _torch.mm(Z_t.reshape(n_img * T, U), L_t).reshape(n_img, T, U)
            sim_t = mu_t[:, None, :] + eps_t
            cond_arrays["rho_%g" % rho] = [sim_t.reshape(n_img * T, U).numpy()]

        # Real data anchors (flatten aligned sub)
        X_real = sub.reshape(-1, U)
        cond_arrays["real"] = [X_real]
        cond_arrays["shuf_real"] = []
        # Real trial-shuffle anchor: average per-image correctness over R_shuf real permutations via multiple shuffled matrices
        # Represent 'shuf_real' by evaluating on 4 real permutations and averaging their per-image accuracies (handled below as separate cond keys)
        for r_i in range(2):
            arr_sh = trial_shuffle(sub, seed=3100 + r_i)
            cond_arrays["shuf_real"].append(arr_sh.reshape(-1, U))

        spawn_conds = {k: v for k, v in cond_arrays.items() if k != ''}
        # Keep only rho/real/shuf_real keys
        spawn_conds = {k: v for k, v in cond_arrays.items() if (k.startswith('rho_') or k in ('real', 'shuf_real'))}
        tasks = []
        for N in N_GRID:
            if N > U:
                continue
            for draw_i in range(N_DRAWS):
                u = rng.choice(np.arange(U), size=N, replace=False)
                for ck in spawn_conds:
                    tasks.append(('sim', ck, N, draw_i, u))
        collected, nonconv_sum = run_spawn_cv_jobs(
            spawn_conds, y_rep, n_img, T, tasks, method='logreg', C=0.1, n_splits=CORR_CV_FOLDS,
            max_workers=6, cache_dir=ACT_DIR / '_work', cache_tag='corr_%s' % layer)

        Ns_used = [N for N in N_GRID if N <= U]
        rho_curves = {}
        for rho in RHO_VALUES:
            ck = "rho_%g" % rho
            curve_m, ci_lo, ci_hi = [], [], []
            for N in Ns_used:
                arr_im = np.array([collected[('sim', ck, N, d)] for d in range(N_DRAWS)])  # (D, n_img)
                mean_per_im = arr_im.mean(axis=0)
                m, lo, hi = paired_t_ci(mean_per_im)
                curve_m.append(m); ci_lo.append(lo); ci_hi.append(hi)
            rho_curves["%g" % rho] = {"mean": curve_m, "ci95_lo": ci_lo, "ci95_hi": ci_hi}

        real_m, real_lo, real_hi, sh_m, sh_lo, sh_hi = [], [], [], [], [], []
        for N in Ns_used:
            mo = np.mean([collected[('sim', "real", N, d)] for d in range(N_DRAWS)], axis=0)
            m_o, lo_o, hi_o = paired_t_ci(mo)
            real_m.append(m_o); real_lo.append(lo_o); real_hi.append(hi_o)
            # shuffle anchor averaged over 2 real permutations (inside spawn_cv) and N_DRAWS subsets
            ms_list = [collected[('sim', "shuf_real", N, d)] for d in range(N_DRAWS)]
            ms = np.mean(ms_list, axis=0)
            m_s, lo_s, hi_s = paired_t_ci(ms)
            sh_m.append(m_s); sh_lo.append(lo_s); sh_hi.append(hi_s)

        layer_results[layer] = {
            "n_units_used": U, "rho_values": RHO_VALUES, "N": Ns_used,
            "rho_cv_acc": rho_curves,
            "real_anchor": {"mean": real_m, "ci95_lo": real_lo, "ci95_hi": real_hi},
            "shuf_anchor": {"mean": sh_m, "ci95_lo": sh_lo, "ci95_hi": sh_hi},
            "ridge_added_to_cov": ridge,
            "n_nonconverged_folds": nonconv_sum,
            "cv_folds": CORR_CV_FOLDS,
            "method_note": "Moment-matched Gaussian noise simulation around each base image's trial mean (preserves image-specific signal); decoders trained/tested via %d-fold GroupKFold by base image (C=0.1 LogReg, first 4 trials per training image for fitting, all 30 test trials per held-out image). Real and real-shuffled (2 permutations) anchors evaluated on identical CV folds and the same 4 random unit draws per N." % CORR_CV_FOLDS,
        }

        # ---------------- Appendix: Gaussian log-det bound in true bits ----------------
        f_cls = np.stack([sub[yimg == c].mean(axis=(0, 1)) for c in range(10)], axis=1)  # (U, 10)
        fc = f_cls - f_cls.mean(axis=1, keepdims=True)
        Ssig = fc @ fc.T / 9.0
        c_vals = [0.0, 0.01, 0.1, 0.3, 0.8]
        N_b_grid = [N for N in [1, 2, 4, 8, 16, 32, 64, 128] if N <= U]
        rng_b = np.random.default_rng(77)
        draws_b = {N: [rng_b.choice(U, N, replace=False) for _ in range(20)] for N in N_b_grid}
        curves_b = {}
        for c in c_vals:
            cov_eta = D + c * Ssig
            eig_min = float(np.min(np.linalg.eigvalsh(cov_eta)))
            vals_out = []
            for N in N_b_grid:
                v_list = []
                for idx in draws_b[N]:
                    Tt = Ssig[np.ix_(idx, idx)] + cov_eta[np.ix_(idx, idx)]
                    cc = cov_eta[np.ix_(idx, idx)]
                    s1, l1 = np.linalg.slogdet(Tt)
                    s2, l2 = np.linalg.slogdet(cc)
                    if s1 > 0 and s2 > 0:
                        v_list.append(0.5 * (l1 - l2) / math.log(2.0))
                vals_out.append(float(np.mean(v_list)) if v_list else None)
            curves_b["c=%g" % c] = {"values_bits": vals_out, "cov_eta_min_eig": eig_min}
        vals_real = []
        for N in N_b_grid:
            v_list = []
            for idx in draws_b[N]:
                Tt = Ssig[np.ix_(idx, idx)] + S_real[np.ix_(idx, idx)]
                cc = S_real[np.ix_(idx, idx)]
                s1, l1 = np.linalg.slogdet(Tt)
                s2, l2 = np.linalg.slogdet(cc)
                if s1 > 0 and s2 > 0:
                    v_list.append(0.5 * (l1 - l2) / math.log(2.0))
            vals_real.append(float(np.mean(v_list)) if v_list else None)
        curves_b["real"] = {"values_bits": vals_real}
        layer_results[layer]["appendix_gaussian_bound_bits"] = {
            "N": N_b_grid, "H_S_bits": math.log2(10), "curves": curves_b,
            "warning": "Continuous Gaussian channel upper bound (0.5*log2 det ratio). Values above log2(10)=3.32 bits exceed the maximum possible mutual information of 10 equiprobable classes and are non-binding/vacuous upper bounds, NOT class MI.",
        }
        plot_payload[layer] = (Ns_used, rho_curves, real_m, real_lo, real_hi, sh_m, sh_lo, sh_hi, layer_results[layer]["appendix_gaussian_bound_bits"])

    out = {
        "main_method": "Controlled noise-correlation interpolation Sigma(rho)=(1-rho)D + rho*Sigma_real (+ridge) evaluated by cross-validated 10-class LogReg accuracy on moment-matched simulated responses, with real and real-shuffle anchors",
        "layers": layer_results,
    }
    save_json(ACT_DIR / "corr_sweep_results.json", out)

    # ---------------- Main Figure ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
    rho_cols = {0.0: "#BFDEDC", 0.25: "#8ECBC8", 0.5: "#5AA8A5", 0.75: "#358F8C", 1.0: "#1F6E6C"}
    rho_lw = {0.0: 1.6, 0.25: 1.6, 0.5: 1.6, 0.75: 1.8, 1.0: 2.3}
    for ax, layer in zip(axes, ["layer3", "pool"]):
        Ns_used, rho_curves, real_m, real_lo, real_hi, sh_m, sh_lo, sh_hi, _ = plot_payload[layer]
        for rho in RHO_VALUES:
            c = rho_curves["%g" % rho]
            ax.plot(Ns_used, c["mean"], "--" if rho == 1.0 else "-", marker="o", ms=3.5, color=rho_cols[rho], lw=rho_lw[rho], label="Simulated ρ=%g" % rho)
        ax.errorbar(Ns_used, real_m, yerr=[np.array(real_m) - np.array(real_lo), np.array(real_hi) - np.array(real_m)],
                    fmt="*", color=COLORS["persimmon"], ms=12, lw=1.5, capsize=4, label="Real data (empirical trials)")
        ax.errorbar(Ns_used, sh_m, yerr=[np.array(sh_m) - np.array(sh_lo), np.array(sh_hi) - np.array(sh_m)],
                    fmt="s--", color=COLORS["black"], mfc="white", ms=6, lw=1.5, capsize=4, label="Real trial-shuffled data")
        ax.set_xlabel("Population size N (random active units)")
        ax.set_ylabel("10-class single-trial CV accuracy")
        ax.set_ylim(0.0, 1.12)
        ax.set_xticks(Ns_used)
        ax.set_title("%s (CV 10-class decoding)" % layer)
        ax.legend(fontsize=8, loc="upper left", ncol=1)
    fig.suptitle("Fig 15. Controlled noise-correlation strength vs population decoding accuracy", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig15_corr_strength_cv_acc.png")
    plt.close(fig)

    # ---------------- Appendix Figure (Gaussian bound in bits, ceiling line) ----------------
    figA, axesA = plt.subplots(1, 2, figsize=(12.8, 5.2))
    for ax, layer in zip(axesA, ["layer3", "pool"]):
        binfo = plot_payload[layer][-1]
        Ns_b = binfo["N"]
        bcols = {"c=0": "#8FA3A2", "c=0.01": "#6BA7A5", "c=0.1": "#1F6E6C", "c=0.3": "#D89A8B", "c=0.8": "#B8563F"}
        for ck, obj in binfo["curves"].items():
            vals = obj["values_bits"]
            if ck == "real":
                ax.plot(Ns_b, vals, "s-", color="#222222", lw=2.5, label="real empirical cov")
            else:
                ax.plot(Ns_b, vals, "o-", ms=3.5, lw=1.6, color=bcols[ck], label=ck)
        ax.axhline(binfo["H_S_bits"], color=COLORS["vermillion"], ls="--", lw=2, label="H(S) = log2(10) = 3.32 bits ceiling")
        ax.set_xlabel("Population size N")
        ax.set_ylabel("Gaussian channel MI bound [bits]")
        ax.set_title("%s (values above dashed line are vacuous bounds)" % layer)
        ax.legend(fontsize=7.5, loc="upper left")
    figA.suptitle("Appendix A1. Gaussian log-det formula (converted to true bits with matched mean-variance diagonal)", y=1.02)
    figA.tight_layout()
    save_fig(figA, "figA1_gaussian_bound_bits.png")
    plt.close(figA)

    print("Corr sweep done.")
    for layer in ["layer3", "pool"]:
        L = layer_results[layer]
        print(" ", layer, "rho=0 acc:", [round(x, 3) for x in L["rho_cv_acc"]["0"]["mean"]])
        print(" ", layer, "rho=1 acc:", [round(x, 3) for x in L["rho_cv_acc"]["1"]["mean"]], "real:", [round(x, 3) for x in L["real_anchor"]["mean"]])


if __name__ == "__main__":
    main()
