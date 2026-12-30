# -*- coding: utf-8 -*-
"""M9 Continuous rotation angle stimulus: tuning curves, Gaussian MLE & circular COM,
Fisher information and Cramer-Rao bound (CRB).

Design discipline:
  * 20 independent base images (disjoint from clean/noisy/rob sets). For each base image k,
    stimulus is its rotation to angle theta (36 angles, 0..350 deg step 10), T=30 noisy trials.
  * Per-(image, angle) trials split into fit half (t even, 15 trials) for tuning curve fitting and
    test half (t odd, 15 trials) for decoder evaluation -> no trial overlap between fit and test.
  * Uniform fixed Gaussian pre-blur applied before rotation on all angles (reduces angle-dependent
    bilinear interpolation blur confound). boundary uses reflection padding.
  * Fourier basis (M=3 harmonics) fits mu_i(theta) smoothly with periodic boundary and analytic
    derivative mu'_i(theta). Homoscedastic diagonal Gaussian likelihood pairs MLE decoder with
    Fisher I_F(theta) = sum_i (mu'_i)^2 / v_i and CRB(theta) = 1 / I_F(theta).
  * Angle errors are wrapped to [-180, 180). MSE = Bias^2 + Variance identity asserted.
  * Pilot criterion: pass if on pool or layer3 (active units) at sigma=0.05 at least 30%
    of image-unit pairs have held-out tuning R^2 > 0.3 and median amplitude/trial-SD ratio >= 1.0.
"""
import json
import math

import numpy as np

from config import ACT_DIR, MIN_MEAN_ACTIVE
from data_utils import load_dataset, load_meta, to_aligned
from stats_utils import (save_fig, setup_matplotlib, save_json)

M_HARM = 3
WRAP_PERIOD = 360.0


def wrap_deg(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % WRAP_PERIOD - 180.0


def fourier_design(theta_rad):
    cols = [np.ones_like(theta_rad)]
    for m in range(1, M_HARM + 1):
        cols.append(np.cos(m * theta_rad))
        cols.append(np.sin(m * theta_rad))
    return np.stack(cols, axis=-1)


def fourier_deriv_design(theta_rad):
    cols = [np.zeros_like(theta_rad)]
    for m in range(1, M_HARM + 1):
        cols.append(-m * np.sin(m * theta_rad))
        cols.append(m * np.cos(m * theta_rad))
    return np.stack(cols, axis=-1)


def circular_mle(R_flat, mu_dense, v_vec):
    """Diagonal homoscedastic Gaussian MLE over fine grid. mu_dense: (n_theta_grid, U), v_vec: (U,)."""
    W = mu_dense / v_vec[None, :]
    bias_term = 0.5 * np.sum(mu_dense * mu_dense / v_vec[None, :], axis=1)
    scores = R_flat @ W.T - bias_term[None, :]
    return scores.argmax(axis=1)


def circular_com(R_flat, theta_pref_rad, baseline_vec):
    rb = np.maximum(R_flat - baseline_vec[None, :], 0.0)
    vx = (rb * np.cos(theta_pref_rad)[None, :]).sum(axis=1)
    vy = (rb * np.sin(theta_pref_rad)[None, :]).sum(axis=1)
    ang = np.rad2deg(np.arctan2(vy, vx)) % 360.0
    return ang


RESIDUAL_DRAWS = 1000
RESIDUAL_SEED = 77301


def stabilize_variance(v):
    """Apply the same within-image variance floor to observations and simulations."""
    pos = v > 1e-12
    avg = np.where(pos, v, 0).sum(axis=-1, keepdims=True) / np.maximum(pos.sum(axis=-1, keepdims=True), 1)
    return np.maximum(v, 1e-6 * np.maximum(avg, 1e-8))


def residual_reference(design, n_fit, n_test, variance, active, draws=RESIDUAL_DRAWS):
    """Parametric null for the median of per-image normalized residuals.

    With a correct Fourier mean, H projects fit noise onto rank p. In that
    subspace the test-minus-fit noise variance is v*(1/n_test + 1/n_fit);
    in the orthogonal complement it is v/n_test. The pooled sample variance
    is independent of both means under the Gaussian model. Simulate these
    sufficient statistics directly, including estimation and flooring of v.
    """
    n_angles = len(design)
    rank = np.linalg.matrix_rank(design)
    df = n_angles * (n_fit - 1)
    rng = np.random.default_rng(RESIDUAL_SEED)
    medians = []
    for start in range(0, draws, 32):
        size = (min(32, draws - start), *variance.shape)
        v_hat = stabilize_variance(variance * rng.chisquare(df, size) / df)
        rss = (1 / n_test + 1 / n_fit) * rng.chisquare(rank, size)
        if rank < n_angles:
            rss += rng.chisquare(n_angles - rank, size) / n_test
        norm = (rss / n_angles) * (variance / v_hat)
        medians.extend(np.median(norm[..., active].mean(axis=-1), axis=-1))
    return {
        "rank": int(rank),
        "known_variance_mean": (1 / n_test + rank / (n_angles * n_fit)),
        "simulated_median": float(np.median(medians)),
        "draws": draws,
        "seed": RESIDUAL_SEED,
    }


def run_full_experiment(arr, angles_deg, active_mask):
    """arr: (K, A, T, U) for one layer. Returns per-image and aggregate results + curves for rep image."""
    K, A, T, U = arr.shape
    fit_h = arr[:, :, 0::2, :]
    test_h = arr[:, :, 1::2, :]
    T_test = test_h.shape[2]

    mu_fit = fit_h.mean(axis=2)                    # (K, A, U)
    var_fit = fit_h.var(axis=2, ddof=1).mean(axis=1)  # mean variance over angles per (k, u): (K, U)
    mu_test_mean = test_h.mean(axis=2)             # (K, A, U)

    th_rad = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    Phi = fourier_design(th_rad)                   # (A, P)
    pinv = np.linalg.pinv(Phi)                     # (P, A)
    coefs = np.einsum("pa,kau->kpu", pinv, mu_fit)  # (K, P, U)
    mu_pred_fitcurve = np.einsum("ap,kpu->kau", Phi, coefs)

    # Held-out R^2 of Fourier fit on test-half means
    ss_res = np.sum((mu_test_mean - mu_pred_fitcurve) ** 2, axis=1)
    ss_tot = np.sum((mu_test_mean - mu_test_mean.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2_heldout = 1.0 - ss_res / np.maximum(ss_tot, 1e-20)

    th_dense_deg = np.linspace(0.0, 359.5, 720)
    th_dense_rad = np.deg2rad(th_dense_deg)
    Phi_d = fourier_design(th_dense_rad)
    DPhi_d = fourier_deriv_design(th_dense_rad)
    mu_dense = np.einsum("dp,kpu->kdu", Phi_d, coefs)              # (K, 720, U)
    mu_prime_rad = np.einsum("dp,kpu->kdu", DPhi_d, coefs)         # d mu / d theta(rad)

    # Variance floor to avoid division by near-zero variance
    v_vec = stabilize_variance(var_fit)

    amp = mu_dense.max(axis=1) - mu_dense.min(axis=1)  # (K, U)
    tuning_snr = amp / np.sqrt(v_vec)

    # Fisher info on dense grid and on condition grid, homoscedastic model (per rad^2 -> per deg^2)
    conv_rad2_to_deg2 = (math.pi / 180.0) ** 2
    I_F_dense_deg = np.sum((mu_prime_rad[:, :, active_mask] ** 2) / v_vec[:, None, active_mask], axis=2) * conv_rad2_to_deg2  # (K, 720)

    # Condition-grid Fisher info and CRB for angle-resolved comparison
    DPhi_cond = fourier_deriv_design(th_rad)
    mu_prime_cond = np.einsum("ap,kpu->kau", DPhi_cond, coefs)
    I_F_cond_deg = np.sum((mu_prime_cond[:, :, active_mask] ** 2) / v_vec[:, None, active_mask], axis=2) * conv_rad2_to_deg2   # (K, A)
    crb_cond_deg2 = 1.0 / np.maximum(I_F_cond_deg, 1e-12)

    # Preferred angles and baselines from fitted curves
    pref_idx = mu_dense.argmax(axis=1)
    theta_pref_deg = th_dense_deg[pref_idx]           # (K, U)
    theta_pref_rad = np.deg2rad(theta_pref_deg)
    base_vec = mu_dense.min(axis=1)                   # (K, U)

    th_cond_grid = np.asarray(angles_deg, dtype=np.float64)
    theta_true_mat = np.repeat(th_cond_grid[:, None], T_test, axis=1)  # (A, T_test)

    mse_mle = np.zeros((K, A))
    mse_com = np.zeros((K, A))
    bias2_mle = np.zeros((K, A))
    var_mle = np.zeros((K, A))
    # Decorrelated test responses: shuffle trials per unit within each angle condition on test half
    # test_h[k] has shape (A, T_test, U): trial axis is axis=1.
    R_sh = 4
    mse_mle_shuf_rep = np.zeros((R_sh, K, A))
    abs_err_shuf_all = np.zeros((R_sh, K))
    frac60_shuf_all = np.zeros((R_sh, K))
    mse_sim_ind = np.zeros((K, A))
    abs_err_mle_arr = np.zeros(K)
    frac60_mle_arr = np.zeros(K)
    abs_err_sim_all = np.zeros(K)
    frac60_sim_all = np.zeros(K)
    N_SIM = 30
    theta_true_sim_mat = np.repeat(th_cond_grid[:, None], N_SIM, axis=1)
    rng_sim = np.random.default_rng(77000)
    reference = residual_reference(Phi, fit_h.shape[2], T_test, v_vec, active_mask)
    model_resid_norm = np.zeros(K)

    for k in range(K):
        act_k = active_mask
        mu_d_k = mu_dense[k][:, act_k]
        v_k = v_vec[k, act_k]
        R_test_k = test_h[k][:, :, act_k].reshape(-1, act_k.sum())  # (A*T_test, n_act)

        # MLE orig
        idx_mle = circular_mle(R_test_k, mu_d_k, v_k)
        theta_hat_mle = th_dense_deg[idx_mle].reshape(A, T_test)
        e_mle = wrap_deg(theta_hat_mle - theta_true_mat)
        mse_mle[k] = (e_mle ** 2).mean(axis=1)
        bias2_mle[k] = (e_mle.mean(axis=1)) ** 2
        var_mle[k] = e_mle.var(axis=1, ddof=0)
        # Identity MSE = Bias^2 + Var (tolerance 0.5% relative)
        assert np.all(np.abs(mse_mle[k] - (bias2_mle[k] + var_mle[k])) <= 0.01 * np.maximum(mse_mle[k], 1.0))
        abs_err_mle_arr[k] = np.median(np.abs(e_mle))
        frac60_mle_arr[k] = np.mean(np.abs(e_mle) > 60.0)

        # COM orig
        rb = np.maximum(test_h[k][:, :, act_k] - base_vec[k, act_k][None, None, :], 0.0)
        tp = theta_pref_rad[k, act_k]
        vx = (rb * np.cos(tp)[None, None, :]).sum(axis=2)
        vy = (rb * np.sin(tp)[None, None, :]).sum(axis=2)
        theta_hat_com = np.rad2deg(np.arctan2(vy, vx)) % 360.0
        e_com = wrap_deg(theta_hat_com - theta_true_mat)
        mse_com[k] = (e_com ** 2).mean(axis=1)

        # MLE on decorrelated test trials (independent trial permutation per unit within each angle condition)
        for r in range(R_sh):
            rng_sh = np.random.default_rng(88000 + 1000 * k + r)
            perm_t = np.argsort(rng_sh.random(test_h[k].shape), axis=1)
            test_sh = np.take_along_axis(test_h[k], perm_t, axis=1)
            R_sh_flat = test_sh[:, :, act_k].reshape(-1, act_k.sum())
            idx_sh = circular_mle(R_sh_flat, mu_d_k, v_k)
            th_sh = th_dense_deg[idx_sh].reshape(A, T_test)
            e_sh = wrap_deg(th_sh - theta_true_mat)
            mse_mle_shuf_rep[r, k] = (e_sh ** 2).mean(axis=1)
            abs_err_shuf_all[r, k] = np.median(np.abs(e_sh))
            frac60_shuf_all[r, k] = np.mean(np.abs(e_sh) > 60.0)

        # Synthetic independent homoscedastic Gaussian benchmark around fitted tuning curve means
        mu_cond_k = mu_pred_fitcurve[k][:, act_k]
        R_sim = mu_cond_k[:, None, :] + np.sqrt(v_k)[None, None, :] * rng_sim.standard_normal((A, N_SIM, int(act_k.sum())))
        R_sim_flat = R_sim.reshape(-1, int(act_k.sum()))
        idx_sim = circular_mle(R_sim_flat, mu_d_k, v_k)
        th_sim = th_dense_deg[idx_sim].reshape(A, N_SIM)
        e_sim = wrap_deg(th_sim - theta_true_sim_mat)
        mse_sim_ind[k] = (e_sim ** 2).mean(axis=1)
        abs_err_sim_all[k] = np.median(np.abs(e_sim))
        frac60_sim_all[k] = np.mean(np.abs(e_sim) > 60.0)

        mr = (mu_test_mean[k][:, act_k] - mu_pred_fitcurve[k][:, act_k]) ** 2 / v_k[None, :]
        model_resid_norm[k] = float(np.mean(mr))

    mse_mle_sh_mean = mse_mle_shuf_rep.mean(axis=0)  # (K, A)

    mean_mse_mle = mse_mle.mean(axis=1)               # (K,) deg^2
    mean_mse_com = mse_com.mean(axis=1)
    mean_mse_sh = mse_mle_sh_mean.mean(axis=1)
    mean_mse_sim = mse_sim_ind.mean(axis=1)
    mean_crb = crb_cond_deg2.mean(axis=1)             # (K,) deg^2 (average pointwise bound)

    return {
        "r2_heldout": r2_heldout, "tuning_snr": tuning_snr,
        "mse_mle_curve": mse_mle, "mse_com_curve": mse_com, "crb_curve_deg2": crb_cond_deg2,
        "mse_mle_shuf_curve": mse_mle_sh_mean, "mse_sim_ind_curve": mse_sim_ind,
        "I_F_dense_deg": I_F_dense_deg, "th_dense_deg": th_dense_deg,
        "mean_mse_mle": mean_mse_mle, "mean_mse_com": mean_mse_com, "mean_mse_sh": mean_mse_sh,
        "mean_mse_sim": mean_mse_sim, "mean_crb": mean_crb,
        "median_abs_err_mle": abs_err_mle_arr,
        "frac_err_gt_60_mle": frac60_mle_arr,
        "median_abs_err_sim": abs_err_sim_all, "frac_err_gt_60_sim": frac60_sim_all,
        "median_abs_err_shuf": abs_err_shuf_all.mean(axis=0), "frac_err_gt_60_shuf": frac60_shuf_all.mean(axis=0),
        "model_resid_norm": model_resid_norm, "residual_reference": reference,
    }


def main():
    plt = setup_matplotlib()
    from config import COLORS

    meta = load_meta()
    angles = np.asarray(meta["rotation_angles_deg"], dtype=np.float64)
    K = len(meta["splits"]["rot"])
    A = len(angles)

    datasets = {}
    for ds_key, info in meta["datasets"].items():
        if info.get("noise_type") == "rotation_gauss":
            datasets[float(info["sigma"])] = load_dataset(meta, ds_key)[0]

    gate_results = {}
    full_by_sigma_layer = {}
    gate_pass_any = False

    for s in sorted(datasets.keys()):
        d = datasets[s]
        for layer_key in ["pool", "layer3"]:
            arr3d, _ = to_aligned(d, layer_key, id_key="stim_idx")  # (K*A, T, U)
            T = int(meta["datasets"][[k for k, v in meta["datasets"].items() if abs(v.get("sigma", -1) - s) < 1e-9 and v.get("noise_type") == "rotation_gauss"][0]]["trials"])
            arr4 = arr3d.reshape(K, A, T, -1)
            act = arr4.mean(axis=(0, 1, 2)) > MIN_MEAN_ACTIVE
            r = run_full_experiment(arr4, angles, act)
            r2_act = r["r2_heldout"][:, act].ravel()
            snr_act = r["tuning_snr"][:, act].ravel()
            frac_r2_03 = float(np.mean(r2_act > 0.3))
            med_snr = float(np.median(snr_act))
            gate_ok = bool(frac_r2_03 >= 0.3 and med_snr >= 1.0)
            if abs(s - 0.05) < 1e-9:
                gate_results[layer_key] = {
                    "n_active_units": int(act.sum()),
                    "median_heldout_R2": float(np.median(r2_act)),
                    "n_image_unit_pairs": int(r2_act.size),
                    "n_pairs_above_threshold": int(np.count_nonzero(r2_act > 0.3)),
                    "frac_image_unit_pairs_heldout_R2_gt_0.3": frac_r2_03,
                    "median_tuning_snr_amp_over_sd": med_snr,
                    "gate_pass": gate_ok,
                    "gate_rule": "frac(image-unit pairs with held-out R^2 > 0.3) >= 0.30 AND median(tuning amplitude / trial SD) >= 1.0",
                }
                gate_pass_any = gate_pass_any or gate_ok

            mean_mle = r["mean_mse_mle"]
            mean_com = r["mean_mse_com"]
            mean_sh = r["mean_mse_sh"]
            mean_crb = r["mean_crb"]
            full_by_sigma_layer[(s, layer_key)] = {
                "json": {
                    "mean_rmse_mle_deg": float(np.sqrt(mean_mle).mean()),
                    "median_rmse_mle_deg": float(np.median(np.sqrt(mean_mle))),
                    "median_rmse_com_deg": float(np.median(np.sqrt(mean_com))),
                    "median_rmse_mle_shuffled_deg": float(np.median(np.sqrt(mean_sh))),
                    "median_rmse_sim_indep_gauss_deg": float(np.median(np.sqrt(r["mean_mse_sim"]))),
                    "median_rmse_crb_equiv_deg": float(np.median(np.sqrt(mean_crb))),
                    "median_ratio_mse_to_crb": float(np.median(mean_mle / np.maximum(mean_crb, 1e-12))),
                    "median_ratio_mse_shuf_to_crb": float(np.median(mean_sh / np.maximum(mean_crb, 1e-12))),
                    "median_ratio_mse_sim_to_crb": float(np.median(r["mean_mse_sim"] / np.maximum(mean_crb, 1e-12))),
                    "q25_ratio_mse_to_crb": float(np.quantile(mean_mle / np.maximum(mean_crb, 1e-12), 0.25)),
                    "q75_ratio_mse_to_crb": float(np.quantile(mean_mle / np.maximum(mean_crb, 1e-12), 0.75)),
                    "median_rmse_ratio_mle_shuf_over_orig": float(np.median(np.sqrt(mean_sh) / np.maximum(np.sqrt(mean_mle), 1e-12))),
                    "median_abs_ang_err_mle_deg": float(np.median(r["median_abs_err_mle"])),
                    "median_abs_ang_err_shuf_deg": float(np.median(r["median_abs_err_shuf"])),
                    "median_abs_ang_err_sim_deg": float(np.median(r["median_abs_err_sim"])),
                    "median_frac_err_gt_60deg_mle": float(np.median(r["frac_err_gt_60_mle"])),
                    "median_frac_err_gt_60deg_shuf": float(np.median(r["frac_err_gt_60_shuf"])),
                    "median_frac_err_gt_60deg_sim": float(np.median(r["frac_err_gt_60_sim"])),
                    "model_resid_norm_median": float(np.median(r["model_resid_norm"])),
                    "residual_reference": r["residual_reference"],
                    "residual_ratio": float(np.median(r["model_resid_norm"]) / r["residual_reference"]["simulated_median"]),
                    "per_image_rmse_mle_deg": np.sqrt(mean_mle).tolist(),
                    "per_image_rmse_com_deg": np.sqrt(mean_com).tolist(),
                    "per_image_rmse_shuf_deg": np.sqrt(mean_sh).tolist(),
                    "per_image_rmse_sim_ind_deg": np.sqrt(r["mean_mse_sim"]).tolist(),
                    "per_image_crb_rmse_equiv_deg": np.sqrt(mean_crb).tolist(),
                    "model_assumptions": "Independent homoscedastic diagonal Gaussian per unit with Fourier(M=3) tuning means fitted on even trials; Fisher I_F(theta)=sum (mu')^2/v; MLE maximizes -0.5*sum (r-mu)^2/v over 0.5-degree grid; COM uses baseline-subtracted circular vector mean of preferred angles; CRB assumes unbiased estimators and independent noise (correlations can shift real MSE relative to this reference).",
                },
                "r": r, "act": act,
            }

    res = {
        "stimuli": "Base image rotated by angle theta in [0,360) deg (20 independent base images disjoint from main splits; 36 angles, T=30 trials per angle)",
        "preprocessing": "Uniform Gaussian pre-blur sigma=0.8 px before rotation (grid_sample bilinear, reflection padding) to reduce angle-dependent interpolation blur",
        "split_protocol": "Trials 0,2,...,28 for tuning fit; trials 1,3,...,29 for decoder test evaluation",
        "pilot_gate_sigma_005": gate_results,
        "pilot_gate_pass": bool(gate_pass_any),
        "interpretation_caveat": "CRB is a lower bound on variance of UNBIASED estimators under independent Gaussian noise. Decorrelated (shuffled test) MSE included to show how cross-unit noise correlation affects achievable error relative to independent-noise bound.",
        "results_by_sigma": {f"{s:g}": {lk: v["json"] for (ss, lk), v in full_by_sigma_layer.items() if abs(ss - s) < 1e-9} for s in sorted(datasets.keys())},
    }
    save_json(ACT_DIR / "rotation_results.json", res)

    # ---------------- Figure (show sigma=0.05 primary; pool main + layer3 summary) ----------------
    show_s = 0.05 if 0.05 in datasets else sorted(datasets.keys())[0]
    pk = full_by_sigma_layer[(show_s, "pool")]
    r = pk["r"]
    act = pk["act"]
    angles_arr = np.asarray(angles)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6))
    # Panel A: example tuning curves on representative image k=0 for 3 pool units with distinct preferred angles
    rep_k = 0
    u_act_indices = np.flatnonzero(act)
    # pick 3 units with preferred angles closest to 0, 120, 240 deg
    th_d = r["th_dense_deg"]
    # Replot empirical test-fit points directly from data for clarity: use layer3/pool aligned test/fit means
    # We can recompute fitted curve quickly for display from stored coefs? Recompute minimal Fourier fit for rep_k:
    d05 = datasets[show_s]
    arr3d, _ = to_aligned(d05, "pool", id_key="stim_idx")
    T_all = arr3d.shape[1]
    arr4 = arr3d.reshape(K, A, T_all, -1)
    fit_h = arr4[:, :, 0::2, :]
    mu_fit_rep = fit_h[rep_k].mean(axis=1)  # (A, U)
    th_rad = np.deg2rad(angles_arr)
    Phi = fourier_design(th_rad)
    coefs_rep = np.linalg.pinv(Phi) @ mu_fit_rep  # (P, U)
    th_dense = r["th_dense_deg"]
    mu_dense_rep = fourier_design(np.deg2rad(th_dense)) @ coefs_rep  # (720, U)
    pref_angles_u = th_dense[mu_dense_rep.argmax(axis=0)]
    # Deterministic display selection: among units with SNR >= median active SNR, pick highest-SNR unit then
    # greedily maximize minimum circular angular separation from already selected peaks (3 distinct peaks).
    snr_u = r["tuning_snr"][rep_k]
    snr_med = float(np.median(snr_u[u_act_indices]))
    cand_u = [int(u) for u in u_act_indices if snr_u[u] >= snr_med]
    cand_u.sort(key=lambda u: (-snr_u[u], u))
    first_u = cand_u[0]
    picked_u = [first_u]
    picked_pk = [float(th_dense[mu_dense_rep[:, first_u].argmax()])]
    while len(picked_u) < 3 and len(picked_u) < len(cand_u):
        best_u, best_d = None, -1.0
        for u_c in cand_u:
            if u_c in picked_u:
                continue
            pk_c = float(th_dense[mu_dense_rep[:, u_c].argmax()])
            dmin = min(min(abs(pk_c - p0), 360.0 - abs(pk_c - p0)) for p0 in picked_pk)
            if dmin > best_d + 1e-9:
                best_d, best_u = dmin, u_c
        if best_u is None:
            break
        picked_u.append(best_u)
        picked_pk.append(float(th_dense[mu_dense_rep[:, best_u].argmax()]))
    top3 = np.asarray(picked_u, dtype=np.int64)

    axA = axes[0, 0]
    cols_u = [COLORS["teal"], COLORS["persimmon"], COLORS["slate"]]
    for u_pick, col_u in zip(top3, cols_u):
        axA.plot(angles_arr, mu_fit_rep[:, u_pick], "o", ms=4, alpha=0.7, color=col_u)
        axA.plot(th_dense, mu_dense_rep[:, u_pick], "-", lw=2, color=col_u,
                 label="unit #%d (peak %.0f°)" % (u_pick, th_dense[mu_dense_rep[:, u_pick].argmax()]))
    axA.set_xlim(0, 360); axA.set_xticks(range(0, 361, 60))
    axA.set_xlabel("Rotation angle θ (degrees)"); axA.set_ylabel("Mean activation (fit-half)")
    axA.set_title("A. Example continuous tuning curves (pool, base image 1, σ=%g)" % show_s)
    axA.legend(fontsize=8.5)

    # Panel B: Fisher info curve median across 20 images on pool
    axB = axes[0, 1]
    IF_all = np.array([full_by_sigma_layer[(show_s, "pool")]["r"]["I_F_dense_deg"][k] for k in range(K)])  # (K, 720)
    med_if = np.median(IF_all, axis=0)
    q1_if = np.quantile(IF_all, 0.25, axis=0)
    q3_if = np.quantile(IF_all, 0.75, axis=0)
    axB.fill_between(th_d, q1_if, q3_if, color=COLORS["blue"], alpha=0.18, label="IQR across 20 base images")
    axB.plot(th_d, med_if, color=COLORS["blue"], lw=2.2, label="Median population Fisher info")
    axB.set_xlim(0, 360); axB.set_xticks(range(0, 361, 60))
    axB.set_xlabel("Rotation angle θ (degrees)")
    axB.set_ylabel("Fisher information I_F(θ) [deg^-2]")
    axB.set_title("B. Local Fisher information of population (pool)")
    axB.legend(fontsize=8.5)

    # Panel C: angle-resolved RMSE vs CRB RMSE averaged over 20 base images
    axC = axes[1, 0]
    r_pool = full_by_sigma_layer[(show_s, "pool")]["r"]
    mse_mle_all = np.mean(r_pool["mse_mle_curve"], axis=0)
    mse_com_all = np.mean(r_pool["mse_com_curve"], axis=0)
    mse_sh_all = np.mean(r_pool["mse_mle_shuf_curve"], axis=0)
    mse_sim_all = np.mean(r_pool["mse_sim_ind_curve"], axis=0)
    crb_curve_all = np.mean(r_pool["crb_curve_deg2"], axis=0)
    axC.plot(angles_arr, np.sqrt(mse_mle_all), "o-", color=COLORS["blue"], lw=1.8, ms=3, label="Gaussian MLE (original)")
    axC.plot(angles_arr, np.sqrt(mse_sh_all), "^-", color=COLORS["vermillion"], lw=1.6, ms=3, label="Gaussian MLE (trial-shuffled)")
    axC.plot(angles_arr, np.sqrt(mse_com_all), "s-", color=COLORS["green"], lw=1.6, ms=3, label="Circular COM (original)")
    axC.plot(angles_arr, np.sqrt(mse_sim_all), "d-", color=COLORS["purple"], lw=1.4, ms=2.5, label="MLE on indep. Gaussian sim")
    axC.plot(angles_arr, np.sqrt(crb_curve_all), "k--", lw=2.2, label="CRB RMSE sqrt(1/I_F(θ))")
    axC.set_xlim(0, 360); axC.set_xticks(range(0, 361, 60))
    axC.set_ylim(0, 135)
    axC.set_xlabel("Rotation angle θ (degrees)"); axC.set_ylabel("Angle estimation RMSE [degrees]")
    axC.set_title("C. RMSE by angle: real data vs independent-noise benchmarks")
    axC.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.95)

    # Panel D: summary across 20 images of per-image overall RMSE and CRB equivalent
    axD = axes[1, 1]
    jj = full_by_sigma_layer[(show_s, "pool")]["json"]
    data_box = [jj["per_image_rmse_mle_deg"], jj["per_image_rmse_com_deg"],
                jj["per_image_rmse_shuf_deg"], jj["per_image_rmse_sim_ind_deg"],
                jj["per_image_crb_rmse_equiv_deg"]]
    labels_d = ["MLE\norig", "COM\norig", "MLE trial-\nshuffled", "MLE indep.\nGauss sim", "CRB equiv.\nRMSE"]
    box_cols = ["#cfe6e5", "#e8d5cf", "#cfe6e5", "#dcd8e8", "#e6e6e6"]
    bp = axD.boxplot(data_box, tick_labels=labels_d, patch_artist=True, showfliers=False,
                     boxprops=dict(facecolor="#e6e6e6"), medianprops=dict(color=COLORS["vermillion"], lw=2))
    for patch, bc in zip(bp["boxes"], box_cols):
        patch.set_facecolor(bc)
    for i_d, arr_d in enumerate(data_box):
        axD.scatter(np.full(len(arr_d), i_d + 1) + np.linspace(-0.12, 0.12, len(arr_d)), arr_d, s=16, color="#333333", alpha=0.55, zorder=3)
    axD.set_ylabel("Per-image overall angle RMSE [degrees]")
    axD.set_title("D. Decoding accuracy vs CRB across 20 base images (σ=%g, pool)" % show_s)
    axD.grid(axis="x", visible=False)

    fig.suptitle("Fig 18. Continuous rotation-angle encoding/decoding and Fisher / Cramér–Rao analysis (pool)", y=1.0)
    fig.tight_layout()
    save_fig(fig, "fig18_continuous_tuning_fisher_crb.png")
    plt.close(fig)

    print("Rotation analysis done. Pilot gate:", gate_results)
    print("Pool summary s=%g:" % show_s, {k: round(jj[k], 3) for k in ["median_rmse_mle_deg", "median_rmse_com_deg", "median_rmse_mle_shuffled_deg", "median_rmse_crb_equiv_deg", "median_ratio_mse_to_crb"]})


if __name__ == "__main__":
    main()
