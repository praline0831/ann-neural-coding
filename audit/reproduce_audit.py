# -*- coding: utf-8 -*-
"""
Read-only reproduction script for the 2026-12-25 project audit (baseline commit f101d9b).

Reads baseline code from audit/baseline_src/ and baseline reference JSONs from
audit/baseline_data_ref/ (exact f101d9b snapshots). Reads baseline .npz activation
files (clean.npz, noisy.npz, noisy_s001.npz and optional extra sigmas) from activations/.
Computes missing sigma passes in memory only
(never writes to activations/, meta.json, or figures/). Writes all audit measurements
to audit/audit_results.json so every audited number is traceable and re-runnable.

Usage (from repo root):
  PYTHONIOENCODING=utf-8 python audit/reproduce_audit.py
"""
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
import torch
import torchvision
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = Path(__file__).resolve().parent
BASELINE_REF = AUDIT_DIR / "baseline_data_ref"
sys.path.insert(0, str(AUDIT_DIR / "baseline_src"))

from extract_activations import (  # noqa: E402
    CONV_LAYERS, MEAN, STD, Recorder, balanced_indices, build_model, run_pass,
    sample_unit_indices,
)
from analyze_basics import align_trials  # noqa: E402
from analyze_decoding import decode_all  # noqa: E402
from analyze_info import mi_words, quantile_word_ids  # noqa: E402
from analyze_noise import noise_corr_matrix, signal_corr_matrix  # noqa: E402
from analyze_sdt import (  # noqa: E402
    SIGMA_FILES, SIGMAS, image_ids, image_labels, net_pair_pc, threshold_sigma,
    unit_roc,
)

LN2 = math.log(2.0)
LAYERS = ["relu", "layer1", "layer2", "layer3", "pool"]


def mi_mm_fast(ids, labels, n_classes, n_patterns, clip=True):
    """Fast exact equivalent of analyze_info.mi_words using sparse nonzero counts.

    Uses H = log2(n) - sum_i c_i log2(c_i) / n on occupied bins only.
    """
    ids = np.asarray(ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    key = labels * n_patterns + ids
    u, cnt = np.unique(key, return_counts=True)
    cls = u // n_patterns
    cnt_f = cnt.astype(np.float64)
    clog = cnt_f * np.log2(cnt_f)
    nc = np.bincount(cls, weights=cnt_f, minlength=n_classes)
    sc = np.bincount(cls, weights=clog, minlength=n_classes)
    kc = np.bincount(cls, minlength=n_classes)
    n_total = float(cnt_f.sum())

    # Total entropy H(ids) via marginal counts
    tu, tcnt = np.unique(ids, return_counts=True)
    tc_f = tcnt.astype(np.float64)
    H_r = math.log2(n_total) - float((tc_f * np.log2(tc_f)).sum()) / n_total
    if len(tu) > 1:
        H_r += (len(tu) - 1) / (2.0 * n_total * LN2)

    H_per_c = np.log2(np.maximum(nc, 1.0)) - np.divide(sc, np.maximum(nc, 1.0))
    H_per_c = H_per_c + np.where(kc > 1, (kc - 1) / (2.0 * np.maximum(nc, 1.0) * LN2), 0.0)
    valid = nc > 0
    H_rs = float(np.sum((nc[valid] / n_total) * H_per_c[valid]))
    val = H_r - H_rs
    return float(max(val, 0.0)) if clip else float(val)


def corr_or_nan(x, y):
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def nc_pairwise_mean(arr):
    """Per-image correlation averaged over images where both units have trial sd > 1e-8."""
    n_img, T, U = arr.shape
    num = np.zeros((U, U))
    den = np.zeros((U, U))
    for i in range(n_img):
        X = arr[i] - arr[i].mean(axis=0, keepdims=True)
        sd = X.std(axis=0, ddof=1)
        ok = sd > 1e-8
        Z = np.zeros_like(X)
        Z[:, ok] = X[:, ok] / sd[ok]
        C = (Z.T @ Z) / (T - 1)
        num += C * np.outer(ok, ok)
        den += np.outer(ok, ok)
    nc = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return nc, den / n_img


def fit_lr(X, y, C=1.0):
    sc = StandardScaler().fit(X)
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always", ConvergenceWarning)
        with threadpool_limits(limits=4):
            clf = LogisticRegression(C=C, max_iter=300, tol=1e-3).fit(sc.transform(X), y)
    nonconv = sum(issubclass(w.category, ConvergenceWarning) for w in wlist)
    return sc, clf, nonconv


def gaussian_diag_loglik_pred(R, T_mean, V_var):
    """Full Gaussian diagonal log-likelihood argmax. T_mean, V_var: (n_units, n_classes)."""
    preds = []
    const = 0.5 * np.log(V_var).sum(axis=0)
    for b0 in range(0, len(R), 500):
        rb = R[b0:b0 + 500][:, None, :]
        ll = -0.5 * ((rb - T_mean.T[None, :, :]) ** 2 / V_var.T[None, :, :]).sum(axis=-1) - const[None, :]
        preds.append(ll.argmax(axis=1))
    return np.concatenate(preds)


def poisson_mle_full_pred(R, T_mean, eps=1e-3):
    """Poisson log-likelihood up to class-independent term: sum_i (r_i log f_i - f_i)."""
    f = T_mean + eps
    return (R @ np.log(f) - f.sum(axis=0)[None, :]).argmax(axis=1)


def run_fig11_mi_audit(d1, d001, noise_json):
    """Fig 11 paired MI + label-permutation null + delete-a-group jackknife CIs.

    Uses its own local RNG seeds so standalone execution and full main() runs are identical.
    CI uses leave-out subsamples of unique images WITHOUT replacement (jackknife), avoiding
    the resampling-with-replacement bias that bootstrap induces on nonlinear entropy estimators.
    """
    fig11_res = {}
    rng = np.random.default_rng(20261225)
    N_DRAWS, R_SHUF, P_NULL, G_JK = 16, 3, 5, 10
    tcrit = float(scipy_stats.t.ppf(0.975, G_JK - 1))

    for name in ["layer3", "pool"]:
        arr = align_trials(d1, name)
        n_img, T, U = arr.shape
        X = arr.reshape(-1, U)
        yimg = image_labels(d1)
        y_rep = np.repeat(yimg, T)
        img_rep = np.repeat(np.arange(n_img), T)
        active = np.flatnonzero(X.mean(0) > 1e-4)
        medians = np.median(X, axis=0)
        sh_list = []
        for r in range(R_SHUF):
            perm = np.random.default_rng(1000 + r).random(arr.shape).argsort(axis=1)
            sh_list.append(np.take_along_axis(arr, perm, axis=1).reshape(-1, U))
        label_perms = [np.repeat(rng.permutation(yimg), T) for _ in range(P_NULL)]

        layer_out = {}
        for N in [1, 2, 4, 8, 12, 16]:
            patterns = 2 ** N
            W_o, W_s = [], []
            for d in range(N_DRAWS):
                u = rng.choice(active, size=N, replace=False)
                W_o.append((X[:, u] > medians[u]).astype(np.int64) @ (1 << np.arange(N, dtype=np.int64)))
                W_s.append([(XS[:, u] > medians[u]).astype(np.int64) @ (1 << np.arange(N, dtype=np.int64))
                            for XS in sh_list])

            def stats_on_rows(row_mask):
                rows = np.flatnonzero(row_mask)
                raw_l, bc_l, io_c_l, is_c_l, no_l, ns_l = [], [], [], [], [], []
                for d in range(N_DRAWS):
                    wo = W_o[d][rows]
                    ws_rows = [ws[rows] for ws in W_s[d]]
                    io_u = mi_mm_fast(wo, y_rep[rows], 10, patterns, clip=False)
                    ws_u = float(np.mean([mi_mm_fast(w, y_rep[rows], 10, patterns, clip=False) for w in ws_rows]))
                    no = float(np.mean([mi_mm_fast(wo, yp[rows], 10, patterns, clip=False) for yp in label_perms]))
                    ns = float(np.mean([mi_mm_fast(w, yp[rows], 10, patterns, clip=False)
                                        for w in ws_rows for yp in label_perms]))
                    raw_l.append(ws_u - io_u)
                    bc_l.append((ws_u - ns) - (io_u - no))
                    io_c_l.append(mi_mm_fast(wo, y_rep[rows], 10, patterns, clip=True))
                    is_c_l.append(np.mean([mi_mm_fast(w, y_rep[rows], 10, patterns, clip=True) for w in ws_rows]))
                    no_l.append(no)
                    ns_l.append(ns)
                return {
                    "raw": float(np.mean(raw_l)), "bc": float(np.mean(bc_l)),
                    "io_c": float(np.mean(io_c_l)), "is_c": float(np.mean(is_c_l)),
                    "no": float(np.mean(no_l)), "ns": float(np.mean(ns_l)),
                }

            full_st = stats_on_rows(np.ones(len(y_rep), dtype=bool))
            jk_raw, jk_bc = [], []
            for g in range(G_JK):
                st_g = stats_on_rows((img_rep % G_JK) != g)
                jk_raw.append(st_g["raw"])
                jk_bc.append(st_g["bc"])
            jk_raw, jk_bc = np.array(jk_raw), np.array(jk_bc)
            se_raw = math.sqrt((G_JK - 1) / G_JK * np.sum((jk_raw - jk_raw.mean()) ** 2))
            se_bc = math.sqrt((G_JK - 1) / G_JK * np.sum((jk_bc - jk_bc.mean()) ** 2))

            layer_out[str(N)] = {
                "i_orig_clip_mean": full_st["io_c"],
                "i_shuf_clip_mean": full_st["is_c"],
                "json_unpaired_orig": noise_json["fig11"][name]["orig_s01"]["mi_mean"][[1, 2, 4, 8, 12, 16].index(N)],
                "json_unpaired_shuf": noise_json["fig11"][name]["shuf_s01"]["mi_mean"][[1, 2, 4, 8, 12, 16].index(N)],
                "paired_raw_delta": full_st["raw"],
                "paired_raw_delta_jackknife_se": float(se_raw),
                "paired_raw_delta_ci95": [full_st["raw"] - tcrit * se_raw, full_st["raw"] + tcrit * se_raw],
                "label_null_orig_mean_unclipped": full_st["no"],
                "label_null_shuf_mean_unclipped": full_st["ns"],
                "bias_corrected_delta": full_st["bc"],
                "bias_corrected_delta_jackknife_se": float(se_bc),
                "bias_corrected_delta_ci95": [full_st["bc"] - tcrit * se_bc, full_st["bc"] + tcrit * se_bc],
            }

        arr0 = align_trials(d001, name)
        X0 = arr0.reshape(-1, U)
        med0 = np.median(X0, axis=0)
        ref_mm = {}
        for N in [8, 16]:
            wrongs, rights = [], []
            for _ in range(20):
                u = rng.choice(active, size=N, replace=False)
                wrongs.append(mi_mm_fast((X0[:, u] > medians[u]).astype(np.int64) @ (1 << np.arange(N)), y_rep, 10, 2 ** N, True))
                rights.append(mi_mm_fast((X0[:, u] > med0[u]).astype(np.int64) @ (1 << np.arange(N)), y_rep, 10, 2 ** N, True))
            ref_mm[str(N)] = {"with_s01_median": float(np.mean(wrongs)), "with_own_median": float(np.mean(rights))}
        layer_out["s001_ref_median_mismatch"] = ref_mm
        fig11_res[name] = layer_out

    method_note = (
        "Delete-a-group jackknife over G=10 disjoint image blocks (leave-one-out subsamples of 900 unique images "
        "without replacement), SE = sqrt((G-1)/G * sum((theta_g - mean)^2)), CI = full-sample point estimate +/- "
        "t_{0.975,9}*SE. Bias-corrected delta uses unclipped Miller-Madow MI for signal and label-permutation null "
        "(avoids rectification bias at zero). Point estimates average 16 random unit subsets (orig and shuf evaluated "
        "on identical subsets), 3 shuffle replicates, and 5 image-level label permutations for the null."
    )
    return fig11_res, method_note


def run_cv_shuffle_audit(d1):
    """CV 10-class logistic decoding on orig vs trial-shuffled activations with paired image t-intervals."""
    cv_shuf = {}
    for name in ["layer3", "pool"]:
        arr = align_trials(d1, name)
        X = arr.reshape(-1, arr.shape[2])
        yimg = image_labels(d1)
        y_rep = np.repeat(yimg, arr.shape[1])
        groups = np.repeat(np.arange(len(yimg)), arr.shape[1])
        n_images_tot = len(yimg)
        active = np.flatnonzero(X.mean(0) > 1e-4)
        Xs_list = []
        for r in range(2):
            perm = np.random.default_rng(2000 + r).random(arr.shape).argsort(axis=1)
            Xs_list.append(np.take_along_axis(arr, perm, axis=1).reshape(-1, arr.shape[2]))
        rng_cv = np.random.default_rng(77)
        cv_shuf[name] = {}

        for N in [8, 16, 32, 64]:
            acc_o_draws, acc_s_draws = [], []
            per_im_o_all, per_im_s_all = [], []
            nonconv = 0
            for draw in range(8):
                u = rng_cv.choice(active, size=N, replace=False)
                Xo = X[:, u]
                corr_o_trial = np.zeros(len(y_rep), dtype=bool)
                corr_s_trial = np.zeros(len(y_rep), dtype=float)
                for tr_idx, te_idx in GroupKFold(n_splits=3).split(Xo, y_rep, groups):
                    sc, clf, nc1 = fit_lr(Xo[tr_idx], y_rep[tr_idx], C=1.0)
                    nonconv += nc1
                    corr_o_trial[te_idx] = clf.predict(sc.transform(Xo[te_idx])) == y_rep[te_idx]
                    s_correct_reps = []
                    for XS in Xs_list:
                        with warnings.catch_warnings(record=True) as w2:
                            warnings.simplefilter("always", ConvergenceWarning)
                            with threadpool_limits(limits=4):
                                clf_s = LogisticRegression(C=1.0, max_iter=300, tol=1e-3).fit(
                                    sc.transform(XS[tr_idx][:, u]), y_rep[tr_idx])
                        nonconv += sum(issubclass(w.category, ConvergenceWarning) for w in w2)
                        s_correct_reps.append(clf_s.predict(sc.transform(XS[te_idx][:, u])) == y_rep[te_idx])
                    corr_s_trial[te_idx] = np.mean(s_correct_reps, axis=0)
                cnt_im = np.bincount(groups, minlength=n_images_tot).astype(float)
                per_im_o = np.bincount(groups, weights=corr_o_trial.astype(float), minlength=n_images_tot) / cnt_im
                per_im_s = np.bincount(groups, weights=corr_s_trial, minlength=n_images_tot) / cnt_im
                per_im_o_all.append(per_im_o)
                per_im_s_all.append(per_im_s)
                acc_o_draws.append(float(per_im_o.mean()))
                acc_s_draws.append(float(per_im_s.mean()))

            d_img = np.mean(per_im_s_all, axis=0) - np.mean(per_im_o_all, axis=0)
            mean_d = float(np.mean(d_img))
            se_d = float(np.std(d_img, ddof=1) / math.sqrt(len(d_img)))
            tcrit_i = float(scipy_stats.t.ppf(0.975, len(d_img) - 1))
            cv_shuf[name][str(N)] = {
                "orig_acc": float(np.mean(acc_o_draws)), "shuf_acc": float(np.mean(acc_s_draws)),
                "diff": mean_d,
                "diff_per_image_paired_se": se_d,
                "diff_per_image_paired_ci95": [mean_d - tcrit_i * se_d, mean_d + tcrit_i * se_d],
                "ci_note": "Paired t-interval over 1000 base images of (per-image shuf acc - per-image orig acc) on out-of-fold predictions, averaged over 8 unit draws and 2 shuffle replicates; captures generalization to new base images",
                "n_nonconverged_fits": nonconv,
                "cv_folds": 3, "shuffle_replicates": 2, "unit_draws": 8, "lr_tol": 1e-3,
            }
    return cv_shuf


def main():
    t_start = time.time()
    act = ROOT / "activations"
    clean = np.load(act / "clean.npz")
    d1 = np.load(act / "noisy.npz")
    d001 = np.load(act / "noisy_s001.npz")
    res_json = json.loads((BASELINE_REF / "results.json").read_text(encoding="utf-8"))
    sdt_json = json.loads((BASELINE_REF / "sdt_results.json").read_text(encoding="utf-8"))
    noise_json = json.loads((BASELINE_REF / "noise_results.json").read_text(encoding="utf-8"))
    cs_json = json.loads((BASELINE_REF / "corr_sweep_results.json").read_text(encoding="utf-8"))
    y_clean = clean["labels"]

    # Self-test: sparse implementation matches repo mi_words to machine precision.
    rng_test = np.random.default_rng(0)
    for _ in range(8):
        ids_t = rng_test.integers(0, 4096, size=20000)
        lab_t = rng_test.integers(0, 10, size=20000)
        a = mi_words(ids_t, lab_t, 10, 4096)
        b = mi_mm_fast(ids_t, lab_t, 10, 4096, clip=True)
        assert abs(a - b) < 1e-10, (a, b)

    out = {
        "baseline_commit": "f101d9b17b593bc872d9d6c6be4a016ee8049c41",
        "environment": {"torch": torch.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }

    # ------------------------------------------------------------------
    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [1/9] Overlap, Fano/CV2, Fig 8 quantile binning ...", flush=True)
    ci_set = set(np.unique(clean["image_idx"]).tolist())
    ni_sorted = image_ids(d1)
    non_overlap_img = np.array([i not in ci_set for i in ni_sorted])
    overlap_n = int((~non_overlap_img).sum())
    out["overlap"] = {
        "n_clean_images": len(ci_set), "n_noisy_images": len(ni_sorted),
        "overlap_images": overlap_n, "overlap_frac_of_noisy": overlap_n / len(ni_sorted),
        "non_overlap_noisy_images": int(non_overlap_img.sum()),
    }

    fano_cv = {}
    for name in LAYERS:
        def fano_stats(a):
            m = a.mean(axis=1)
            v = a.var(axis=1, ddof=1)
            um = m.mean(axis=0)
            uv = v.mean(axis=0)
            good = um > 1e-6
            return float(np.median(uv[good] / um[good])), float(np.median(uv[good] / (um[good] ** 2)))

        ff1, cv1 = fano_stats(align_trials(d1, name))
        ff0, cv0 = fano_stats(align_trials(d001, name))
        assert abs(ff1 - res_json[name]["fano_median"]) < 1e-12
        fano_cv[name] = {
            "ff_s01_median": ff1, "ff_s001_median": ff0,
            "ff_ratio_s01_over_s001": ff1 / ff0,
            "cv2_s01_median": cv1, "cv2_s001_median": cv0,
            "clean_zero_fraction_mean": float((clean[name] == 0).mean()),
        }
    out["fano_cv"] = fano_cv

    qb = {}
    rng_q = np.random.default_rng(0)
    for name in LAYERS:
        A = clean[name]
        active = np.flatnonzero(A.mean(0) > 1e-4)
        orig_mis, fixed_mis = [], []
        n_edge_zero, n_lt4 = 0, 0
        for u in active:
            x = A[:, u]
            q_edges = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
            if np.any(q_edges == 0):
                n_edge_zero += 1
            if len(q_edges) < 3:
                n_lt4 += 1
            orig_mis.append(mi_words(quantile_word_ids(x, 4), y_clean, 10, 16))
            if (x == 0).mean() >= 0.2:
                pos = x[x > 0]
                pe = np.unique(np.quantile(pos, [1 / 3, 2 / 3])) if len(pos) > 10 else np.array([0.0])
                ids = np.where(x == 0, 0, 1 + np.searchsorted(pe, x, side="left"))
                npat = len(pe) + 2
            else:
                pe = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
                ids = np.searchsorted(pe, x, side="left")
                npat = len(pe) + 1
            fixed_mis.append(mi_words(ids, y_clean, 10, npat))
        us = rng_q.choice(active, size=min(100, len(active)), replace=False)
        null_plugin = []
        for _ in range(5):
            ysh = rng_q.permutation(y_clean)
            for u in us:
                x = A[:, u]
                edges = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
                ids = np.searchsorted(edges, x, side="right")
                tot = np.bincount(ids, minlength=16)
                p = tot / tot.sum()
                hr = -(p[p > 0] * np.log2(p[p > 0])).sum()
                hrs = 0.0
                for c in range(10):
                    bc = np.bincount(ids[ysh == c], minlength=16)
                    pc = bc / bc.sum()
                    hrs += 0.1 * (-(pc[pc > 0] * np.log2(pc[pc > 0])).sum())
                null_plugin.append(float(hr - hrs))
        qb[name] = {
            "n_active": len(active), "n_edge_zero": n_edge_zero,
            "frac_edge_zero": n_edge_zero / len(active), "n_lt4_edges": n_lt4,
            "mi_median_orig": float(np.median(orig_mis)),
            "mi_median_zero_bin": float(np.median(fixed_mis)),
            "mi_max_orig": float(np.max(orig_mis)),
            "mi_max_zero_bin": float(np.max(fixed_mis)),
            "label_shuffle_unclipped_plugin_mean": float(np.mean(null_plugin)),
            "theoretical_null_plugin_approx": float(27 / (2 * 2000 * LN2)),
        }
    out["fig8_quantile_binning"] = qb

    # ------------------------------------------------------------------
    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [2/9] Fig 10 noise correlation normalization and spatial distance ...", flush=True)
    nc_res = {}
    for name in ["layer2", "layer3", "pool"]:
        arr = align_trials(d1, name)
        keep = (arr.mean(axis=(0, 1)) > 1e-4) & (np.median(arr.std(axis=1), axis=0) > 1e-5)
        idx = np.flatnonzero(keep)
        sub = arr[:, :, idx]
        nc_old, frac_col = noise_corr_matrix(sub)
        nc_new, frac_pw = nc_pairwise_mean(sub)
        T = np.stack([clean[name][y_clean == c].mean(0) for c in range(10)], axis=1)[idx]
        sc, _ = signal_corr_matrix(T)
        iu = np.triu_indices(len(idx), k=1)
        okp = frac_pw[iu] > 0.5
        a, b = iu[0][okp], iu[1][okp]
        d = {}
        for tag, M in [("repo_acc_over_nimg", nc_old), ("pairwise_valid_images", nc_new)]:
            xs, ys = sc[a, b], M[a, b]
            d[tag] = {
                "mean_abs_nc": float(np.mean(np.abs(ys))),
                "median_nc": float(np.median(ys)),
                "corr_sc_nc": float(np.corrcoef(xs, ys)[0, 1]),
            }
        d["frac_units_with_frac_lt_099"] = float((frac_col < 0.99).mean())
        if name == "layer3":
            ui = np.array(json.loads((BASELINE_REF / "meta.json").read_text(encoding="utf-8"))["unit_idx"]["layer3"])[idx]
            hh, ww = (ui % 64) // 8, ui % 8
            dhw = np.maximum(np.abs(hh[a] - hh[b]), np.abs(ww[a] - ww[b])).astype(float)
            xs, ys = sc[a, b], nc_new[a, b]
            d["spatial_bins"] = []
            for lo, hi, lab in [(0, 0, "d=0"), (1, 1, "d=1"), (2, 3, "d=2..3"), (4, 10, "d>=4")]:
                m = (dhw >= lo) & (dhw <= hi)
                d["spatial_bins"].append({
                    "label": lab, "n_pairs": int(m.sum()),
                    "mean_sc": float(xs[m].mean()),
                    "mean_nc": float(ys[m].mean()),
                    "mean_abs_nc": float(np.abs(ys[m]).mean()),
                    "corr_sc_nc_within_bin": corr_or_nan(xs[m], ys[m]),
                })
            A_mat = np.column_stack([np.ones_like(dhw), dhw])
            rx = xs - A_mat @ np.linalg.lstsq(A_mat, xs, rcond=None)[0]
            ry = ys - A_mat @ np.linalg.lstsq(A_mat, ys, rcond=None)[0]
            d["overall_corr_sc_nc_pairwise"] = float(np.corrcoef(xs, ys)[0, 1])
            d["partial_corr_sc_nc_given_dhw"] = float(np.corrcoef(rx, ry)[0, 1])
            same_c = (ui[a] // 64) == (ui[b] // 64)
            m_far_same = same_c & (dhw >= 4)
            d["same_channel_far_d_ge_4"] = {
                "n_pairs": int(m_far_same.sum()),
                "mean_sc": float(xs[m_far_same].mean()),
                "mean_nc": float(ys[m_far_same].mean()),
                "mean_abs_nc": float(np.abs(ys[m_far_same]).mean()),
                "corr_sc_nc": corr_or_nan(xs[m_far_same], ys[m_far_same]),
            }
        nc_res[name] = d
    out["fig10_noise_corr"] = nc_res

    # ------------------------------------------------------------------
    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [3/9] Fig 11 MI bias / label-null / paired shuffle ...", flush=True)
    out["fig11_mi_audit"], out["fig11_ci_method"] = run_fig11_mi_audit(d1, d001, noise_json)

    print(f"[elapsed {time.time() - t_start:.1f}s] [3b/9] CV logistic decoding orig vs trial-shuffle ...", flush=True)
    out["cv_logreg_shuffle_audit"] = run_cv_shuffle_audit(d1)

    # ------------------------------------------------------------------
    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [4/9] Exact CPU forward passes for all 8 sigmas (in memory) ...", flush=True)
    torch.set_num_threads(8)  # 8 threads keep memory-GEMM deterministic and low-contention
    model = build_model()
    unit_idx, _ = sample_unit_indices(model)
    rec = Recorder(model, unit_idx)
    dataset = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=False, download=False,
                                           transform=torchvision.transforms.ToTensor())
    norm = torchvision.transforms.Normalize(MEAN, STD)
    noisy_idx = balanced_indices(np.asarray(dataset.targets), 100, np.random.default_rng(77))
    passes = {}
    npz_exact = {}
    for s in SIGMAS:
        d = run_pass(model, rec, dataset, noisy_idx, norm, sigma=s, trials=20, seed=7)
        passes[s] = d
        p = act / SIGMA_FILES[s]
        if p.exists():
            ref = np.load(p)
            npz_exact[str(s)] = {
                "layer3_bit_exact": bool(np.array_equal(d["layer3"], ref["layer3"])),
                "pool_bit_exact": bool(np.array_equal(d["pool"], ref["pool"])),
                "logits_allclose_atol_1e_5": bool(np.allclose(d["logits"], ref["logits"], atol=1e-5)),
            }
        assert abs(float((d["logits"].argmax(1) == d["labels"]).mean()) - sdt_json["net_acc10"][str(s)]) < 1e-12
        assert abs(net_pair_pc(d, (3, 5)) - sdt_json["net_pair_pc"][str(s)]) < 1e-12
    rec.remove()
    out["reproducibility_check"] = {
        "existing_npz_match": npz_exact,
        "all_sdt_acc_and_pair_pc_match_to_1e_12": True,
        "missing_local_sigma_files": [SIGMA_FILES[s] for s in SIGMAS if not (act / SIGMA_FILES[s]).exists()],
    }

    # ------------------------------------------------------------------
    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [5/9] SDT criterion drift, sign flip, clean-fixed vs noise-refit probes ...", flush=True)
    u_star = sdt_json["best_unit"]["unit"]
    sdt_audit = {"unit121_curve": {}, "net_cat_dog_margin": {}, "clean_fixed_2afc": {}}
    net_fix_curve, net_orc_curve = [], []
    for s in SIGMAS:
        d = passes[s]
        a3 = align_trials(d, "layer3")
        yimg = image_labels(d)
        pos = a3[yimg == 3][:, :, u_star].ravel()
        neg = a3[yimg == 5][:, :, u_star].ravel()
        bc_p = unit_roc(pos, neg)[0]
        bc_n = unit_roc(-pos, -neg)[0]
        sdt_audit["unit121_curve"][str(s)] = {
            "auc_json": sdt_json["unit_curve"][str(s)]["auc"],
            "dprime_json": sdt_json["unit_curve"][str(s)]["dprime"],
            "best_correct_fixed_sign": bc_p,
            "best_correct_flipped_sign": bc_n,
            "best_correct_two_sided": max(bc_p, bc_n),
        }
        lg = align_trials(d, "logits")
        sel = (yimg == 3) | (yimg == 5)
        m = (lg[sel, :, 3] - lg[sel, :, 5]).ravel()
        yb = np.repeat((yimg[sel] == 3).astype(int), 20)
        pc_fix = float(((m > 0) == yb).mean())
        bc = unit_roc(m[yb == 1], m[yb == 0])[0]
        net_fix_curve.append(pc_fix)
        net_orc_curve.append(bc)
        sdt_audit["net_cat_dog_margin"][str(s)] = {
            "fixed_pc": pc_fix, "oracle_best_pc": bc,
            "auc": float(roc_auc_score(yb, m)),
            "frac_predict_cat_at_zero": float((m > 0).mean()),
        }
    sdt_audit["cat_dog_sigma_star"] = {
        "unit121_fixed_sign_oracle": threshold_sigma(SIGMAS, [sdt_audit["unit121_curve"][str(s)]["best_correct_fixed_sign"] for s in SIGMAS]),
        "unit121_two_sided_oracle": threshold_sigma(SIGMAS, [sdt_audit["unit121_curve"][str(s)]["best_correct_two_sided"] for s in SIGMAS]),
        "net_fixed_criterion": threshold_sigma(SIGMAS, net_fix_curve),
        "net_oracle_criterion": threshold_sigma(SIGMAS, net_orc_curve),
        "pop_layer3_noise_refit_oracle": threshold_sigma(SIGMAS, [sdt_json["pop_layer3"][str(s)] for s in SIGMAS]),
        "pop_pool_noise_refit_oracle": threshold_sigma(SIGMAS, [sdt_json["pop_pool"][str(s)] for s in SIGMAS]),
    }

    mask_c = (y_clean == 3) | (y_clean == 5)
    for feat in ["pool", "layer3"]:
        sc_c, clf_c, _ = fit_lr(clean[feat][mask_c], (y_clean[mask_c] == 3).astype(int), C=1.0)
        fx, orc, aucs = [], [], []
        for s in SIGMAS:
            arr = align_trials(passes[s], feat)
            yimg = image_labels(passes[s])
            kimg = non_overlap_img & ((yimg == 3) | (yimg == 5))
            Xn = arr[kimg].reshape(-1, arr.shape[2])
            yb = (np.repeat(yimg[kimg], 20) == 3).astype(int)
            scs = clf_c.decision_function(sc_c.transform(Xn))
            fx.append(float(((scs > 0) == yb).mean()))
            orc.append(unit_roc(scs[yb == 1], scs[yb == 0])[0])
            aucs.append(float(roc_auc_score(yb, scs)))
        sdt_audit["clean_fixed_2afc"][feat] = {
            "fixed_curve": fx, "oracle_curve": orc, "auc_curve": aucs,
            "sigma_star_fixed": threshold_sigma(SIGMAS, fx),
            "sigma_star_oracle": threshold_sigma(SIGMAS, orc),
        }

    A3c = clean["layer3"]
    Tclean = np.stack([A3c[y_clean == c].mean(0) for c in range(10)], axis=1)
    pref, null = Tclean.argmax(1), Tclean.argmin(1)
    units_in = [int(k[4:]) for k in sdt_json["unit_thresholds"].keys()]
    pair_net_curves = {}
    us_re = []
    arr3_by_s = {s: align_trials(passes[s], "layer3") for s in SIGMAS}
    lg_by_s = {s: align_trials(passes[s], "logits") for s in SIGMAS}
    yimg_by_s = {s: image_labels(passes[s]) for s in SIGMAS}
    for u in units_in:
        pair = (int(pref[u]), int(null[u]))
        if pair not in pair_net_curves:
            c_fix, c_orc = [], []
            for s in SIGMAS:
                yimg = yimg_by_s[s]
                kimg = non_overlap_img & ((yimg == pair[0]) | (yimg == pair[1]))
                yb = (np.repeat(yimg[kimg], 20) == pair[0]).astype(int)
                lg = lg_by_s[s][kimg].reshape(-1, 10)
                m = lg[:, pair[0]] - lg[:, pair[1]]
                c_fix.append(float(((m > 0) == yb).mean()))
                c_orc.append(unit_roc(m[yb == 1], m[yb == 0])[0])
            pair_net_curves[pair] = (threshold_sigma(SIGMAS, c_fix), threshold_sigma(SIGMAS, c_orc))
        ucurve = []
        for s in SIGMAS:
            a3 = arr3_by_s[s]
            yimg = yimg_by_s[s]
            pos = a3[(yimg == pair[0]) & non_overlap_img][:, :, u].ravel()
            neg = a3[(yimg == pair[1]) & non_overlap_img][:, :, u].ravel()
            ucurve.append(unit_roc(pos, neg)[0])
        us_re.append(threshold_sigma(SIGMAS, ucurve))
    us_re = np.array(us_re, dtype=float)
    n_fix = np.array([pair_net_curves[(int(pref[u]), int(null[u]))][0] for u in units_in], dtype=float)
    n_orc = np.array([pair_net_curves[(int(pref[u]), int(null[u]))][1] for u in units_in], dtype=float)
    fig7_out = {}
    for tag, ns in [("unit_oracle_vs_net_fixed_criterion", n_fix), ("both_oracle_criterion", n_orc)]:
        ok = np.isfinite(us_re) & np.isfinite(ns)
        fig7_out[tag] = {
            "n_measurable": int(ok.sum()), "n_total": len(us_re),
            "frac_unit_sigma_less_than_net": float(np.mean(us_re[ok] < ns[ok])),
            "median_unit_over_net_ratio": float(np.median(us_re[ok] / ns[ok])),
            "median_net_over_unit_ratio": float(np.median(ns[ok] / us_re[ok])),
        }
    sdt_audit["fig7_criterion_audit_non_overlap"] = fig7_out
    out["sdt_audit"] = sdt_audit

    # 10-class CV probes on all 776 non-overlapping images (5-fold GroupKFold for noise-refit)
    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [5b/9] Leak-free 10-class probes on 776 non-overlapping images ...", flush=True)
    probes_10 = {}
    eval_sigmas = [0.01, 0.05, 0.1, 0.2]
    Tn = arr3_by_s[0.1].shape[1]
    kmask = non_overlap_img
    y_te_full = np.repeat(yimg_by_s[0.1][kmask], Tn)
    groups = np.repeat(np.arange(int(kmask.sum())), Tn)
    n_im = int(kmask.sum())

    for name in ["pool", "layer3"]:
        arr_by_s = {s: align_trials(passes[s], name) for s in eval_sigmas}
        lg_by_s_local = {s: lg_by_s[s] for s in eval_sigmas}
        Ac = clean[name]
        T_full = np.stack([Ac[y_clean == c].mean(0) for c in range(10)], axis=1)
        pref_c = T_full.argmax(axis=1)
        active_c = Ac.mean(0) > 1e-4
        Tm_c = T_full
        Vm_c = np.stack([Ac[y_clean == c].var(0) for c in range(10)], axis=1) + 1e-3

        by_s = {}
        for s in eval_sigmas:
            d = passes[s]
            X_all = arr_by_s[s][kmask].reshape(-1, arr_by_s[s].shape[2])
            net_pred = lg_by_s_local[s][kmask].reshape(-1, 10).argmax(axis=1)
            nonconv = 0

            sc_c, clf_c, nc_c = fit_lr(Ac, y_clean, C=1.0)
            nonconv += nc_c
            p_clean_fixed = clf_c.predict(sc_c.transform(X_all))

            p_noise_refit = np.empty_like(y_te_full)
            p_g_ref = np.empty_like(y_te_full)
            folds = list(GroupKFold(n_splits=5).split(X_all, y_te_full, groups))
            for tr_idx, te_idx in folds:
                sc_n, clf_n, nc_n = fit_lr(X_all[tr_idx], y_te_full[tr_idx], C=0.1)
                nonconv += nc_n
                p_noise_refit[te_idx] = clf_n.predict(sc_n.transform(X_all[te_idx]))
                Tm_n = np.stack([X_all[tr_idx][y_te_full[tr_idx] == c].mean(0) for c in range(10)], axis=1)
                Vm_n = np.stack([X_all[tr_idx][y_te_full[tr_idx] == c].var(0) for c in range(10)], axis=1) + 1e-3
                p_g_ref[te_idx] = gaussian_diag_loglik_pred(X_all[te_idx], Tm_n, Vm_n)
            p_g_clean = gaussian_diag_loglik_pred(X_all, Tm_c, Vm_c)

            # Template decoders from clean pass (no overlap with the 776 images)
            Ra = X_all[:, active_c]
            Ta = T_full[active_c]
            OH = np.zeros_like(Ta)
            OH[np.arange(len(Ta)), pref_c[active_c]] = 1.0
            p_com = (Ra @ OH).argmax(axis=1)
            p_wta = pref_c[active_c][Ra.argmax(axis=1)]
            L = np.log(Ta + 1e-3)
            p_mle_repo = (Ra @ L).argmax(axis=1)
            p_pois_full = poisson_mle_full_pred(Ra, Ta)

            pred_map = {
                "net": net_pred,
                "lr_clean_fixed": p_clean_fixed,
                "lr_noise_refit_cv": p_noise_refit,
                "gauss_clean_template": p_g_clean,
                "gauss_noise_refit_cv": p_g_ref,
                "com_clean_tpl": p_com,
                "wta_clean_tpl": p_wta,
                "mle_repo_clean_tpl": p_mle_repo,
                "pois_full_clean_tpl": p_pois_full,
            }
            accs = {k: float((p == y_te_full).mean()) for k, p in pred_map.items()}

            # Paired cluster bootstrap CI of (method - net) on 776 base images
            rngb = np.random.default_rng(42)
            mats = {k: (p == y_te_full).reshape(n_im, Tn).mean(axis=1) for k, p in pred_map.items()}
            net_m = mats["net"]
            cis = {}
            boot_idx = rngb.integers(0, n_im, size=(500, n_im))  # shared resamples across all methods
            for k in pred_map:
                if k == "net":
                    continue
                diffs = mats[k][boot_idx].mean(axis=1) - net_m[boot_idx].mean(axis=1)
                cis[k] = {
                    "mean_diff": float(np.mean(mats[k] - net_m)),
                    "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
                }
            by_s[str(s)] = {"acc": accs, "diff_vs_net_ci95": cis, "n_nonconverged_fits": nonconv}
        probes_10[name] = by_s
    out["probes_10class_leak_free"] = probes_10
    out["probes_10class_test_set_definition"] = {
        "n_test_images_non_overlap_with_clean": n_im,
        "trials_per_image": Tn,
        "n_trials": len(y_te_full),
        "noise_refit_method": "5-fold GroupKFold by base image (StandardScaler fit on train fold only; LogisticRegression C=0.1, max_iter=300, tol=1e-3)",
        "clean_fixed_method": "StandardScaler + LogisticRegression(C=1.0) fit on all 2000 clean images (zero overlap with the 776 test images by construction)",
    }

    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [6/9] Template sums and Fig 15 corr sweep ...", flush=True)
    tsums = {}
    for name in ["layer3", "pool"]:
        Ac = clean[name]
        Tt = np.stack([Ac[y_clean == c].mean(0) for c in range(10)], axis=1)
        s = Tt.sum(axis=0)
        tsums[name] = {"per_class": s.tolist(), "min": float(s.min()), "max": float(s.max()), "max_over_min": float(s.max() / s.min())}
    out["template_class_sum"] = tsums

    fig15 = {"H_S_bits": math.log2(10), "H_S_nats": math.log(10.0), "layers": {}}
    for name in ["layer3", "pool"]:
        L = cs_json["layers"][name]
        real_repo = [v for v in L["real"] if not np.isnan(v)]
        Ns_real = [N for N, v in zip(cs_json["N"], L["real"]) if not np.isnan(v)]
        a = align_trials(d1, name)
        f = np.stack([a[image_labels(d1) == c].mean(0).mean(0) for c in range(10)], axis=1)
        fc = f - f.mean(1, keepdims=True)
        Ssig = fc @ fc.T / 9.0
        mean_sd = a.std(axis=1).mean(axis=0)
        mean_var = a.var(axis=1, ddof=1).mean(axis=0)
        dm = a - a.mean(axis=1, keepdims=True)
        Sreal_all = np.einsum("itj,itk->jk", dm, dm) / (a.shape[0] * (a.shape[1] - 1))
        keep = f.mean(1) > 1e-4
        Ssig = Ssig[np.ix_(keep, keep)]
        Sreal = Sreal_all[np.ix_(keep, keep)]
        mv = mean_var[keep]
        ms2 = (mean_sd[keep]) ** 2
        U = int(keep.sum())
        iu = np.triu_indices(U, 1)
        x, yv = Ssig[iu], Sreal[iu]
        c_ls = float((x @ yv) / (x @ x))
        r2 = float(1 - np.sum((yv - c_ls * x) ** 2) / np.sum((yv - yv.mean()) ** 2))
        dstd = np.sqrt(mv)
        Cr = Sreal / np.outer(dstd, dstd)
        Cs = Ssig / np.outer(dstd, dstd)
        r_cc = float(np.corrcoef(Cs[iu], Cr[iu])[0, 1])

        N_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
        rngc = np.random.default_rng(3)
        draws = {N: [rngc.choice(U, N, replace=False) for _ in range(20)] for N in N_GRID if N <= U}

        def curve_bits(cov):
            out_c = []
            for N in N_GRID:
                if N > U:
                    continue
                vals = []
                for idx in draws[N]:
                    Tt = Ssig[np.ix_(idx, idx)] + cov[np.ix_(idx, idx)]
                    cc = cov[np.ix_(idx, idx)]
                    vals.append(0.5 * (np.linalg.slogdet(Tt)[1] - np.linalg.slogdet(cc)[1]) / LN2)
                out_c.append(float(np.mean(vals)))
            return out_c

        base = np.diag(mv)
        recomp = {f"c={c}": curve_bits(base + c * Ssig) for c in [0.0, 0.01, 0.1, 0.3, 0.8]}
        recomp["real"] = curve_bits(Sreal)
        fig15["layers"][name] = {
            "N_real": Ns_real,
            "real_repo_labeled_bits": real_repo,
            "real_repo_value_divided_by_ln2_bits": [v / LN2 for v in real_repo],
            "c0_last_N_repo_value": L["corr"]["0.0"][9 if name == "layer3" else 6],
            "c0_last_N_repo_value_over_ln2_bits": L["corr"]["0.0"][9 if name == "layer3" else 6] / LN2,
            "mean_var_over_mean_std_sq_median": float(np.median(mv / ms2)),
            "mean_var_over_mean_std_sq_p90": float(np.quantile(mv / ms2, 0.9)),
            "mean_diag_Sreal_over_mean_diag_base_ratio": float(np.mean(np.diag(Sreal) / ms2)),
            "offdiag_lsq_c": c_ls, "offdiag_lsq_r2": r2,
            "corr_matrices_offdiag_r": r_cc, "corr_matrices_offdiag_r2": r_cc ** 2,
            "recomputed_bits_N": [N for N in N_GRID if N <= U],
            "recomputed_bits_curves": recomp,
        }
    out["fig15_audit"] = fig15

    # ------------------------------------------------------------------
    t_sec = time.time()
    print(f"[elapsed {time.time() - t_start:.1f}s] [7/9] Full-map check and channel-GAP pooling ...", flush=True)
    model.eval()
    named = dict(model.named_modules())
    full_ds = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=False, download=False,
                                           transform=torchvision.transforms.ToTensor())
    norm_full = torchvision.transforms.Normalize(MEAN, STD)
    feats = {}
    handles = []

    def mk_hook(nm):
        def hk(m, i, o):
            feats[nm + "_gap"] = o.mean(dim=(2, 3)).detach().numpy()
            if nm == "layer3":
                feats["l3full"] = o.detach().numpy()
        return hk

    def run_capture(sigma, trials, use_indices):
        rng = np.random.default_rng(7)
        keys = [c + "_gap" for c in CONV_LAYERS] + ["l3full"]
        rows = {k: [] for k in keys}
        r_img, r_tr = [], []
        n_img = len(use_indices)
        for t in range(trials):
            if sigma > 0:
                torch.manual_seed(7 + 1000 + t)
            perm = rng.permutation(n_img)
            for b0 in range(0, n_img, 512):
                sel = use_indices[perm[b0:b0 + 512]]
                raw = torch.stack([full_ds[i][0] for i in sel])
                if sigma > 0:
                    raw = (raw + sigma * torch.randn_like(raw)).clamp(0.0, 1.0)
                x = norm_full(raw)
                with torch.no_grad():
                    model(x)
                for k in keys:
                    rows[k].append(feats[k])
                r_img.append(sel)
                r_tr.append(np.full(len(sel), t, dtype=np.int16))
        d = {k: np.concatenate(v, axis=0) for k, v in rows.items()}
        d["image_idx"] = np.concatenate(r_img).astype(np.int32)
        d["trial_idx"] = np.concatenate(r_tr)
        return d

    def align_arr(cap, key):
        A = cap[key]
        img, tr = cap["image_idx"], cap["trial_idx"]
        n_img = len(np.unique(img))
        trials = int(tr.max()) + 1
        out_a = np.empty((trials, n_img) + A.shape[1:], dtype=A.dtype)
        for t in range(trials):
            sel = np.flatnonzero(tr == t)
            order = np.argsort(img[sel], kind="stable")
            out_a[t] = A[sel[order]]
        return np.transpose(out_a, (1, 0) + tuple(range(2, 2 + A.ndim - 1)))

    for cname in CONV_LAYERS:
        handles.append(named[cname].register_forward_hook(mk_hook(cname)))
    cap_noisy = run_capture(0.1, 20, np.unique(d1["image_idx"]))
    l3_full = align_arr(cap_noisy, "l3full")

    ui = np.array(json.loads((BASELINE_REF / "meta.json").read_text(encoding="utf-8"))["unit_idx"]["layer3"])
    gap_max_diff = float(np.abs(l3_full.mean(axis=(3, 4)) - align_trials(d1, "pool")).max())
    sample_max_diff = float(np.abs(l3_full.reshape(1000, 20, -1)[:, :, ui] - align_trials(d1, "layer3")).max())

    feats.clear()
    clean_idx_sorted = np.unique(clean["image_idx"])
    cap_clean = run_capture(0.0, 1, clean_idx_sorted)
    for h in handles:
        h.remove()
    yc_sorted = clean["labels"][np.argsort(clean["image_idx"], kind="stable")]

    gap_stats = {}
    for cname in CONV_LAYERS + ["pool"]:
        if cname == "pool":
            g_clean = clean["pool"][np.argsort(clean["image_idx"], kind="stable")]
            g_noisy = align_trials(d1, "pool")
        else:
            g_clean = align_arr(cap_clean, cname + "_gap")[:, 0, :]
            g_noisy = align_arr(cap_noisy, cname + "_gap")
        m = g_noisy.mean(axis=1)
        v = g_noisy.var(axis=1, ddof=1)
        um = m.mean(0)
        uv = v.mean(0)
        good = um > 1e-4
        Tg = np.stack([g_clean[yc_sorted == k].mean(0) for k in range(10)], axis=1)
        Sg = 1 - (Tg.sum(1) ** 2) / (10 * (Tg ** 2).sum(1))
        mis = [mi_words(quantile_word_ids(g_clean[:, u], 4), yc_sorted, 10, 16) for u in np.flatnonzero(good)]
        gap_stats[cname] = {
            "n_channels_active": int(good.sum()),
            "ff_median": float(np.median(uv[good] / um[good])),
            "cv2_median": float(np.median(uv[good] / (um[good] ** 2))),
            "class_sparseness_median": float(np.median(Sg[good])),
            "mi4_clean_median_bits": float(np.median(mis)),
            "single_position_ff_median": res_json[cname]["fano_median"],
            "single_position_class_sparseness_median": res_json[cname]["sparseness_median"],
            "clean_zero_fraction": float((clean[cname] == 0).mean()),
        }
    out["pool_gap_spatial"] = {
        "mean_hw_layer3_vs_pool_max_abs_diff": gap_max_diff,
        "full_layer3_slice_vs_sampled_max_abs_diff": sample_max_diff,
        "channel_gap_stats": gap_stats,
    }

    out["convergence"] = {
        "probes_10class_nonconverged_fits_total": sum(
            probes_10[n][s]["n_nonconverged_fits"] for n in probes_10 for s in probes_10[n]
        ),
        "cv_shuffle_nonconverged_fits_total": sum(
            cv_shuf[n][s]["n_nonconverged_fits"] for n in cv_shuf for s in cv_shuf[n]
        ),
    }
    out["runtime_seconds"] = round(time.time() - t_start, 1)

    dest = ROOT / "audit" / "audit_results.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nSaved {dest} ({dest.stat().st_size} bytes), runtime {out['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
