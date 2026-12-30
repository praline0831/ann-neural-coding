# -*- coding: utf-8 -*-
"""RQ2 SDT: criterion-free AUC, matched-criterion neurometric vs psychometric curves,
and symmetric single-unit vs network noise thresholds on disjoint data halves.

Protocol:
  * noisy base images (150 per class) are split into disjoint halves A (75/class) and B (75/class).
  * Half A: selects representative unit (at sigma=0.02) and learns noisy decision thresholds.
  * Half B (disjoint base images): all curves and thresholds are evaluated on held-out trials.
  * Clean-fitted readouts and clean-fixed thresholds are fit ONLY on clean_train (140/class),
    which has zero image overlap with noisy A and B.
  * Every threshold sigma* (75% crossing on log-sigma) carries a delete-a-group jackknife 95% CI
    computed by leaving out G=10 image groups of half B.
"""
import json
import math

import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import roc_auc_score, roc_curve

from config import ACT_DIR, CLASSES, COLORS, LR_C_CLEAN, LR_C_NOISY, PAIR_CAT_DOG, PIXEL_SIGMAS
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned
from stats_utils import (
    best_threshold_train,
    fit_scaler_lr,
    save_fig,
    setup_matplotlib,
    threshold_sigma_loginterp,
    save_json,
)

CRIT = 0.75
G_JK = 10


def jackknife_threshold(sigmas, eval_pc_curve_fn, n_images_eval, group_ids):
    """Compute full-sample pc curve, threshold sigma*, and jackknife 95% CI.

    eval_pc_curve_fn(image_mask) returns list of per-sigma mean accuracies on that image subset.
    """
    pc_full = [float(x) for x in eval_pc_curve_fn(np.ones(n_images_eval, dtype=bool))]
    st_full, status = threshold_sigma_loginterp(sigmas, pc_full, crit=CRIT)
    leave_log_vals = []
    for g in range(G_JK):
        st_g, _ = threshold_sigma_loginterp(sigmas, eval_pc_curve_fn(group_ids != g), crit=CRIT)
        if st_g is not None and st_g > 0:
            leave_log_vals.append(math.log10(st_g))
    entry = {"pc_curve": pc_full, "sigma_star": st_full, "status": status,
             "ci95": None, "n_leaveout_measurable": len(leave_log_vals)}
    if st_full is not None and st_full > 0 and len(leave_log_vals) >= 5:
        lv = np.asarray(leave_log_vals, dtype=np.float64)
        m = len(lv)
        se_log = math.sqrt((m - 1.0) / m * float(np.sum((lv - lv.mean()) ** 2)))
        tc = float(scipy_stats.t.ppf(0.975, m - 1))
        l0 = math.log10(st_full)
        entry["se_log10"] = float(se_log)
        entry["ci95"] = [float(10.0 ** (l0 - tc * se_log)), float(10.0 ** (l0 + tc * se_log))]
    return entry


def class_balanced_per_image(correct_flat, n_c, n_d, T):
    """Convert per-trial correctness ordered [all cat images x T, all dog images x T] to per-image accuracy."""
    m = np.asarray(correct_flat, dtype=float).reshape(n_c + n_d, T).mean(axis=1)
    assert len(m) == n_c + n_d
    return m


def half_a_metrics(responses, is_cat, clean_signs):
    """Score every candidate in its clean-defined direction, using half A only."""
    scores = responses * clean_signs
    aucs, accuracies = [], []
    for score in scores.T:
        aucs.append(roc_auc_score(is_cat, score))
        threshold = best_threshold_train(score, is_cat)
        accuracies.append(np.mean((score >= threshold) == is_cat))
    return np.asarray(aucs), np.asarray(accuracies)


def main():
    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    y_clean = aligned_labels(clean)
    clean_ids = np.unique(clean["image_idx"]).astype(np.int64)
    clean_train_ids = set(meta["splits"]["clean_train"])
    m_ct = np.isin(clean_ids, np.asarray(sorted(clean_train_ids), dtype=np.int64))
    y_ct = y_clean[m_ct]

    A, B = PAIR_CAT_DOG  # (cat=3, dog=5)
    clean_A3 = to_aligned(clean, "layer3")[0][:, 0, :]
    T_l3 = np.stack([clean_A3[y_clean == c].mean(axis=0) for c in range(10)], axis=1)
    pref_l3 = T_l3.argmax(axis=1)
    null_l3 = T_l3.argmin(axis=1)
    U_total = int(clean_A3.shape[1])
    cand_pref = np.flatnonzero(np.isin(pref_l3, [A, B])).astype(int)
    # orientation sign for cat-vs-dog positive score (higher = more like cat)
    sign_u_cat = np.where(T_l3[cand_pref, A] >= T_l3[cand_pref, B], 1.0, -1.0)

    clean_train_ids_arr = np.asarray(sorted(clean_train_ids), dtype=np.int64)
    m_ct = np.isin(clean_ids, clean_train_ids_arr)
    A_ct = {k: to_aligned(clean, k)[0][:, 0, :][m_ct] for k in ["pool", "layer3"]}
    y_ct = y_clean[m_ct]
    L_ct = to_aligned(clean, "logits")[0][:, 0, :][m_ct]

    # Fit clean-fixed 2AFC LogReg models on clean_train only
    clean_lr = {}
    n_nonconv = 0
    for feat in ["pool", "layer3"]:
        mc = (y_ct == A) | (y_ct == B)
        sc, clf, nc = fit_scaler_lr(A_ct[feat][mc], (y_ct[mc] == A).astype(int), C=LR_C_CLEAN)
        clean_lr[feat] = (sc, clf)
        n_nonconv += nc

    ids_ha = np.asarray(meta["splits"]["noisy_halfA"], dtype=np.int64)
    ids_hb = np.asarray(meta["splits"]["noisy_halfB"], dtype=np.int64)

    data_by_s = {}
    for s in PIXEL_SIGMAS:
        key = "pix_s%03d" % int(round(s * 100))
        d, _ = load_dataset(meta, key)
        u_ids = np.unique(d["image_idx"]).astype(np.int64)
        yimg = aligned_labels(d)
        mA = np.isin(u_ids, ids_ha)
        mB = np.isin(u_ids, ids_hb)
        data_by_s[s] = {
            "yimg": yimg, "mA": mA, "mB": mB,
            "layer3": to_aligned(d, "layer3")[0],
            "pool": to_aligned(d, "pool")[0],
            "lg": to_aligned(d, "logits")[0],
        }

    # Representative unit selected on half A at sigma=0.02 only
    d02 = data_by_s[0.02]
    pair_a = d02["mA"] & np.isin(d02["yimg"], [A, B])
    responses = d02["layer3"][pair_a][:, :, cand_pref]
    is_cat = np.repeat(d02["yimg"][pair_a] == A, responses.shape[1])
    auc_sel, accA_sel = half_a_metrics(responses.reshape(-1, len(cand_pref)), is_cat, sign_u_cat)
    rep_pos = int(np.argmax(auc_sel))
    u_rep = int(cand_pref[rep_pos])
    u_rep_sign = sign_u_cat[rep_pos]

    # Median-performing fixed unit selected on half A only at sigma=0.02 (threshold learned on half A)
    med_pos_local = int(np.argsort(np.abs(accA_sel - np.median(accA_sel)), kind="stable")[0])
    u_med_fixed = int(cand_pref[med_pos_local])
    u_med_sign = sign_u_cat[med_pos_local]

    # Clean thresholds for representative unit (oriented toward cat)
    l3_ct_all = to_aligned(clean, "layer3")[0][:, 0, :][m_ct][:, u_rep] * u_rep_sign
    s_clean_u = np.r_[l3_ct_all[y_ct == A], l3_ct_all[y_ct == B]]
    y_clean_u = np.r_[np.ones(int((y_ct == A).sum()), dtype=int), np.zeros(int((y_ct == B).sum()), dtype=int)]
    t_u_clean_fixed = best_threshold_train(s_clean_u, y_clean_u)

    curve_names = [
        "net_default_pc", "net_margin_learnA_pc", "unit_rep_learnA_pc", "unit_rep_cleanfix_pc",
        "unit_medfixed_learnA_pc", "unit_pop_mean_learnA_pc", "unit_pop_median_learnA_pc",
        "lr_clean_pool_pc", "lr_clean_layer3_pc", "lr_refit_pool_pc", "lr_refit_layer3_pc",
    ]
    # Store per-unit per-image correctness tensor (n_cand, n_sigma, n_imgB) to support both mean and median jackknife
    unit_img_acc_all = []
    per_img_curves = {name: [] for name in curve_names}
    auc_net_m, auc_u_rep, auc_u_med, auc_u_q1 = [], [], [], []
    auc_clean_pool, auc_clean_l3, auc_refit_pool, auc_refit_l3 = [], [], [], []
    frac_pred_cat_default = []
    roc_store_u = {}

    for s in PIXEL_SIGMAS:
        d = data_by_s[s]
        yimg, mA, mB = d["yimg"], d["mA"], d["mB"]
        idxA_c = np.flatnonzero(mA & (yimg == A))
        idxA_d = np.flatnonzero(mA & (yimg == B))
        idxB_c = np.flatnonzero(mB & (yimg == A))
        idxB_d = np.flatnonzero(mB & (yimg == B))
        idxB = np.r_[idxB_c, idxB_d]
        n_c, n_d, T = len(idxB_c), len(idxB_d), d["layer3"].shape[1]
        yA01 = np.r_[np.ones(len(idxA_c) * T, dtype=int), np.zeros(len(idxA_d) * T, dtype=int)]
        yB01 = np.r_[np.ones(n_c * T, dtype=int), np.zeros(n_d * T, dtype=int)]

        # 1) Network default fixed logits and logit margin
        lgB_cat = d["lg"][idxB][:, :, A].ravel()
        lgB_dog = d["lg"][idxB][:, :, B].ravel()
        pred_default = ((d["lg"][idxB][:, :, A] >= d["lg"][idxB][:, :, B]).astype(int)).reshape(-1)
        per_img_curves["net_default_pc"].append(class_balanced_per_image(pred_default == yB01, n_c, n_d, T))
        pred_cat_on_true_cat = float((d["lg"][idxB_c][:, :, A].ravel() >= d["lg"][idxB_c][:, :, B].ravel()).mean())
        pred_cat_on_true_dog = float((d["lg"][idxB_d][:, :, A].ravel() >= d["lg"][idxB_d][:, :, B].ravel()).mean())
        frac_cat_bal = 0.5 * (pred_cat_on_true_cat + pred_cat_on_true_dog)
        assert abs(float((pred_default == yB01).mean()) - 0.5 * (pred_cat_on_true_cat + 1.0 - pred_cat_on_true_dog)) < 1e-12
        frac_pred_cat_default.append(frac_cat_bal)
        mB_score = lgB_cat - lgB_dog
        mA_score = np.r_[(d["lg"][idxA_c][:, :, A] - d["lg"][idxA_c][:, :, B]).ravel(),
                         (d["lg"][idxA_d][:, :, A] - d["lg"][idxA_d][:, :, B]).ravel()]
        t_mA = best_threshold_train(mA_score, yA01)
        per_img_curves["net_margin_learnA_pc"].append(class_balanced_per_image((mB_score >= t_mA) == yB01, n_c, n_d, T))
        auc_net_m.append(float(roc_auc_score(yB01, mB_score)))

        # 2) Representative unit (oriented toward cat) and population of cat/dog-preferring units
        uB_u_rep = d["layer3"][idxB][:, :, u_rep].reshape(-1) * u_rep_sign
        uA_u_rep = np.r_[d["layer3"][idxA_c][:, :, u_rep].ravel(), d["layer3"][idxA_d][:, :, u_rep].ravel()] * u_rep_sign
        t_u_rep_A = best_threshold_train(uA_u_rep, yA01)
        per_img_curves["unit_rep_learnA_pc"].append(class_balanced_per_image((uB_u_rep >= t_u_rep_A) == yB01, n_c, n_d, T))
        uB_u_med = d["layer3"][idxB][:, :, u_med_fixed].reshape(-1) * u_med_sign
        uA_u_med = np.r_[d["layer3"][idxA_c][:, :, u_med_fixed].ravel(), d["layer3"][idxA_d][:, :, u_med_fixed].ravel()] * u_med_sign
        t_u_med_A = best_threshold_train(uA_u_med, yA01)
        per_img_curves["unit_medfixed_learnA_pc"].append(class_balanced_per_image((uB_u_med >= t_u_med_A) == yB01, n_c, n_d, T))
        per_img_curves["unit_rep_cleanfix_pc"].append(class_balanced_per_image((uB_u_rep >= t_u_clean_fixed) == yB01, n_c, n_d, T))
        auc_u_rep.append(float(roc_auc_score(yB01, uB_u_rep)))

        if s in (0.01, 0.05, 0.1, 0.2):
            from sklearn.metrics import roc_curve as _rc
            fpr, tpr, _ = _rc(yB01, uB_u_rep, drop_intermediate=False)
            roc_store_u[s] = (fpr.tolist(), tpr.tolist(), float(roc_auc_score(yB01, uB_u_rep)))

        img_acc_unit = np.zeros((len(cand_pref), n_c + n_d), dtype=np.float64)
        u_pc_overall = []
        u_aucs = []
        for j_u, u in enumerate(cand_pref):
            sgn = sign_u_cat[j_u]
            uB_u = d["layer3"][idxB][:, :, u].reshape(-1) * sgn
            uA_u = np.r_[d["layer3"][idxA_c][:, :, u].ravel(), d["layer3"][idxA_d][:, :, u].ravel()] * sgn
            t_uu = best_threshold_train(uA_u, yA01)
            cc = (uB_u >= t_uu) == yB01
            img_acc_unit[j_u] = class_balanced_per_image(cc, n_c, n_d, T)
            u_pc_overall.append(float(cc.mean()))
            u_aucs.append(float(roc_auc_score(yB01, uB_u)))
        unit_img_acc_all.append(img_acc_unit)
        per_img_curves["unit_pop_mean_learnA_pc"].append(img_acc_unit.mean(axis=0))
        # For median curve store per-image median across units? We use explicit eval closures below for exact cross-unit median
        per_img_curves["unit_pop_median_learnA_pc"].append(np.median(img_acc_unit, axis=0))
        auc_u_med.append(float(np.median(u_aucs)))
        auc_u_q1.append(float(np.quantile(u_aucs, 0.25)))

        # 3) Clean-fixed LogReg readouts on half B
        XB_pool = np.concatenate([d["pool"][idxB_c].reshape(-1, 64), d["pool"][idxB_d].reshape(-1, 64)], axis=0)
        for feat, X_use, lst_pc, lst_auc in [
            ("pool", XB_pool, per_img_curves["lr_clean_pool_pc"], auc_clean_pool),
            ("layer3", np.concatenate([d["layer3"][idxB_c].reshape(-1, d["layer3"].shape[2]),
                                       d["layer3"][idxB_d].reshape(-1, d["layer3"].shape[2])], axis=0),
             per_img_curves["lr_clean_layer3_pc"], auc_clean_l3),
        ]:
            sc, clf = clean_lr[feat]
            sB_lr = clf.decision_function(sc.transform(X_use))
            lst_pc.append(class_balanced_per_image((sB_lr >= 0.0) == yB01, n_c, n_d, T))
            lst_auc.append(float(roc_auc_score(yB01, sB_lr)))

        # 4) Noise-refit LogReg on half A (weights & threshold learned on half A) -> evaluated on half B
        for feat, cname in [("pool", "lr_refit_pool_pc"), ("layer3", "lr_refit_layer3_pc")]:
            XA_f = np.concatenate([d[feat][idxA_c].reshape(-1, d[feat].shape[2]),
                                   d[feat][idxA_d].reshape(-1, d[feat].shape[2])], axis=0)
            XB_f = np.concatenate([d[feat][idxB_c].reshape(-1, d[feat].shape[2]),
                                   d[feat][idxB_d].reshape(-1, d[feat].shape[2])], axis=0)
            sc, clf, nc = fit_scaler_lr(XA_f, yA01, C=LR_C_NOISY)
            n_nonconv += nc
            sA_f = clf.decision_function(sc.transform(XA_f))
            t_f = best_threshold_train(sA_f, yA01)
            sB_f = clf.decision_function(sc.transform(XB_f))
            per_img_curves[cname].append(class_balanced_per_image((sB_f >= t_f) == yB01, n_c, n_d, T))
            if feat == "pool":
                auc_refit_pool.append(float(roc_auc_score(yB01, sB_f)))
            else:
                auc_refit_l3.append(float(roc_auc_score(yB01, sB_f)))

    # Ensure lr_clean keys exist directly (they were appended via lst_pc into per_img_curves lists)
    n_img_eval = len(per_img_curves["net_default_pc"][0])
    # Stratified jackknife group ids by class of each image in idxB (cat first n_c then dog)
    # Use group id per image position within its class: first half are class A, second half class B
    n_half_c = n_img_eval // 2
    group_ids = np.r_[np.arange(n_half_c) % G_JK, np.arange(n_img_eval - n_half_c) % G_JK]

    # Build eval closures for jackknife from per-image arrays (or unit image cube for exact cross-unit median)
    thresholds = {}
    unit_img_cube = np.stack(unit_img_acc_all, axis=0)  # shape (n_sigma, n_cand_units, n_img_eval)
    assert unit_img_cube.shape == (len(PIXEL_SIGMAS), len(cand_pref), n_img_eval), unit_img_cube.shape
    for name in curve_names:
        if name == "unit_pop_median_learnA_pc":
            # True cross-unit median of per-image accuracies for each sigma
            med_per_img = np.median(unit_img_cube, axis=1)  # (n_sigma, n_img_eval)
            arr_m = med_per_img
            eval_fn = (lambda arr: (lambda mask: [float(np.mean(arr[i][mask])) for i in range(len(PIXEL_SIGMAS))]))(arr_m)
        elif name == "unit_pop_mean_learnA_pc":
            mean_per_img = unit_img_cube.mean(axis=1)
            arr_m = mean_per_img
            eval_fn = (lambda arr: (lambda mask: [float(np.mean(arr[i][mask])) for i in range(len(PIXEL_SIGMAS))]))(arr_m)
        else:
            arr_m = np.asarray(per_img_curves[name])  # (n_sigma, n_img_eval)
            eval_fn = (lambda arr: (lambda mask: [float(np.mean(arr[i][mask])) for i in range(len(PIXEL_SIGMAS))]))(arr_m)
        thresholds[name] = jackknife_threshold(PIXEL_SIGMAS, eval_fn, n_img_eval, group_ids)

    # Clean cross-unit median-of-curves band for plotting (median across units of per-unit overall accuracy)
    # For median curve consistency with thresholds, use med_per_img mean and cross-unit spread band on per-image accs:
    # Plot band of unit pc curves (per-unit overall pc on full half B) quantiles:
    unit_overall_pc = unit_img_cube.mean(axis=2)  # (n_sigma, n_cand_units)
    pop_band = {
        "median_across_units_overall_pc": np.median(unit_overall_pc, axis=1).tolist(),
        "q1_overall_pc": np.quantile(unit_overall_pc, 0.25, axis=1).tolist(),
        "q3_overall_pc": np.quantile(unit_overall_pc, 0.75, axis=1).tolist(),
    }

    res = {
        "pair": [CLASSES[A], CLASSES[B]],
        "crit": CRIT,
        "sigma_grid": PIXEL_SIGMAS,
        "protocol": {
            "halfA": "noisy_halfA (75 images/class): selects representative unit at sigma=0.02 and learns noisy thresholds/LogReg weights",
            "halfB": "noisy_halfB (75 images/class, disjoint base images): all curves and thresholds evaluated here",
            "clean_train": "clean_train (140 images/class): clean-fixed LogReg and clean-fixed unit thresholds learned only here",
            "threshold_rule_halfA": "threshold maximizing balanced accuracy on half A noisy scores, applied unchanged to half B",
            "jackknife": "10 disjoint image groups (stratified by class, leave-one-group-out over 150 half-B images) on held-out predictions; CI on log10(sigma*) via t quantile",
            "pc_curve_ordering": "For fixed-readout curves, pc_curve[i] is mean of per-image trial-mean accuracies over held-out half-B images (equal class counts). For unit_pop_mean_learnA_pc, per-image values are cross-unit mean accuracies before averaging over images; for unit_pop_median_learnA_pc (reference only) they are cross-unit median accuracies per image.",
        },
        "n_catdog_preferring_layer3_units": int(len(cand_pref)),
        "best_unit_selected_on_halfA": {
            "unit_index": u_rep, "pref_class": CLASSES[int(pref_l3[u_rep])],
            "auc_on_halfA_at_sigma002": float(auc_sel[rep_pos]),
            "score_sign": int(u_rep_sign),
            "selection_rule": "Highest half-A AUC at sigma=0.02 among cat/dog-preferring layer3 units. Orient scores toward cat using clean class means before selection and keep that sign on half B.",
        },
        "median_perf_unit_selected_on_halfA": {
            "unit_index": int(u_med_fixed), "pref_class": CLASSES[int(pref_l3[u_med_fixed])],
            "halfA_overall_pc_at_sigma002": float(accA_sel[med_pos_local]),
            "selection_rule": "Among cat/dog-preferring layer3 units, fixed unit whose half-A overall 2AFC accuracy at sigma=0.02 (threshold learned on half A) is closest to cross-unit median",
        },
        "unit_population_curve_note": "unit_medfixed_learnA_pc is a single fixed unit's curve (pc_curve and sigma_star from identical curve). unit_pop_mean_learnA_pc is mean accuracy curve across fixed units (expected performance of one randomly drawn fixed unit). For reference only, unit_pop_median_learnA_pc averages per-image cross-unit median accuracies, which switches unit identity across images and is NOT the curve of any fixed unit.",
        "thresholds": thresholds,
        "auc_curves": {
            "net_margin": auc_net_m, "unit_rep": auc_u_rep, "unit_pop_median": auc_u_med,
            "lr_clean_pool": auc_clean_pool, "lr_clean_layer3": auc_clean_l3,
            "lr_refit_pool": auc_refit_pool, "lr_refit_layer3": auc_refit_l3,
        },
        "unit_pop_overall": pop_band,
        "network_default_frac_predict_cat": frac_pred_cat_default,
        "n_nonconverged_fits": int(n_nonconv),
        "roc_halfB_selected_sigmas": {
            str(k): {
                "fpr": np.asarray(v[0])[np.unique(np.r_[0, np.linspace(0, len(v[0]) - 1, 201).astype(int), len(v[0]) - 1])].tolist(),
                "tpr": np.asarray(v[1])[np.unique(np.r_[0, np.linspace(0, len(v[1]) - 1, 201).astype(int), len(v[1]) - 1])].tolist(),
                "auc": v[2],
                "auc_note": "AUC computed on full exact ROC curve; fpr/tpr arrays downsampled to <=203 points retaining endpoints",
            } for k, v in roc_store_u.items()
        },
    }

    # ---------------- Fig 7 data (both matched rules, full arrays stored) ----------------
    U = U_total
    # Pre-slice per-class arrays ONCE per sigma outside unit loop (inner loop only touches 1-D unit columns)
    pre_by_s = {}
    for s in PIXEL_SIGMAS:
        d = data_by_s[s]
        yimg, mA, mB = d["yimg"], d["mA"], d["mB"]
        Tt = d["layer3"].shape[1]
        pre_by_s[s] = {
            "uA_cls": {c: d["layer3"][mA & (yimg == c)][:, :, :] for c in range(10)},
            "uB_cls": {c: d["layer3"][mB & (yimg == c)][:, :, :] for c in range(10)},
            "lA_cls": {c: d["lg"][mA & (yimg == c)][:, :, :] for c in range(10)},
            "lB_cls": {c: d["lg"][mB & (yimg == c)][:, :, :] for c in range(10)},
            "T": Tt,
        }
        # compute class sizes from class 0/5 via list length of indices (no big allocations)
        nA_c = int(len(np.flatnonzero(mA & (yimg == 0))))
        nB_c = int(len(np.flatnonzero(mB & (yimg == 0))))
        # All classes have equal counts (75 halfA, 75 halfB) by construction
        pre_by_s[s]["yA01"] = np.r_[np.ones(nA_c * Tt, dtype=int), np.zeros(nA_c * Tt, dtype=int)]
        pre_by_s[s]["yB01"] = np.r_[np.ones(nB_c * Tt, dtype=int), np.zeros(nB_c * Tt, dtype=int)]

    unit_sigma_A, net_sigma_A, unit_sigma_C, net_sigma_C = [], [], [], []
    status_A = {"unit_below_at_min": 0, "unit_never_cross": 0, "net_below_at_min": 0, "net_never_cross": 0, "pref_eq_null_skipped": 0}
    pair_keys = []
    net_curve_cache_A = {}

    for u in range(U):
        p, n = int(pref_l3[u]), int(null_l3[u])
        if p == n:
            status_A["pref_eq_null_skipped"] += 1
            continue
        ucv_A, ncv_A, ucv_C, ncv_C = [], [], [], []
        up_c = clean_A3[m_ct & (y_clean == p), u]
        un_c = clean_A3[m_ct & (y_clean == n), u]
        t_uc = best_threshold_train(np.r_[up_c, un_c], np.r_[np.ones(len(up_c), dtype=int), np.zeros(len(un_c), dtype=int)])
        mp_c = L_ct[y_ct == p][:, p] - L_ct[y_ct == p][:, n]
        mn_c = L_ct[y_ct == n][:, p] - L_ct[y_ct == n][:, n]
        t_mc = best_threshold_train(np.r_[mp_c, mn_c], np.r_[np.ones(len(mp_c), dtype=int), np.zeros(len(mn_c), dtype=int)])

        pair_k = (p, n)
        if pair_k not in net_curve_cache_A:
            ncv_A_list = []
            for s in PIXEL_SIGMAS:
                pr = pre_by_s[s]
                lA_p, lA_n = pr["lA_cls"][p], pr["lA_cls"][n]
                lB_p, lB_n = pr["lB_cls"][p], pr["lB_cls"][n]
                mA_m = (lA_p[:, :, p] - lA_p[:, :, n]).reshape(-1)
                mA_m = np.r_[mA_m, (lA_n[:, :, p] - lA_n[:, :, n]).reshape(-1)]
                tm = best_threshold_train(mA_m, pr["yA01"])
                mB_m = np.r_[(lB_p[:, :, p] - lB_p[:, :, n]).reshape(-1), (lB_n[:, :, p] - lB_n[:, :, n]).reshape(-1)]
                ncv_A_list.append(float((((mB_m >= tm).astype(int)) == pr["yB01"]).mean()))
            net_curve_cache_A[pair_k] = ncv_A_list

        for s in PIXEL_SIGMAS:
            pr = pre_by_s[s]
            uA_p, uA_n = pr["uA_cls"][p][:, :, u], pr["uA_cls"][n][:, :, u]
            uB_p, uB_n = pr["uB_cls"][p][:, :, u], pr["uB_cls"][n][:, :, u]
            sA_u = np.r_[uA_p.reshape(-1), uA_n.reshape(-1)]
            tu = best_threshold_train(sA_u, pr["yA01"])
            sB_u = np.r_[uB_p.reshape(-1), uB_n.reshape(-1)]
            ucv_A.append(float((((sB_u >= tu).astype(int)) == pr["yB01"]).mean()))
            ucv_C.append(float((((sB_u >= t_uc).astype(int)) == pr["yB01"]).mean()))
            mB_p, mB_n = pr["lB_cls"][p], pr["lB_cls"][n]
            mB_m = np.r_[(mB_p[:, :, p] - mB_p[:, :, n]).reshape(-1), (mB_n[:, :, p] - mB_n[:, :, n]).reshape(-1)]
            ncv_C.append(float((((mB_m >= t_mc).astype(int)) == pr["yB01"]).mean()))
        ncv_A = net_curve_cache_A[pair_k]

        su_A, stu_A = threshold_sigma_loginterp(PIXEL_SIGMAS, ucv_A, CRIT)
        sn_A, stn_A = threshold_sigma_loginterp(PIXEL_SIGMAS, ncv_A, CRIT)
        su_C, _ = threshold_sigma_loginterp(PIXEL_SIGMAS, ucv_C, CRIT)
        sn_C, _ = threshold_sigma_loginterp(PIXEL_SIGMAS, ncv_C, CRIT)
        if su_A is None:
            status_A["unit_below_at_min" if stu_A == "below_crit_at_min_sigma" else "unit_never_cross"] += 1
        if sn_A is None:
            status_A["net_below_at_min" if stn_A == "below_crit_at_min_sigma" else "net_never_cross"] += 1
        if su_A is not None and sn_A is not None:
            unit_sigma_A.append(su_A); net_sigma_A.append(sn_A); pair_keys.append((p, n))
        if su_C is not None and sn_C is not None:
            unit_sigma_C.append(su_C); net_sigma_C.append(sn_C)

    def summarize_threshold_pair(us, ns):
        ua, na = np.asarray(us, dtype=float), np.asarray(ns, dtype=float)
        r = ua / na
        return {
            "n_measurable_both": int(len(ua)),
            "frac_unit_sigma_less_than_net": float(np.mean(ua < na)),
            "median_unit_sigma": float(np.median(ua)),
            "median_net_sigma": float(np.median(na)),
            "median_unit_over_net_ratio": float(np.median(r)),
            "q1_ratio": float(np.quantile(r, 0.25)), "q3_ratio": float(np.quantile(r, 0.75)),
            "median_net_over_unit_ratio": float(np.median(na / ua)),
        }

    res["all_units_thresholds"] = {
        "n_layer3_units": U,
        "status_counts_halfA_learned": status_A,
        "halfA_learned": dict(summarize_threshold_pair(unit_sigma_A, net_sigma_A), unit_values=unit_sigma_A,
                              net_values=net_sigma_A, n_distinct_ordered_pairs=len(set(pair_keys))),
        "clean_fixed": dict(summarize_threshold_pair(unit_sigma_C, net_sigma_C), unit_values=unit_sigma_C, net_values=net_sigma_C),
        "pair_index_pairs": pair_keys,
    }

    plot_readouts(res)
    plot_threshold_pairs(res)
    save_json(ACT_DIR / "sdt_results.json", res)
    print("SDT done cleanly. nonconv =", res["n_nonconverged_fits"])
    for k in ["net_default_pc", "net_margin_learnA_pc", "unit_pop_median_learnA_pc", "lr_clean_pool_pc", "lr_refit_pool_pc"]:
        print(" ", k, thresholds[k]["sigma_star"], thresholds[k]["ci95"])
    print("all units halfA ratio median:", res["all_units_thresholds"]["halfA_learned"]["median_unit_over_net_ratio"],
          "frac unit<net:", res["all_units_thresholds"]["halfA_learned"]["frac_unit_sigma_less_than_net"])
    print("all units clean-fixed ratio median:", res["all_units_thresholds"]["clean_fixed"]["median_unit_over_net_ratio"])


def plot_readouts(res):
    """Render figures 5 and 6 from the same recorded results as the tables."""
    plt = setup_matplotlib()
    u_rep = res["best_unit_selected_on_halfA"]["unit_index"]
    u_med_fixed = res["median_perf_unit_selected_on_halfA"]["unit_index"]
    thresholds = res["thresholds"]
    pop_band = res["unit_pop_overall"]
    sigmas = res["sigma_grid"]
    auc = res["auc_curves"]
    fig5, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 4.9))
    cols5 = ["#440154", "#3b528b", "#21918c", "#5ec962", "#d95f02"]
    plot_sig_keys = [k for k in ["0.01", "0.05", "0.1", "0.2"] if k in res["roc_halfB_selected_sigmas"]]
    for col, sk in zip(cols5, plot_sig_keys):
        r_ = res["roc_halfB_selected_sigmas"][sk]
        axL.plot(r_["fpr"], r_["tpr"], lw=1.8, color=col, label="σ=%s (AUC=%.2f)" % (sk, r_["auc"]))
    axL.plot([0, 1], [0, 1], "k--", lw=1, label="chance (AUC=0.5)")
    axL.set_xlim(-0.01, 1.01); axL.set_ylim(-0.01, 1.03)
    axL.set_xlabel("False positive rate (dog classified as cat)")
    axL.set_ylabel("True positive rate (cat classified as cat)")
    axL.set_title("A. ROC of unit #%d (selected on half A, tested on half B)" % u_rep)
    axL.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

    axR.plot(sigmas, auc["net_margin"], "o-", color=COLORS["black"], lw=2.2, label="Network logit margin")
    axR.plot(sigmas, auc["lr_refit_layer3"], "s-", color=COLORS["teal"], lw=2.2, label="Refit 2AFC linear, layer3")
    axR.plot(sigmas, auc["lr_clean_layer3"], "s--", color=COLORS["teal"], alpha=0.65, label="Clean-fixed 2AFC linear, layer3")
    axR.plot(sigmas, auc["unit_rep"], "d-", color="#692D75", lw=2, label="Representative unit #%d" % u_rep)
    axR.plot(sigmas, auc["unit_pop_median"], "d--", color=COLORS["gray"], lw=1.8, label="Median cat/dog-preferring unit")
    axR.axhline(0.5, color="gray", ls=":", lw=1.2)
    axR.set_xscale("log")
    axR.set_xticks(sigmas, labels=[f"{s:g}" for s in sigmas], fontsize=8.5)
    axR.set_ylim(0.4, 1.02)
    axR.set_xlabel("Input noise σ"); axR.set_ylabel("AUC (criterion-free)")
    axR.set_title("B. AUC on held-out half B")
    axR.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, -0.13), ncol=2)
    fig5.tight_layout()
    save_fig(fig5, "fig05_roc_auc_sdt.png")
    plt.close(fig5)

    fig6, (axL, axR) = plt.subplots(1, 2, figsize=(12.8, 5.1))
    axL.plot(sigmas, thresholds["net_margin_learnA_pc"]["pc_curve"], "o-", color=COLORS["black"], lw=2.2, label="Network logit margin (th learned on A)")
    axL.plot(sigmas, thresholds["lr_refit_layer3_pc"]["pc_curve"], "s-", color="#53669B", label="Refit linear layer3 (fit & th on A)")
    axL.plot(sigmas, thresholds["lr_refit_pool_pc"]["pc_curve"], "^-", color=COLORS["blue"], label="Refit linear pool (fit & th on A)")
    axL.plot(sigmas, thresholds["unit_rep_learnA_pc"]["pc_curve"], "d--", color="#692D75", label="Representative unit #%d (th on A)" % u_rep)
    axL.fill_between(sigmas, pop_band["q1_overall_pc"], pop_band["q3_overall_pc"], color=COLORS["vermillion"], alpha=0.15, label="IQR of fixed units overall PC (th on A)")
    axL.plot(sigmas, thresholds["unit_medfixed_learnA_pc"]["pc_curve"], "d-", color=COLORS["vermillion"], lw=2, label="Median fixed unit #%d (th on A)" % u_med_fixed)
    axL.plot(sigmas, thresholds["unit_pop_mean_learnA_pc"]["pc_curve"], "x--", color=COLORS["slate"], lw=1.5, label="Mean over fixed single units (th on A)")
    axL.axhline(0.5, color="gray", ls=":", lw=1); axL.axhline(res["crit"], color="gray", ls="--", lw=0.8)
    axL.set_xscale("log"); axL.set_xticks(sigmas, labels=[f"{s:g}" for s in sigmas], fontsize=8.5)
    axL.set_ylim(0.42, 1.02); axL.set_xlabel("Input noise σ"); axL.set_ylabel("Held-out cat-vs-dog accuracy (half B)")
    axL.set_title("A. Noise-adapted readouts & thresholds\n(threshold learned on half A at each σ, tested on half B)", fontsize=10)
    axL.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

    axR.plot(sigmas, thresholds["net_default_pc"]["pc_curve"], "o-", color=COLORS["black"], lw=2.2, label="Network default fc argmax (fixed)")
    axR.plot(sigmas, thresholds["lr_clean_pool_pc"]["pc_curve"], "^-", color=COLORS["blue"], label="Clean-fixed LogReg, pool (fixed)")
    axR.plot(sigmas, thresholds["lr_clean_layer3_pc"]["pc_curve"], "s-", color="#53669B", label="Clean-fixed LogReg, layer3 (fixed)")
    axR.plot(sigmas, thresholds["unit_rep_cleanfix_pc"]["pc_curve"], "d--", color="#692D75", label="Unit #%d (clean-fixed th)" % u_rep)
    axR.axhline(0.5, color="gray", ls=":", lw=1); axR.axhline(res["crit"], color="gray", ls="--", lw=0.8)
    axR.set_xscale("log"); axR.set_xticks(sigmas, labels=[f"{s:g}" for s in sigmas], fontsize=8.5)
    axR.set_ylim(0.42, 1.02); axR.set_xlabel("Input noise σ")
    axR.set_title("B. Fixed readouts & clean-fixed thresholds\n(all weights and thresholds fixed before noise)", fontsize=10)
    axR.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, -0.13), ncol=2)
    fig6.tight_layout()
    save_fig(fig6, "fig06_neurometric_psychometric.png")
    plt.close(fig6)


def plot_threshold_pairs(res):
    plt = setup_matplotlib()
    pairs = res["all_units_thresholds"]
    fig7, axes7 = plt.subplots(2, 2, figsize=(11.5, 10.0))
    for row_i, (title_s, values) in enumerate([
        ("Half-A learned thresholds (tested on half B)", pairs["halfA_learned"]),
        ("Clean-fixed thresholds (learned on clean_train)", pairs["clean_fixed"]),
    ]):
        ua, na = np.asarray(values["unit_values"]), np.asarray(values["net_values"])
        ax_s = axes7[row_i, 0]
        ax_s.scatter(na, ua, s=14, alpha=0.35, color="#555555", edgecolor="none")
        lo = min(float(na.min()), float(ua.min())) * 0.85
        hi = max(float(na.max()), float(ua.max())) * 1.15
        ax_s.plot([lo, hi], [lo, hi], "k--", lw=1.3, label="equal σ* line")
        ax_s.set_xscale("log"); ax_s.set_yscale("log")
        ax_s.set_xlabel("Network pair-margin threshold σ* (noise std)")
        ax_s.set_ylabel("Single-unit threshold σ* (noise std)")
        ax_s.set_title("%s\nBelow line: unit breaks down at lower noise (less robust)" % title_s, fontsize=9.6)
        ax_s.legend(fontsize=8.5, loc="upper left")

        ax_h = axes7[row_i, 1]
        rr = ua / na
        ax_h.hist(rr, bins=30, color="#8ECBC8", edgecolor="white")
        ax_h.axvline(1.0, color="black", ls="--", lw=1.4, label="ratio = 1")
        med_r = float(np.median(rr))
        ax_h.axvline(med_r, color=COLORS["vermillion"], lw=2, label="median = %.3f" % med_r)
        ax_h.set_xlabel("Ratio: unit σ* / network σ*  (<1 = unit less robust)")
        ax_h.set_ylabel("Number of measurable units")
        ax_h.set_title("Median ratio %.3f (IQR %.3f–%.3f); unit < net: %.1f%% (n=%d)" % (
            med_r, np.quantile(rr, 0.25), np.quantile(rr, 0.75), 100 * float(np.mean(ua < na)), len(rr)), fontsize=9.8)
        ax_h.legend(fontsize=8.5)
    fig7.tight_layout()
    save_fig(fig7, "fig07_threshold_scatter_ratio.png")
    plt.close(fig7)


if __name__ == "__main__":
    main()
