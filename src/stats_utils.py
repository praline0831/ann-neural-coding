# -*- coding: utf-8 -*-
"""Shared statistical utilities: CV readouts with train-fold threshold, ROC/AUC/d',
psychometric/neurometric threshold with jackknife CI, unclipped MM mutual information
with permutation null, and image-clustered confidence intervals.

Python 3.9 / numpy 2.x / scikit-learn 1.6 compatible.
"""
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
from scipy import optimize, stats as scipy_stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from config import LR_MAX_ITER, LR_THREADS, LR_TOL

LN2 = math.log(2.0)


def fit_scaler_lr(X, y, C=0.1):
    """Fit StandardScaler + LogisticRegression(lbfgs) with nonconvergence retry tracking."""
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    nonconv_total = 0
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_MAX_ITER, tol=LR_TOL)
        clf.fit(Xs, y)
    nonconv = sum(issubclass(w.category, ConvergenceWarning) for w in wlist)
    if nonconv > 0:
        # One retry with higher iteration budget; record total nonconverged attempts
        nonconv_total += nonconv
        with warnings.catch_warnings(record=True) as wlist2:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, tol=LR_TOL)
            clf.fit(Xs, y)
        nonconv_total += sum(issubclass(w.category, ConvergenceWarning) for w in wlist2)
    else:
        nonconv_total = 0
    return sc, clf, nonconv_total


def best_threshold_train(scores, labels01, crit_rule="balanced"):
    """Select threshold t maximizing balanced accuracy on TRAINING scores; predict score >= t.

    roc_curve thresholds follow sklearn's score >= threshold convention.
    """
    labels01 = np.asarray(labels01).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    fpr, tpr, thr = roc_curve(labels01, scores, drop_intermediate=False)
    j = int(np.argmax(tpr + (1.0 - fpr)))
    t = float(thr[j])
    if not np.isfinite(t):
        # Fallback finite midpoint between extreme scores
        t = float(np.median(scores))
    return t


def crossval_binary_readout(X, y01, groups, C=0.1, n_splits=5, fit_threshold=False):
    """5-fold GroupKFold binary readout with optional train-fold-learned threshold.

    Returns dict with out-of-fold per-sample:
      score: continuous decision score on test fold
      pred: binary prediction on test fold (threshold learned on train fold if fit_threshold else 0.0)
      n_nonconverged: count of nonconverged fits (0 expected after retry)
    """
    X = np.asarray(X, dtype=np.float64)
    y01 = np.asarray(y01).astype(int)
    scores_oof = np.zeros(len(y01), dtype=np.float64)
    pred_oof = np.zeros(len(y01), dtype=np.int64)
    nonconv_sum = 0
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y01, groups):
        sc, clf, nc = fit_scaler_lr(X[tr], y01[tr], C=C)
        nonconv_sum += nc
        s_tr = clf.decision_function(sc.transform(X[tr]))
        s_te = clf.decision_function(sc.transform(X[te]))
        scores_oof[te] = s_te
        t = best_threshold_train(s_tr, y01[tr]) if fit_threshold else 0.0
        pred_oof[te] = (s_te >= t).astype(int)
    return {"score": scores_oof, "pred": pred_oof, "n_nonconverged": nonconv_sum}


def crossval_multiclass_lr(X, y, groups, C=0.1, n_splits=5):
    """GroupKFold multiclass LogisticRegression -> out-of-fold class predictions and per-image correct."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    pred = np.full(len(y), -1, dtype=np.int64)
    nonconv_sum = 0
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        sc, clf, nc = fit_scaler_lr(X[tr], y[tr], C=C)
        nonconv_sum += nc
        pred[te] = clf.predict(sc.transform(X[te]))
    assert np.all(pred >= 0)
    return pred, nonconv_sum


def per_image_accuracy(pred, y_true, img_groups):
    """Mean correctness per unique base image (assumes img_groups 0..n_img-1 or arbitrary labels)."""
    u_g, inv = np.unique(img_groups, return_inverse=True)
    n_img = len(u_g)
    correct = (np.asarray(pred) == np.asarray(y_true)).astype(np.float64)
    sums = np.bincount(inv, weights=correct, minlength=n_img)
    cnts = np.bincount(inv, minlength=n_img).astype(np.float64)
    return sums / cnts


def roc_summary(pos_scores, neg_scores):
    """pos = preferred/A class scores, neg = null/B class scores. Returns AUC, two-sided AUC,
    best balanced accuracy in fixed and either sign, d_prime, and full ROC endpoints."""
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    y = np.r_[np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)]
    s = np.r_[pos, neg]
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    auc = float(roc_auc_score(y, s))
    best_fixed = float(np.max((tpr + 1.0 - fpr) / 2.0))
    # Flipped direction (observer uses negative weights)
    auc_flip = 1.0 - auc
    fpr2, tpr2, _ = roc_curve(y, -s, drop_intermediate=False)
    best_flip = float(np.max((tpr2 + 1.0 - fpr2) / 2.0))
    var_p = float(np.var(pos, ddof=1))
    var_n = float(np.var(neg, ddof=1))
    sd_pool = math.sqrt(0.5 * (var_p + var_n))
    dprime = float((np.mean(pos) - np.mean(neg)) / sd_pool) if sd_pool > 1e-12 else 0.0
    return {
        "auc": auc, "auc_flip": auc_flip, "auc_two_sided": max(auc, auc_flip),
        "best_correct_fixed_sign": best_fixed, "best_correct_flipped_sign": best_flip,
        "best_correct_two_sided": max(best_fixed, best_flip),
        "dprime": dprime,
        "fpr": fpr.tolist(), "tpr": tpr.tolist(),
    }


def dprime_only(pos, neg):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    sd_pool = math.sqrt(0.5 * (float(np.var(pos, ddof=1)) + float(np.var(neg, ddof=1))))
    return float((np.mean(pos) - np.mean(neg)) / sd_pool) if sd_pool > 1e-12 else 0.0


def threshold_sigma_loginterp(sigmas, pcs, crit=0.75):
    """Downward crossing of criterion; returns (sigma_star_or_None, status_code)."""
    s = np.asarray(sigmas, dtype=np.float64)
    p = np.asarray(pcs, dtype=np.float64)
    if p[0] < crit:
        return None, "below_crit_at_min_sigma"
    if p[-1] >= crit:
        return None, "never_below_crit"
    for i in range(len(s) - 1):
        if p[i] >= crit > p[i + 1]:
            x0, x1 = math.log10(s[i]), math.log10(s[i + 1])
            frac = (p[i] - crit) / (p[i] - p[i + 1])
            return float(10.0 ** (x0 + frac * (x1 - x0))), "interpolated"
    return None, "no_downward_segment"


def weibull_threshold(sigmas, pcs, crit=0.75, guess=0.5, lapse=0.02):
    """Fit Weibull psychometric function on log(sigma): psi(x)=guess+(1-guess-lapse)*(1-exp(-(x/alpha)^beta))
    via least squares (robust to binomial variance across evenly spaced log-sigma points)."""
    s = np.asarray(sigmas, dtype=np.float64)
    p = np.asarray(pcs, dtype=np.float64)
    xs = np.log10(s)

    def psi(x_log10, alpha_log10, beta):
        v = 10.0 ** (x_log10 - alpha_log10)  # (s / 10^alpha_log10)
        return guess + (1.0 - guess - lapse) * (1.0 - np.exp(-np.power(v, beta)))

    best = None
    for a0 in np.linspace(math.log10(s[0]), math.log10(s[-1]), 8):
        for b0 in (1.5, 3.0, 6.0):
            try:
                res = optimize.least_squares(
                    lambda ab: psi(xs, ab[0], ab[1]) - p,
                    x0=[a0, b0], bounds=([-4.0, 0.1], [2.0, 50.0]), max_nfev=500)
                cost = float(np.sum(res.fun ** 2))
                if best is None or cost < best[0]:
                    best = (cost, res.x)
            except Exception:
                continue
    if best is None:
        return None, "fit_failed"
    a_log, beta = best[1]
    # Solve psi(s*) = crit: 1 - exp(-v^beta) = (crit - guess)/(1 - guess - lapse)
    rhs = (crit - guess) / (1.0 - guess - lapse)
    if rhs <= 0 or rhs >= 1:
        return None, "crit_outside_range"
    v = (-math.log(1.0 - rhs)) ** (1.0 / beta)
    alpha_log = a_log - math.log10(v)
    return float(10.0 ** alpha_log), "weibull_ls"


def jackknife_sigma_curve_ci(sigmas, group_curves_full, group_curves_list, crit=0.75):
    """Compute threshold and jackknife CI from curves computed on full set and G leave-out sets.

    group_curves_full: pc curve list on full sample (for point estimate)
    group_curves_list: list of G pc curves, each computed leaving out group g (0..G-1)
    Returns dict.
    """
    st_full, status = threshold_sigma_loginterp(sigmas, group_curves_full, crit=crit)
    G = len(group_curves_list)
    leave_vals = []
    n_measurable = 0
    for pc_g in group_curves_list:
        st_g, st_code = threshold_sigma_loginterp(sigmas, pc_g, crit=crit)
        if st_g is not None and st_g > 0:
            leave_vals.append(math.log10(st_g))
            n_measurable += 1
    res = {
        "sigma_star": st_full, "status": status,
        "n_leaveout_measurable": n_measurable, "n_leaveout_total": G,
        "pc_curve": [float(x) for x in group_curves_full],
    }
    if st_full is not None and st_full > 0 and n_measurable >= max(5, G // 2):
        lv = np.asarray(leave_vals, dtype=np.float64)
        m_lv = len(lv)
        se_log = math.sqrt((m_lv - 1.0) / m_lv * float(np.sum((lv - lv.mean()) ** 2)))
        tc = float(scipy_stats.t.ppf(0.975, max(n_measurable - 1, 1)))
        l0 = math.log10(st_full)
        res["se_log10"] = float(se_log)
        res["ci95"] = [float(10.0 ** (l0 - tc * se_log)), float(10.0 ** (l0 + tc * se_log))]
    else:
        res["se_log10"] = None
        res["ci95"] = None
    return res


# ---------------- Entropy & Mutual Information (Miller-Madow, unclipped option) ----------------

def mi_mm_words(ids, labels, n_classes, n_patterns, clip=False):
    """Sparse exact Miller-Madow plug-in MI estimate. clip=False returns signed estimate."""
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

    tc = np.bincount(ids, minlength=n_patterns)
    tc_nz = tc[tc > 0].astype(np.float64)
    H_r = math.log2(n_total) - float(np.sum(tc_nz * np.log2(tc_nz))) / n_total
    if len(tc_nz) > 1:
        H_r += (len(tc_nz) - 1) / (2.0 * n_total * LN2)

    nc_safe = np.maximum(nc, 1.0)
    H_c = np.log2(nc_safe) - np.divide(sc, nc_safe)
    H_c = H_c + np.where(kc > 1, (kc - 1) / (2.0 * nc_safe * LN2), 0.0)
    valid = nc > 0
    H_rs = float(np.sum((nc[valid] / n_total) * H_c[valid]))
    val = H_r - H_rs
    return float(max(val, 0.0)) if clip else float(val)


def mi_permutation_null(ids, labels, n_classes, n_patterns, rng, n_perm=20, mode="label", groups_for_block=None):
    """Permutation null distribution of unclipped MM MI.

    mode='label': permute labels among samples (breaks label-word link). If groups_for_block provided,
    permute labels at the group level (permute per-group labels together) to preserve within-group clustering.
    """
    ids = np.asarray(ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    out = []
    if mode == "block":
        # groups_for_block: array of group id per sample; groups must have uniform label or labels list per group
        u_g = np.unique(groups_for_block)
        g_labels = np.array([labels[groups_for_block == g][0] for g in u_g])
        # map each sample's group index to permuted label
        g_to_idx = {int(g): i for i, g in enumerate(u_g)}
        sample_g_idx = np.array([g_to_idx[int(g)] for g in groups_for_block])
        for _ in range(n_perm):
            perm_l = rng.permutation(g_labels)
            lp = perm_l[sample_g_idx]
            out.append(mi_mm_words(ids, lp, n_classes, n_patterns, clip=False))
    else:
        for _ in range(n_perm):
            out.append(mi_mm_words(ids, rng.permutation(labels), n_classes, n_patterns, clip=False))
    return np.asarray(out, dtype=np.float64)


def _mm_entropy_from_counts(n):
    """Precompute count contributions to MM entropy for tables of total size n."""
    counts = np.arange(n + 1, dtype=np.float64)
    correction = 1.0 / (2.0 * LN2)
    terms = counts * np.log2(np.maximum(counts, 1.0)) - correction * (counts > 0)

    def entropy(table, axis=-1):
        return math.log2(n) - (terms[table].sum(axis=axis) + correction) / n

    return entropy


def class_mi_permutations(words, image_labels, n_patterns, rng, n_perm):
    """Signed MM MI, row 0 observed, then one shared image-label shuffle per row.

    Each column tests one unit or draw. Counts are pooled by image BEFORE
    changing labels, so repeated trials cannot split across classes.
    """
    n_features, n_images, trials = words.shape
    if np.shape(image_labels) != (n_images,):
        raise ValueError("Expected one class label per image")
    _, labels = np.unique(image_labels, return_inverse=True)
    labels = labels.ravel()
    n_classes = int(labels.max()) + 1
    permutations = np.stack([labels] + [rng.permutation(labels) for _ in range(n_perm)])
    # Matrix multiplication adds only integer counts. Use double above float32's exact range.
    n = n_images * trials
    dtype = np.float32 if n <= 2**24 else np.float64
    design = np.eye(n_classes, dtype=dtype)[permutations].transpose(0, 2, 1).reshape(-1, n_images)
    entropy = _mm_entropy_from_counts(n)
    h_label = entropy(np.bincount(labels) * trials)
    out = np.empty((n_perm + 1, n_features))
    offsets = np.arange(n_images)[:, None] * n_patterns
    for start in range(0, n_features, 64):
        block = words[start:start + 64]
        hist = np.stack([np.bincount((offsets + w).ravel(), minlength=n_images * n_patterns)
                         for w in block]).reshape(len(block), n_images, n_patterns)
        h_word = entropy(hist.sum(axis=1))
        pooled = design @ hist.transpose(1, 0, 2).reshape(n_images, -1).astype(dtype)
        joint = pooled.reshape(n_perm + 1, n_classes, len(block), n_patterns).astype(np.intp)
        out[:, start:start + len(block)] = h_word + h_label - entropy(joint, axis=(1, 3))
    return out


def image_mi_permutations(words, n_patterns, rng, n_perm):
    """Shared trial-level shuffles of image identity, preserving trials per ID.

    A permutation of entire IDs would only rename the stimuli and leave MI unchanged.
    As for class MI, row 0 contains the observed values for all draws.
    """
    n_draws, n_images, trials = words.shape
    labels = np.repeat(np.arange(n_images), trials)
    rows = np.ascontiguousarray(words.reshape(n_draws, -1), dtype=np.intp)
    entropy = _mm_entropy_from_counts(labels.size)
    h_label = entropy(np.bincount(labels))
    h_word = entropy(np.stack([np.bincount(w, minlength=n_patterns) for w in rows]))
    out = np.empty((n_perm + 1, n_draws))
    for b in range(n_perm + 1):
        offsets = (labels if b == 0 else rng.permutation(labels)) * n_patterns
        for j, w in enumerate(rows):
            joint = np.bincount(offsets + w, minlength=n_images * n_patterns)
            out[b, j] = h_word[j] + h_label - entropy(joint)
    return out


def permutation_p(values):
    """One-sided Monte Carlo p per column, including the observation and ties."""
    values = np.asarray(values)
    if len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("Expected an observation and finite permutation statistics")
    # A different order of summation may perturb equal entropy estimates.
    return (1 + np.count_nonzero(values[1:] >= values[0] - 1e-12, axis=0)) / len(values)


def zero_separated_4bin_ids(x):
    """Quantile bins separating zero when its fraction is at least 0.20.

    If fraction of exact zeros >= 0.20: bin 0 = exact zero, positive values split into 3 quantile
    bins of positive part (or fewer unique edges if ties). Otherwise standard 4 marginal quantile
    bins with side='left' and bin 0 receiving exact zeros naturally when quantiles > 0.
    """
    x = np.asarray(x, dtype=np.float64)
    if (x == 0).mean() >= 0.2:
        pos = x[x > 0]
        if len(pos) > 10:
            edges = np.unique(np.quantile(pos, [1.0 / 3.0, 2.0 / 3.0]))
        else:
            edges = np.unique(np.quantile(pos, [0.5])) if len(pos) > 0 else np.array([])
        ids = np.where(x == 0, 0, 1 + np.searchsorted(edges, x, side="left"))
        npat = len(edges) + 2
        return ids.astype(np.int64), npat
    edges = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
    ids = np.searchsorted(edges, x, side="left")
    return ids.astype(np.int64), len(edges) + 1


# ---------------- Image-level confidence intervals ----------------

def paired_t_ci(diff_per_image):
    d = np.asarray(diff_per_image, dtype=np.float64)
    n = len(d)
    m = float(np.mean(d))
    if n < 2:
        return m, m, m
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    tc = float(scipy_stats.t.ppf(0.975, n - 1))
    return m, m - tc * se, m + tc * se


def cluster_boot_diff_ci(per_im_a, per_im_b, n_boot=1000, seed=0):
    """Paired cluster bootstrap CI for mean(a - b) over base images (resample images together)."""
    a = np.asarray(per_im_a, dtype=np.float64).ravel()
    b = np.asarray(per_im_b, dtype=np.float64).ravel()
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float(np.mean(a - b)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ---------------- Signal / Noise correlations ----------------

def signal_corr_matrix(T):
    """Correlation between rows of class-tuning matrix T (units x classes)."""
    T = np.asarray(T, dtype=np.float64)
    sd = T.std(axis=1)
    ok = sd > 1e-12
    Z = np.zeros_like(T)
    Z[ok] = (T[ok] - T[ok].mean(axis=1, keepdims=True)) / sd[ok, None]
    return Z @ Z.T / T.shape[1], ok


def noise_corr_pairwise(arr, min_sd=1e-8):
    """Average per-image correlation over images where both units have trial sd > min_sd.

    arr: (n_img, T, U). Returns (nc_matrix, frac_images_valid_matrix).
    """
    n_img, T, U = arr.shape
    num = np.zeros((U, U), dtype=np.float64)
    den = np.zeros((U, U), dtype=np.float64)
    for i in range(n_img):
        X = arr[i] - arr[i].mean(axis=0, keepdims=True)
        sd = X.std(axis=0, ddof=1)
        ok = sd > min_sd
        Z = np.zeros_like(X)
        Z[:, ok] = X[:, ok] / sd[ok]
        C = (Z.T @ Z) / (T - 1)
        oo = np.outer(ok, ok)
        num += C * oo
        den += oo
    nc = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return nc, den / float(n_img)


def safe_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


# ---------------- Plot styling ----------------

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    serif_first = "DejaVu Serif"
    for cand in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"):
        if cand in available:
            serif_first = cand
            break
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [serif_first, "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "figure.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.7,
        "lines.linewidth": 1.9,
        "savefig.dpi": 200,
    })
    return plt


def save_fig(fig, filename):
    """Save PNG plus vector PDF (embedded TrueType) and editable-text SVG."""
    from config import FIG_DIR
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    return out


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json(path, obj):
    """Write strict valid JSON (allow_nan=False; non-finite floats converted to null)."""
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    txt = json.dumps(_json_safe(obj), indent=2, allow_nan=False)
    tmp.write_text(txt, encoding="utf-8")
    os.replace(str(tmp), str(p))
