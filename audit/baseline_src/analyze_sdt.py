# -*- coding: utf-8 -*-
"""
L4 project, step 3 (week 2): Signal Detection Theory on artificial neurons —
the ANN analogue of the deck's Britten, Shadlen, Newsome & Movshon (1992) case study.

  Fig 5: ROC curves of one artificial neuron at several input-noise levels   (deck: 4B)
  Fig 6: neurometric curves (best unit, population pooling) vs the network's
         own psychometric curve                                              (deck: 4C)
  Fig 7: single-unit threshold vs network threshold, per preferred-null pair
         (deck: "Single Neuron's Performance Matches Behaviour")

Method notes:
  * samples for one class = (image, trial) pairs: each noisy presentation is one "trial",
    exactly like repeated random-dot stimuli in Britten et al.
  * per-unit ROC is parameter-free; the population decoder (sum of z-scored unit responses,
    i.e. linear readout) is fit on the even-image half and evaluated on the odd half.
  * criterion-free performance = max over criterion of (hit + correct-rejection)/2.
  * threshold sigma* = input noise level where performance crosses 0.75 (log-interpolated).
  * the "best unit" is selected at the mildest noise (sigma=0.02) among layer3 units whose
    preferred class is in the discriminated pair — the analogue of a direction-tuned MT neuron.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from analyze_basics import align_trials

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
PAIR = (3, 5)                       # cat vs dog: the classic CIFAR-10 confusion pair
SIGMA_FILES = {0.01: "noisy_s001.npz", 0.02: "noisy_s002.npz", 0.03: "noisy_s003.npz",
               0.05: "noisy_s005.npz", 0.1: "noisy.npz",
               0.2: "noisy_s02.npz", 0.3: "noisy_s03.npz", 0.4: "noisy_s04.npz"}
SIGMAS = sorted(SIGMA_FILES)
SIGMA_SEL = 0.02                    # anchor for best-unit selection
CRIT = 0.75


def unit_roc(pos, neg):
    """pos/neg: 1-D score arrays. Returns (best_correct, auc, fpr, tpr)."""
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sc = np.r_[pos, neg]
    fpr, tpr, _ = roc_curve(y, sc)
    best = float(np.max((tpr + 1.0 - fpr) / 2.0))
    auc = float(np.trapezoid(tpr, fpr))
    return best, auc, fpr, tpr


def dprime(pos, neg):
    s = np.sqrt(0.5 * (np.var(pos, ddof=1) + np.var(neg, ddof=1)))
    return float((np.mean(pos) - np.mean(neg)) / s) if s > 1e-12 else 0.0


def threshold_sigma(sigmas, pc, crit=CRIT):
    """First log-sigma where pc crosses crit downward; None if censored either way."""
    s, p = np.asarray(sigmas, float), np.asarray(pc, float)
    if p[-1] >= crit:
        return None          # never breaks down within the scanned range
    if p[0] < crit:
        return None          # already below criterion at the mildest noise
    for i in range(len(s) - 1):
        if p[i] >= crit > p[i + 1]:
            x0, x1 = np.log10(s[i]), np.log10(s[i + 1])
            return float(10 ** (x0 + (p[i] - crit) / (p[i] - p[i + 1]) * (x1 - x0)))
    return None


def class_trials(arr, labels_img, c):
    """(n_img, trials, units) slice for images of class c -> (n_img*trials, units)."""
    return arr[labels_img == c].reshape(-1, arr.shape[2])


def image_labels(d):
    """Per-image labels aligned with align_trials output (sorted by image id)."""
    tr, img, lab = d["trial_idx"], d["image_idx"], d["labels"]
    i0 = np.flatnonzero(tr == 0)
    ids, labs = img[i0], lab[i0]
    return labs[np.argsort(ids, kind="stable")]


def image_ids(d):
    return np.sort(np.unique(d["image_idx"]))


def population_score(arr, labels_img, cls_pair, img_ids):
    """Fit linear readout on even-image half, return held-out (odd-half) scores.
    arr: (n_img, trials, units); labels_img/img_ids: per-image, aligned with arr axis 0."""
    A, B = cls_pair
    mA, mB = labels_img == A, labels_img == B
    pos, neg = arr[mA], arr[mB]                               # (n_img, trials, units)
    evenA = (img_ids[mA] % 2 == 0)
    evenB = (img_ids[mB] % 2 == 0)
    p_tr, n_tr = pos[evenA].reshape(-1, arr.shape[2]), neg[evenB].reshape(-1, arr.shape[2])
    muA, muB = p_tr.mean(0), n_tr.mean(0)
    va, vb = p_tr.var(0), n_tr.var(0)
    w = (muA - muB) / (0.5 * (va + vb) + 1e-9)
    return pos[~evenA].reshape(-1, arr.shape[2]) @ w, neg[~evenB].reshape(-1, arr.shape[2]) @ w


def net_pair_pc(d, pair):
    """Network's own restricted-choice accuracy on the pair (all trials)."""
    A, B = pair
    y, lg = d["labels"], d["logits"]
    sel = (y == A) | (y == B)
    pred = np.array([A, B])[lg[sel][:, [A, B]].argmax(1)]
    return float((pred == y[sel]).mean())


def main():
    root = Path(__file__).resolve().parents[1]
    data = {s: np.load(root / "activations" / SIGMA_FILES[s]) for s in SIGMAS}
    ref = data[0.1]["image_idx"]
    for s in SIGMAS:
        assert np.array_equal(data[s]["image_idx"], ref), f"image subset mismatch at sigma={s}"
    meta = json.loads((root / "activations" / "meta.json").read_text())
    U3 = len(meta["unit_idx"]["layer3"])

    A, B = PAIR
    res = {"pair": [CLASSES[A], CLASSES[B]], "crit": CRIT, "sigma_grid": SIGMAS,
           "net_acc10": {}, "net_pair_pc": {}, "unit_curve": {}, "pop_layer3": {},
           "pop_pool": {}, "unit_thresholds": {}, "net_thresholds": {}}

    # ---------- class preference of every layer3 unit (from the clean pass) ----------
    clean = np.load(root / "activations" / "clean.npz")
    yc = clean["labels"]
    A3 = clean["layer3"]
    T = np.stack([A3[yc == c].mean(0) for c in range(10)], axis=1)   # (units, classes)
    pref, null = T.argmax(1), T.argmin(1)
    n_pref_pair = int(np.isin(pref, [A, B]).sum())
    print(f"layer3 units preferring cat or dog: {n_pref_pair}/{U3}")

    # ---------- best unit: cat/dog-preferring, strongest AUC at mildest noise ----------
    arr_sel = align_trials(data[SIGMA_SEL], "layer3")
    y_sel = image_labels(data[SIGMA_SEL])
    pos_sel = class_trials(arr_sel, y_sel, A)
    neg_sel = class_trials(arr_sel, y_sel, B)
    cand = np.flatnonzero(np.isin(pref, [A, B]))
    cand = cand if len(cand) else np.arange(U3)
    auc_sel = np.array([unit_roc(pos_sel[:, i], neg_sel[:, i])[1] for i in cand])
    u_star = int(cand[int(np.argmax(auc_sel))])
    top5 = np.argsort(auc_sel)[::-1][:5]
    print("top-5 cat/dog-preferring units by AUC@sigma=0.02:",
          [(int(cand[i]), round(float(auc_sel[i]), 3), CLASSES[int(pref[cand[i]])]) for i in top5])
    res["best_unit"] = {"layer": "layer3", "unit": u_star,
                        "pref_class": CLASSES[int(pref[u_star])],
                        "auc_at_sigma_sel": float(auc_sel.max()),
                        "n_pref_pair_units": n_pref_pair}

    # ---------- per-sigma curves ----------
    roc_store = {}
    for s in SIGMAS:
        d = data[s]
        arr3 = align_trials(d, "layer3")
        arrp = align_trials(d, "pool")
        yimg = image_labels(d)
        ids_img = image_ids(d)
        pos3, neg3 = class_trials(arr3, yimg, A), class_trials(arr3, yimg, B)
        bc, auc, fpr, tpr = unit_roc(pos3[:, u_star], neg3[:, u_star])
        res["unit_curve"][str(s)] = {"best_correct": bc, "auc": auc,
                                     "dprime": dprime(pos3[:, u_star], neg3[:, u_star])}
        res["net_acc10"][str(s)] = float((d["logits"].argmax(1) == d["labels"]).mean())
        res["net_pair_pc"][str(s)] = net_pair_pc(d, PAIR)
        sp, sn = population_score(arr3, yimg, PAIR, ids_img)
        res["pop_layer3"][str(s)] = unit_roc(sp, sn)[0]
        sp, sn = population_score(arrp, yimg, PAIR, ids_img)
        res["pop_pool"][str(s)] = unit_roc(sp, sn)[0]
        step = max(1, len(fpr) // 200)
        roc_store[s] = (fpr[::step], tpr[::step])
        print(f"sigma={s:.2f}  net10={res['net_acc10'][str(s)]:.3f}  "
              f"net_pair={res['net_pair_pc'][str(s)]:.3f}  unit*={bc:.3f}  "
              f"pop_l3={res['pop_layer3'][str(s)]:.3f}  pop_pool={res['pop_pool'][str(s)]:.3f}")

    # ---------- Fig 5: ROC of the best unit ----------
    fig, ax = plt.subplots(figsize=(5, 5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(SIGMAS)))
    for c, s in zip(cmap, SIGMAS):
        fpr, tpr = roc_store[s]
        ax.plot(fpr, tpr, color=c, lw=1.6, label=f"σ={s:g}")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("P(r ≥ crit | dog)  — false alarm")
    ax.set_ylabel("P(r ≥ crit | cat)  — hit")
    ax.set_title(f"Fig 5. ROC of one layer3 neuron (unit #{u_star}, "
                 f"prefers {CLASSES[int(pref[u_star])]})\ncat vs dog, by input noise")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig5_roc_by_noise.png", dpi=150)
    plt.close(fig)

    # ---------- Fig 6: neurometric vs psychometric ----------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(SIGMAS, [res["net_pair_pc"][str(s)] for s in SIGMAS], "o-", color="k",
            lw=2, label="network behaviour (psychometric)")
    ax.plot(SIGMAS, [res["unit_curve"][str(s)]["best_correct"] for s in SIGMAS], "s-",
            color="crimson", label=f"best single unit #{u_star}")
    ax.plot(SIGMAS, [res["pop_layer3"][str(s)] for s in SIGMAS], "D-",
            color="seagreen", label="population, layer3 (512 u, linear readout)")
    ax.plot(SIGMAS, [res["pop_pool"][str(s)] for s in SIGMAS], "^-",
            color="royalblue", label="population, pooled features (64 d)")
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.axhline(CRIT, color="gray", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(SIGMAS, labels=[f"{s:g}" for s in SIGMAS], fontsize=8)
    ax.set_ylim(0.42, 1.02)
    ax.set_xlabel("input noise σ")
    ax.set_ylabel("proportion correct (cat vs dog)")
    ax.set_title("Fig 6. Neurometric vs psychometric (Britten-style, ANN version)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig6_neurometric_psychometric.png", dpi=150)
    plt.close(fig)

    # ---------- Fig 7: unit thresholds vs network thresholds ----------
    unit_pts = []            # ((pref, null), unit_sigma_star, net_sigma_star)
    n_low = n_high = 0
    arr3_by_sigma = {s: align_trials(data[s], "layer3") for s in SIGMAS}
    yimg_by_sigma = {s: image_labels(data[s]) for s in SIGMAS}
    for u in range(U3):
        pair = (int(pref[u]), int(null[u]))
        if pair[0] == pair[1]:
            continue
        curve = []
        for s in SIGMAS:
            a3, yi = arr3_by_sigma[s], yimg_by_sigma[s]
            pos = a3[yi == pair[0]][:, :, u].reshape(-1)
            neg = a3[yi == pair[1]][:, :, u].reshape(-1)
            curve.append(unit_roc(pos, neg)[0])
        st = threshold_sigma(SIGMAS, curve)
        if st is None:
            n_high += curve[-1] >= CRIT
            n_low += curve[-1] < CRIT
            continue
        net_curve = [net_pair_pc(data[s], pair) for s in SIGMAS]
        sn = threshold_sigma(SIGMAS, net_curve)
        if sn is None:
            continue
        unit_pts.append((pair, st, sn))
        res["unit_thresholds"][f"unit{u}"] = {"pair": [CLASSES[pair[0]], CLASSES[pair[1]]],
                                              "unit_sigma": st, "net_sigma": sn}
    for pair in sorted(set(p[0] for p in unit_pts)):
        curve = [net_pair_pc(data[s], pair) for s in SIGMAS]
        sn = threshold_sigma(SIGMAS, curve)
        if sn is not None:
            res["net_thresholds"][f"{CLASSES[pair[0]]}-vs-{CLASSES[pair[1]]}"] = sn

    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    rng = np.random.default_rng(0)
    pair_list = [p[0] for p in unit_pts]
    xs = np.array([p[2] for p in unit_pts])
    ys = np.array([p[1] for p in unit_pts])
    jit = 1 + rng.uniform(-0.03, 0.03, len(xs))
    ax.scatter(xs * jit, ys, s=12, color="lightgray", edgecolor="none", label="single units")
    lo = min(xs.min(), ys.min()) * 0.85
    hi = max(xs.max(), ys.max()) * 1.15
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="identity")
    for pair in sorted(set(pair_list)):
        m = np.array([q == pair for q in pair_list])
        if m.sum() >= 10:
            ax.scatter(np.median(xs[m]), np.median(ys[m]), s=95, zorder=5,
                       edgecolor="k", lw=0.8,
                       label=f"{CLASSES[pair[0]]} vs {CLASSES[pair[1]]} (n={int(m.sum())})")
    ax.set_xlabel("network psychometric threshold σ*")
    ax.set_ylabel("single-unit neurometric threshold σ*")
    ax.set_title(f"Fig 7. Unit vs network threshold (layer3, {len(unit_pts)} measurable units;\n"
                 f"{n_low} too weak, {n_high} never break down)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig7_thresholds_scatter.png", dpi=150)
    plt.close(fig)

    (root / "activations" / "sdt_results.json").write_text(json.dumps(res, indent=2))
    print(f"best unit: layer3 #{u_star} (prefers {CLASSES[int(pref[u_star])]}, "
          f"AUC@σ={SIGMA_SEL}={auc_sel.max():.3f})")
    print(f"measurable unit thresholds: {len(unit_pts)}  (too weak: {n_low}, never break down: {n_high})")
    print("figures -> fig5/6/7, stats -> activations/sdt_results.json")


if __name__ == "__main__":
    main()
