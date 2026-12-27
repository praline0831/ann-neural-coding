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
  * Exclude noisy images from clean fitting. Split noisy data by original image,
    stratified by class, once for all noise levels, units and readouts.
  * Select one unit by training AUC at sigma=0.02. At each sigma, fit criteria
    and population weights on training images. Report held-out performance.
  * threshold sigma* = input noise level where performance crosses 0.75 (log-interpolated).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from analyze_basics import CLASSES

PAIR = (3, 5)                       # cat vs dog: the classic CIFAR-10 confusion pair
SIGMA_FILES = {0.01: "noisy_s001.npz", 0.02: "noisy_s002.npz", 0.03: "noisy_s003.npz",
               0.05: "noisy_s005.npz", 0.1: "noisy.npz",
               0.2: "noisy_s02.npz", 0.3: "noisy_s03.npz", 0.4: "noisy_s04.npz"}
SIGMAS = sorted(SIGMA_FILES)
SIGMA_SEL = 0.02                    # anchor for best-unit selection
CRIT = 0.75
SPLIT_SEED = 42


def unit_roc(pos, neg):
    """ROC for scores oriented so larger values favor the positive class."""
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return roc_curve(y, np.r_[pos, neg], drop_intermediate=False)


def fit_criterion(pos, neg):
    """Maximize training balanced accuracy, breaking ties at the largest finite score."""
    fpr, tpr, thresholds = unit_roc(pos, neg)
    # The all-negative endpoint ties the all-positive one, so a finite maximizer exists.
    # Compare counts with a common denominator so rounding cannot break a tie.
    hits = np.rint(tpr[1:] * len(pos))
    false_alarms = np.rint(fpr[1:] * len(neg))
    idx = 1 + np.argmax(hits * len(neg) - false_alarms * len(pos))
    return float(thresholds[idx])


def test_accuracy(pos, neg, criterion):
    return float(((pos >= criterion).mean() + (neg < criterion).mean()) / 2)


def dprime(pos, neg):
    s = np.sqrt(0.5 * (np.var(pos, ddof=1) + np.var(neg, ddof=1)))
    return float((np.mean(pos) - np.mean(neg)) / s) if s > 1e-12 else 0.0


def threshold_sigma(sigmas, pc, crit=CRIT):
    """First log-sigma where pc crosses crit downward; None if censored either way."""
    s, p = np.asarray(sigmas, float), np.asarray(pc, float)
    if p[0] < crit:
        return None          # already below criterion at the mildest noise
    for i in range(len(s) - 1):
        if p[i] >= crit > p[i + 1]:
            x0, x1 = np.log10(s[i]), np.log10(s[i + 1])
            return float(10 ** (x0 + (p[i] - crit) / (p[i] - p[i + 1]) * (x1 - x0)))
    return None


def image_labels(d):
    """Per-image labels aligned with align_trials output (sorted by image id)."""
    tr, img, lab = d["trial_idx"], d["image_idx"], d["labels"]
    i0 = np.flatnonzero(tr == 0)
    ids, labs = img[i0], lab[i0]
    return labs[np.argsort(ids, kind="stable")]


def evaluation_split(clean, data):
    """Masks for clean fitting and noisy testing, shared by SDT and ten-class decoding."""
    ref = data[SIGMA_SEL]
    img, tr, y = ref["image_idx"], ref["trial_idx"], ref["labels"]
    for sigma, d in data.items():
        for key, expected in (("image_idx", img), ("trial_idx", tr), ("labels", y)):
            if not np.array_equal(d[key], expected):
                raise ValueError(f"{key} mismatch at sigma={sigma}")

    ids, first, inverse = np.unique(img, return_index=True, return_inverse=True)
    labels = y[first]
    trials = int(tr.max()) + 1
    if not np.array_equal(y, labels[inverse]):
        raise ValueError("Inconsistent labels for the same image")
    if tr.min() < 0 or not np.array_equal(np.sort(inverse * trials + tr), np.arange(len(ids) * trials)):
        raise ValueError("Expected one row per image and trial")

    clean_fit = ~np.isin(clean["image_idx"], ids)
    clean_counts = np.bincount(clean["labels"][clean_fit], minlength=len(CLASSES))
    if np.any(clean_counts == 0):
        raise ValueError("No independent clean examples for at least one class")
    train_ids, test_ids = train_test_split(ids, test_size=0.5, stratify=labels,
                                           random_state=SPLIT_SEED)
    test = np.isin(img, test_ids)
    summary = {
        "seed": SPLIT_SEED, "trials_per_image": trials,
        "clean_excluded": int((~clean_fit).sum()), "clean_fit": int(clean_fit.sum()),
        "clean_fit_per_class": clean_counts.tolist(),
        "noisy_train": len(train_ids), "noisy_test": len(test_ids),
        "train_per_class": np.bincount(labels[~test[first]]).tolist(),
        "test_per_class": np.bincount(labels[test[first]]).tolist(),
    }
    return clean_fit, test, summary


def population_accuracy(arr, train, test):
    """Fit a diagonal linear discriminant and its cutoff only on the training trials."""
    a, b = PAIR
    pos = arr[train[a]].astype(np.float64)
    neg = arr[train[b]].astype(np.float64)
    w = (pos.mean(0) - neg.mean(0)) / (0.5 * (pos.var(0) + neg.var(0)) + 1e-9)
    criterion = fit_criterion(pos @ w, neg @ w)
    pc = test_accuracy(arr[test[a]] @ w, arr[test[b]] @ w, criterion)
    return pc, criterion


def net_pair_pc(logits, test, pair):
    """Fixed network readout on exactly the two test sets used by the unit."""
    a, b = pair
    pos = logits[test[a], a] - logits[test[a], b]
    neg = logits[test[b], a] - logits[test[b], b]
    return test_accuracy(pos, neg, 0.0)


def main():
    root = Path(__file__).resolve().parents[1]
    clean = np.load(root / "activations" / "clean.npz")
    data = {s: np.load(root / "activations" / SIGMA_FILES[s]) for s in SIGMAS}
    clean_fit, heldout, split = evaluation_split(clean, data)
    y = data[SIGMA_SEL]["labels"]
    train = [np.flatnonzero((y == c) & ~heldout) for c in range(len(CLASSES))]
    test = [np.flatnonzero((y == c) & heldout) for c in range(len(CLASSES))]
    A, B = PAIR
    res = {"pair": [CLASSES[A], CLASSES[B]], "crit": CRIT, "sigma_grid": SIGMAS,
           "split": split, "net_acc10": {}, "net_pair_pc": {}, "unit_curve": {},
           "pop_layer3": {}, "pop_pool": {}, "train_criteria": {},
           "unit_thresholds": {}, "net_thresholds": {}}

    # Clean tuning and score direction are independent of both noisy subsets.
    yc, a3 = clean["labels"][clean_fit], clean["layer3"][clean_fit].astype(np.float64)
    tuning = np.stack([a3[yc == c].mean(0) for c in range(len(CLASSES))], axis=1)
    pref, null = tuning.argmax(1), tuning.argmin(1)
    cand = np.flatnonzero(np.isin(pref, PAIR))
    if not len(cand):
        raise ValueError("No layer3 units prefer either class")
    sign = np.where(pref == A, 1, -1)
    sel = data[SIGMA_SEL]["layer3"]
    auc_sel = []
    for u in cand:
        fpr, tpr, _ = unit_roc(sign[u] * sel[train[A], u], sign[u] * sel[train[B], u])
        auc_sel.append(float(np.trapezoid(tpr, fpr)))
    u_star = int(cand[np.argmax(auc_sel)])
    direction = int(sign[u_star])
    res["best_unit"] = {"layer": "layer3", "unit": u_star, "pref_class": CLASSES[pref[u_star]],
                        "score_sign": direction, "selection_sigma": SIGMA_SEL,
                        "train_auc": max(auc_sel), "n_pref_pair_units": len(cand)}

    roc_store = {}
    unit_curves = [[] for _ in pref]
    pairs = [(int(a), int(b)) for a, b in zip(pref, null)]
    net_curves = {pair: [] for pair in sorted(set(pairs)) if pair[0] != pair[1]}
    for s in SIGMAS:
        d, key = data[s], str(s)
        arr3, logits = d["layer3"], d["logits"]
        score = direction * arr3[:, u_star]
        cutoff = fit_criterion(score[train[A]], score[train[B]])
        pos, neg = score[test[A]], score[test[B]]
        fpr, tpr, _ = unit_roc(pos, neg)
        roc_store[s] = fpr, tpr
        pc = test_accuracy(pos, neg, cutoff)
        res["unit_curve"][key] = {"accuracy": pc, "auc": float(np.trapezoid(tpr, fpr)),
                                  "dprime": dprime(pos, neg)}
        res["net_acc10"][key] = float((logits[heldout].argmax(1) == y[heldout]).mean())
        res["net_pair_pc"][key] = net_pair_pc(logits, test, PAIR)
        res["train_criteria"][key] = {"unit": cutoff}
        for name, arr in (("layer3", arr3), ("pool", d["pool"])):
            acc, criterion = population_accuracy(arr, train, test)
            res["pop_" + name][key] = acc
            res["train_criteria"][key][name] = criterion

        # Same partitions for every preferred vs least-preferred pair in Fig 7.
        for u, (a, b) in enumerate(pairs):
            if a == b:
                continue
            cutoff = fit_criterion(arr3[train[a], u], arr3[train[b], u])
            unit_curves[u].append(test_accuracy(arr3[test[a], u], arr3[test[b], u], cutoff))
        for pair, curve in net_curves.items():
            curve.append(net_pair_pc(logits, test, pair))
        print(f"sigma={s:.2f}  net10={res['net_acc10'][key]:.3f}  "
              f"net_pair={res['net_pair_pc'][key]:.3f}  unit={pc:.3f}  "
              f"pop_l3={res['pop_layer3'][key]:.3f}  pop_pool={res['pop_pool'][key]:.3f}")

    thresholds = {name: threshold_sigma(SIGMAS, [res[name][str(s)] for s in SIGMAS])
                  for name in ("net_pair_pc", "pop_layer3", "pop_pool")}
    thresholds["unit"] = threshold_sigma(SIGMAS, [res["unit_curve"][str(s)]["accuracy"] for s in SIGMAS])
    res["pair_thresholds"] = thresholds

    # ---------- Fig 5: ROC of the best unit ----------
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(SIGMAS)))
    for c, s in zip(cmap, SIGMAS):
        fpr, tpr = roc_store[s]
        auc = res["unit_curve"][str(s)]["auc"]
        ax.plot(fpr, tpr, color=c, lw=1.6, label=f"σ={s:g}   AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("False alarm rate  ·  P(predict cat | dog)")
    ax.set_ylabel("Hit rate  ·  P(predict cat | cat)")
    ax.set_title(f"Fig 5. Held-out ROC of layer3 unit #{u_star}\n"
                 f"Cat vs dog   ·   Unit selected on training images at σ = {SIGMA_SEL}")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig5_roc_by_noise.png", dpi=150)
    plt.close(fig)

    # ---------- Fig 6: neurometric vs psychometric ----------
    fig, ax = plt.subplots(figsize=(7.1, 5))
    ax.plot(SIGMAS, [res["net_pair_pc"][str(s)] for s in SIGMAS], "o-", color="k",
            lw=2, label="Network")
    ax.plot(SIGMAS, [res["unit_curve"][str(s)]["accuracy"] for s in SIGMAS], "s-",
            color="crimson", label=f"Selected unit #{u_star}")
    ax.plot(SIGMAS, [res["pop_layer3"][str(s)] for s in SIGMAS], "D-",
            color="seagreen", label=f"Linear readout, layer3 ({len(pref)} units)")
    ax.plot(SIGMAS, [res["pop_pool"][str(s)] for s in SIGMAS], "^-",
            color="royalblue", label="Linear readout, pool")
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.axhline(CRIT, color="gray", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(SIGMAS, labels=[f"{s:g}" for s in SIGMAS], fontsize=8)
    ax.set_ylim(0.42, 1.02)
    ax.set_xlabel("input noise σ")
    ax.set_ylabel("Held-out accuracy (cat vs dog)")
    ax.set_title("Fig 6. Neurometric and psychometric curves\n"
                 "Same test images at every σ   ·   Dashed line at 75% correct")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig6_neurometric_psychometric.png", dpi=150)
    plt.close(fig)

    # ---------- Fig 7: unit thresholds vs network thresholds ----------
    counts = {"same_class": 0, "below_at_start": 0, "no_crossing": 0, "network_unmeasurable": 0}
    net_sigma = {p: threshold_sigma(SIGMAS, curve) for p, curve in net_curves.items()}
    for u, (pair, curve) in enumerate(zip(pairs, unit_curves)):
        if not curve:
            counts["same_class"] += 1
            continue
        st = threshold_sigma(SIGMAS, curve)
        if st is None:
            counts["below_at_start" if curve[0] < CRIT else "no_crossing"] += 1
            continue
        sn = net_sigma[pair]
        if sn is None:
            counts["network_unmeasurable"] += 1
            continue
        names = [CLASSES[c] for c in pair]
        res["unit_thresholds"][f"unit{u}"] = {"pair": names, "unit_sigma": st, "net_sigma": sn}
        res["net_thresholds"]["-vs-".join(names)] = sn

    # No horizontal jitter: points must stay on the correct side of the identity line.
    points = list(res["unit_thresholds"].values())
    xs = np.array([p["net_sigma"] for p in points])
    ys = np.array([p["unit_sigma"] for p in points])
    counts.update(measurable=len(points), lower=int((ys < xs).sum()), higher=int((ys > xs).sum()),
                  equal=int((ys == xs).sum()))
    res["threshold_counts"] = counts
    fig, ax = plt.subplots(figsize=(6.3, 5.8))
    for mask, label, color in [(ys < xs, "Lower", "#236892"), (ys > xs, "Higher", "#b85223"),
                               (ys == xs, "Equal", "gray")]:
        if mask.any():
            ax.scatter(xs[mask], ys[mask], s=18, alpha=0.6, color=color, edgecolor="none",
                       label=f"{label} unit threshold (n={mask.sum()})")
    if points:
        lo = min(xs.min(), ys.min()) * 0.85
        hi = max(xs.max(), ys.max()) * 1.1
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.legend(fontsize=9, loc="upper left")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Network threshold σ*")
    ax.set_ylabel("Single-unit threshold σ*")
    ax.set_title(f"Fig 7. Held-out noise thresholds in layer3\n"
                 f"{len(points)} of {len(pref)} units with measurable paired thresholds")
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig7_thresholds_scatter.png", dpi=150)
    plt.close(fig)

    (root / "activations" / "sdt_results.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    print("Selected unit:", res["best_unit"])
    print("Cat vs dog thresholds:", thresholds)
    print("Threshold counts:", counts)
    print("figures -> fig5/6/7, stats -> activations/sdt_results.json")


if __name__ == "__main__":
    main()
