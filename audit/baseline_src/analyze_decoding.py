# -*- coding: utf-8 -*-
"""
L4 project, step 6: population decoding of the stimulus class from artificial-neuron
responses — the deck's Decoding module (Winner-Take-All, center-of-mass, MLE /
template matching; deck p39-47), applied to the CIFAR-10 ResNet-20 activations.

  Fig 12: decoding accuracy vs input noise — pooled features (64d)
  Fig 13: decoding accuracy vs input noise — layer3 (512u)
  Fig 14: MLE decoding accuracy by layer, at sigma=0.01 and sigma=0.1

Decoders (templates f_i(s) estimated on the clean pass, evaluated on noisy trials):
  * WTA : argmax unit -> its preferred class
  * COM : center-of-mass  shat = sum_i r_i * onehot(pref_i)        (deck p44)
  * MLE : template matching  argmax_s sum_i r_i log f_i(s)         (deck p45-46)
Baseline: the network's own logits (its fixed readout).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_basics import align_trials
from analyze_sdt import SIGMA_FILES, SIGMAS, image_labels

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
LAYERS = ["relu", "layer1", "layer2", "layer3", "pool"]
MIN_MEAN = 1e-4


def build_templates(clean, name):
    """Class tuning curves f_i(s) from the clean pass, plus each unit's preferred class."""
    A = clean[name]
    y = clean["labels"]
    T = np.stack([A[y == c].mean(0) for c in range(10)], axis=1)   # (units, classes)
    pref = T.argmax(1)
    active = A.mean(0) > MIN_MEAN
    return T, pref, active


def decode_all(R, y, T, pref, active):
    """R: (n_samples, units). Returns (wta, com, mle) accuracies."""
    Ra, Ta, pa = R[:, active], T[active], pref[active]
    OH = np.zeros_like(Ta)
    OH[np.arange(len(pa)), pa] = 1.0
    L = np.log(Ta + 1e-3)
    p_wta = pa[Ra.argmax(1)]
    p_com = np.argmax(Ra @ OH, axis=1)
    p_mle = np.argmax(Ra @ L, axis=1)
    return (float((p_wta == y).mean()),
            float((p_com == y).mean()),
            float((p_mle == y).mean()))


def main():
    root = Path(__file__).resolve().parents[1]
    clean = np.load(root / "activations" / "clean.npz")
    data = {s: np.load(root / "activations" / SIGMA_FILES[s]) for s in SIGMAS}

    templates = {name: build_templates(clean, name) for name in LAYERS}
    res = {"decoders": ["wta", "com", "mle"], "sigma_grid": SIGMAS,
           "net_acc": {}, "by_layer": {}}

    for s in SIGMAS:
        d = data[s]
        res["net_acc"][str(s)] = float((d["logits"].argmax(1) == d["labels"]).mean())
        yimg = image_labels(d)
        labels_rep = np.repeat(yimg, int(d["trial_idx"].max()) + 1)
        for name in LAYERS:
            arr = align_trials(d, name)
            R = arr.reshape(-1, arr.shape[2])
            T, pref, active = templates[name]
            wta, com, mle = decode_all(R, labels_rep, T, pref, active)
            res["by_layer"].setdefault(name, {})[str(s)] = {"wta": wta, "com": com, "mle": mle}
        print(f"sigma={s:.2f}  net10={res['net_acc'][str(s)]:.3f}  " +
              "  ".join(f"{n}: wta={res['by_layer'][n][str(s)]['wta']:.3f} "
                        f"com={res['by_layer'][n][str(s)]['com']:.3f} "
                        f"mle={res['by_layer'][n][str(s)]['mle']:.3f}"
                        for n in ["layer3", "pool"]))

    # ---------------- Fig 12 / 13: accuracy vs sigma ----------------
    for fig_no, name in [(12, "pool"), (13, "layer3")]:
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        ax.plot(SIGMAS, [res["net_acc"][str(s)] for s in SIGMAS], "o-", color="k",
                lw=2, label="network (logits)")
        for key, col, mk, lab in [("wta", "darkorange", "s", "Winner-Take-All"),
                                  ("com", "seagreen", "D", "Center-of-Mass"),
                                  ("mle", "royalblue", "^", "MLE (template)")]:
            ax.plot(SIGMAS, [res["by_layer"][name][str(s)][key] for s in SIGMAS],
                    mk + "-", color=col, lw=1.6, label=lab)
        ax.axhline(0.1, color="gray", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xticks(SIGMAS, labels=[f"{s:g}" for s in SIGMAS], fontsize=8)
        ax.set_ylim(0.05, 1.02)
        ax.set_xlabel("input noise σ")
        ax.set_ylabel("10-class accuracy")
        ax.set_title(f"Fig {fig_no}. Population decoding of stimulus class — {name}\n"
                     "(templates fit on clean pass)")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(root / "figures" / f"fig{fig_no}_decoding_accuracy_{name}.png", dpi=150)
        plt.close(fig)

    # ---------------- Fig 14: MLE accuracy by layer ----------------
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(LAYERS))
    w = 0.38
    for i, s in enumerate([0.01, 0.1]):
        vals = [res["by_layer"][n][str(s)]["mle"] for n in LAYERS]
        ax.bar(x + (i - 0.5) * w, vals, w, label=f"σ={s:g}")
        ax.axhline(res["net_acc"][str(s)], color="gray", ls="--", lw=0.9)
        ax.text(len(LAYERS) - 0.5, res["net_acc"][str(s)], f" net σ={s:g}",
                va="bottom", ha="right", fontsize=7, color="gray")
    ax.set_xticks(x, LAYERS)
    ax.set_ylabel("10-class accuracy (MLE decoder)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Fig 14. MLE population decoding accuracy by layer")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "figures" / "fig14_decoding_by_layer.png", dpi=150)
    plt.close(fig)

    (root / "activations" / "decode_results.json").write_text(json.dumps(res, indent=2))
    print("figures -> fig12/13/14, stats -> activations/decode_results.json")


if __name__ == "__main__":
    main()
