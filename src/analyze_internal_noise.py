# -*- coding: utf-8 -*-
"""M8 Internal stochastic masks (dropout-like variability) vs input pixel noise, plus a
trace-matched activation-noise covariance structure probe on fc inputs.

Facts stated explicitly:
  * Pretrained ResNet-20 has NO native Dropout modules. Internal masks are injected at test
    time into layer3 output via forward hook with inverted scaling (divide by 1-p) while model
    stays in eval() mode (BatchNorm unchanged).
  * Matching between internal masks and input pixel noise uses achieved median CV^2 on layer3
    activations; achieved CV^2 values are reported transparently (no claim of exact equality).
  * Activation-noise probe adds Gaussian noise eta to fc input (pool vector) via forward_pre_hook
    in eval() mode. Covariance matrices are scaled to identical trace = gamma * trace(S_sig),
    so all structures have identical total injected variance and differ only in geometry.
"""
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from config import ACT_DIR, MEAN, MIN_MEAN_ACTIVE, ROOT, STD
from data_utils import aligned_labels, build_model, load_dataset, load_meta, to_aligned, trial_shuffle
from spawn_cv import run_spawn_cv_jobs
from stats_utils import (noise_corr_pairwise, paired_t_ci, safe_corr, save_fig, setup_matplotlib, signal_corr_matrix, save_json)



def cv2_median_of(arr, mask):
    import torch as _t
    t_arr = _t.from_numpy(np.asarray(arr))
    m = t_arr.mean(dim=1)[:, _t.from_numpy(mask)].mean(dim=0)
    v = t_arr.var(dim=1, unbiased=True)[:, _t.from_numpy(mask)].mean(dim=0)
    return float((v / (m ** 2).clamp(min=1e-30)).median().item())


def cv2_median_of(arr, mask):
    m = arr.mean(axis=1)[:, mask].mean(axis=0)
    v = arr.var(axis=1, ddof=1)[:, mask].mean(axis=0)
    return float(np.median(v / np.maximum(m ** 2, 1e-30)))


def forward_with_fc_noise(model, base_cpu, sigma_ext, L_eta, n_trials, seed_pix, seed_eta,
                          device="cuda", batch_size=256):
    """Aligned forward pass returning logits of shape (n_img, n_trials, 10).

    base_cpu: (n_img, 3, 32, 32) float32 tensor in [0,1], pre-ordered by sorted image id.
    Noise tensor Z_pix(t) depends only on (seed_pix, t); injected eta for batch call b depends
    only on (seed_eta, b) with monotonic batch counter b -> identical draws paired across conditions.
    """
    dev = torch.device(device)
    mean_t = torch.tensor(MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    n_img = base_cpu.shape[0]
    fc_mod = dict(model.named_modules())["fc"]
    counter = [0]

    def pre_hook(module, args):
        if L_eta is None:
            return None
        b_idx = counter[0]
        counter[0] += 1
        pool_in = args[0]
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed_eta) * 100003 + int(b_idx) + 11)
        z = torch.randn(pool_in.shape[0], pool_in.shape[1], generator=gen, dtype=torch.float32)
        eta = (z @ torch.from_numpy(L_eta).float().T).to(dev)
        return ((pool_in + eta),)

    handle = fc_mod.register_forward_pre_hook(pre_hook) if L_eta is not None else None
    out_logits = np.empty((n_img, n_trials, 10), dtype=np.float32)
    model.eval()
    try:
        for t in range(n_trials):
            gen_z = torch.Generator(device="cpu").manual_seed(int(seed_pix) * 100003 + t + 17)
            Z_pix = torch.randn(n_img, 3, 32, 32, generator=gen_z, dtype=torch.float32)
            # Fixed deterministic permutation shared across all conditions: seeded identically per trial
            rng_p = np.random.default_rng(seed_pix + 5000 + t)
            perm = rng_p.permutation(n_img)
            for b0 in range(0, n_img, batch_size):
                bpos = perm[b0:b0 + batch_size]
                raw = base_cpu[bpos].to(dev).clone()
                if sigma_ext > 0:
                    raw = (raw + float(sigma_ext) * Z_pix[bpos].to(dev)).clamp(0.0, 1.0)
                x = (raw - mean_t) / std_t
                with torch.no_grad():
                    logits = model(x)
                out_logits[bpos, t, :] = logits.detach().cpu().numpy()
    finally:
        if handle is not None:
            handle.remove()
    return out_logits


def trace_matched_factor(shape, target):
    """Return the actual float32 injection factor, with tr(L L.T) = target."""
    shape = np.asarray(shape, dtype=np.float64)
    w, v = np.linalg.eigh((shape + shape.T) / 2)
    if not (target > 0 and w.mean() > 0):
        raise ValueError("Covariance and target must have positive trace")
    # Regularization changes the trace even for an already normalized shape.
    w = np.maximum(w, 1e-4 * w.mean())
    K = (v * (w * (target / w.sum()))) @ v.T
    L = np.linalg.cholesky(K).astype(np.float32)
    if not np.isclose(np.sum(L.astype(np.float64) ** 2), target, rtol=2e-7, atol=0):
        raise ValueError("Injected covariance trace does not match target")
    return L


def run_fc_probe(clean, d1):
    yc = aligned_labels(clean)
    arrP_pix = to_aligned(d1, "pool")[0]
    n_img, T, _ = arrP_pix.shape
    # ---------------- Preble-inspired activation-noise covariance probe on fc inputs ----------------
    model = build_model(pretrained=True, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    dev = next(model.parameters()).device
    dataset = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=False, download=False,
                                           transform=torchvision.transforms.ToTensor())
    sorted_uids = np.sort(np.unique(d1["image_idx"]).astype(int))
    base_sorted_cpu = torch.stack([dataset[int(i)][0] for i in sorted_uids]).float()

    pool_clean_arr = to_aligned(clean, "pool")[0][:, 0, :]
    f_pool_cls = np.stack([pool_clean_arr[yc == c].mean(axis=0) for c in range(10)], axis=1)  # (64, 10)
    fc_center = f_pool_cls - f_pool_cls.mean(axis=1, keepdims=True)
    S_sig_pool = fc_center @ fc_center.T / 9.0
    tr_sig = float(np.trace(S_sig_pool))
    resid_pool = arrP_pix - arrP_pix.mean(axis=1, keepdims=True)
    S_noise_pool = np.einsum("itj,itk->jk", resid_pool, resid_pool) / float(n_img * (T - 1))
    structures = {
        "isotropic": np.eye(len(S_sig_pool)),
        "signal_aligned": S_sig_pool,
        "empirical_noise": S_noise_pool,
    }
    gammas = [0.1, 0.3, 0.6, 1.0]
    ext_sigmas = [0.05, 0.1]
    T_inj = 20
    seed_pix_inj = 61234
    seed_eta_inj = 73456

    inj_results = {
        "gamma_values": gammas, "ext_sigmas": ext_sigmas, "trials": T_inj,
        "signal_trace": tr_sig, "seed_pixel": seed_pix_inj, "seed_activation": seed_eta_inj,
        "method_note": "For each covariance shape, floor eigenvalues at 1e-4 times their mean, then rescale to gamma * trace(S_sig). Paired external and activation draws across structures.",
        "by_ext_sigma": {},
    }
    for s_ext in ext_sigmas:
        base_logits = forward_with_fc_noise(model, base_sorted_cpu, s_ext, None, T_inj, seed_pix_inj, seed_eta_inj, device=str(dev))
        base_pred = base_logits.argmax(axis=2)  # (n_img, T_inj)
        y_true = np.asarray([int(dataset[int(i)][1]) for i in sorted_uids], dtype=np.int64)
        base_im_acc = (base_pred == y_true[:, None]).mean(axis=1)

        entry_s = {"baseline_acc": float(base_im_acc.mean()), "baseline_ci95": list(paired_t_ci(base_im_acc)[1:]), "curves": {}}
        for st_name, M_struct in structures.items():
            accs_m, los, his, d_m, d_lo, d_hi = [], [], [], [], [], []
            traces = []
            for g in gammas:
                target = g * tr_sig
                L_eta = trace_matched_factor(M_struct, target)
                traces.append(float(np.sum(L_eta.astype(np.float64) ** 2)))
                lg = forward_with_fc_noise(model, base_sorted_cpu, s_ext, L_eta, T_inj, seed_pix_inj, seed_eta_inj, device=str(dev))
                im_acc = (lg.argmax(axis=2) == y_true[:, None]).mean(axis=1)
                m, lo, hi = paired_t_ci(im_acc)
                dm, dlo, dhi = paired_t_ci(im_acc - base_im_acc)
                accs_m.append(m); los.append(lo); his.append(hi)
                d_m.append(dm); d_lo.append(dlo); d_hi.append(dhi)
            entry_s["curves"][st_name] = {"acc": accs_m, "acc_ci95": [los, his], "diff_vs_baseline": d_m, "diff_ci95": [d_lo, d_hi]}
            entry_s["curves"][st_name]["injected_trace"] = traces
        inj_results["by_ext_sigma"][f"{s_ext:g}"] = entry_s
    return inj_results


def plot_fc_probe(results):
    plt = setup_matplotlib()
    from config import COLORS
    gammas = results["gamma_values"]
    fig17, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, s_ext in [(ax1, 0.05), (ax2, 0.1)]:
        entry = results["by_ext_sigma"][f"{s_ext:g}"]
        base_acc, base_ci = entry["baseline_acc"], entry["baseline_ci95"]
        ax.axhspan(base_ci[0], base_ci[1], color="gray", alpha=0.2)
        ax.axhline(base_acc, color="black", ls="--", lw=1.5, label="No injected activation noise (γ=0)")
        for st_name, col_s, lab in [("isotropic", COLORS["slate"], "Isotropic activation noise"),
                                     ("signal_aligned", COLORS["persimmon"], "Signal-aligned (S_sig)"),
                                     ("empirical_noise", COLORS["teal"], "Empirical noise covariance")]:
            vals = entry["curves"][st_name]["acc"]
            ax.plot(gammas, vals, "o-", color=col_s, lw=2, label=lab)
        ax.set_xlabel("γ: injected variance trace / signal variance trace")
        ax.set_ylabel("10-class accuracy under external pixel noise")
        ax.set_ylim(0.0, base_acc * 1.4)
        ax.set_title("External pixel noise σ=%g on inputs (γ=0 baseline %.1f%%)" % (s_ext, 100 * base_acc))
        ax.legend(fontsize=8, loc="lower left")
    fig17.suptitle("Fig 17. Structured activation noise at fc input vs external perturbation robustness (trace-matched variance)", y=1.02)
    fig17.tight_layout()
    save_fig(fig17, "fig17_activation_noise_robustness.png")
    plt.close(fig17)


def main():
    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    yc = aligned_labels(clean)
    d1, info1 = load_dataset(meta, "pix_s010")
    T = int(info1["trials"])
    yimg = aligned_labels(d1)
    n_img = len(yimg)
    y_rep = np.repeat(yimg, T)

    # Active unit masks per layer on pixel sigma=0.1
    arr3_pix = to_aligned(d1, "layer3")[0]
    arrP_pix = to_aligned(d1, "pool")[0]
    act3 = arr3_pix.mean(axis=(0, 1)) > MIN_MEAN_ACTIVE
    actP = arrP_pix.mean(axis=(0, 1)) > MIN_MEAN_ACTIVE

    # CV2 of pixel noise across sigma grid on layer3 and pool
    pix_cv2_l3, pix_cv2_pool = {}, {}
    for s in [0.05, 0.1, 0.2]:
        ds_key = "pix_s%03d" % int(round(s * 100))
        ds, _ = load_dataset(meta, ds_key)
        a3 = to_aligned(ds, "layer3")[0]
        aP = to_aligned(ds, "pool")[0]
        pix_cv2_l3[f"{s:g}"] = cv2_median_of(a3, act3)
        pix_cv2_pool[f"{s:g}"] = cv2_median_of(aP, actP)

    # Discover internal mask datasets from meta
    mask_ds = {}
    for ds_key, info in meta["datasets"].items():
        if info.get("noise_type") == "internal_mask":
            mask_ds[(info["mask_kind"], float(info["mask_p"]))] = ds_key

    mask_cv2_l3 = {}
    mask_data_cache = {}
    for (kind, p), ds_key in sorted(mask_ds.items()):
        ds, info = load_dataset(meta, ds_key)
        a3 = to_aligned(ds, "layer3")[0]
        aP = to_aligned(ds, "pool")[0]
        mask_cv2_l3[f"{kind}_p{p:g}"] = {
            "kind": kind, "p": p, "cv2_layer3": cv2_median_of(a3, act3), "cv2_pool": cv2_median_of(aP, actP),
            "ds_key": ds_key,
        }
        mask_data_cache[(kind, p)] = (a3, aP)

    # Choose target pixel sigma and closest mask p for each kind by log-CV2 ratio distance
    target_cands = [0.05, 0.1, 0.2]
    best_choice = None
    for s_c in target_cands:
        c_pix = pix_cv2_l3[f"{s_c:g}"]
        best_elem = min([k for k in mask_data_cache if k[0] == "elem"],
                        key=lambda k: abs(math.log(mask_cv2_l3[f"elem_p{k[1]:g}"]["cv2_layer3"] / max(c_pix, 1e-12))))
        best_chan = min([k for k in mask_data_cache if k[0] == "channel"],
                        key=lambda k: abs(math.log(mask_cv2_l3[f"channel_p{k[1]:g}"]["cv2_layer3"] / max(c_pix, 1e-12))))
        e1 = abs(math.log(mask_cv2_l3[f"elem_p{best_elem[1]:g}"]["cv2_layer3"] / max(c_pix, 1e-12)))
        e2 = abs(math.log(mask_cv2_l3[f"channel_p{best_chan[1]:g}"]["cv2_layer3"] / max(c_pix, 1e-12)))
        score = 0.5 * (e1 + e2)
        if best_choice is None or score < best_choice["score"]:
            best_choice = {"score": score, "target_sigma": s_c, "elem_p": best_elem[1], "channel_p": best_chan[1],
                           "cv2_pix": c_pix,
                           "cv2_elem": mask_cv2_l3[f"elem_p{best_elem[1]:g}"]["cv2_layer3"],
                           "cv2_chan": mask_cv2_l3[f"channel_p{best_chan[1]:g}"]["cv2_layer3"]}

    ts = best_choice["target_sigma"]
    ds_pix_target, _ = load_dataset(meta, "pix_s%03d" % int(round(ts * 100)))
    a3_pix_t = to_aligned(ds_pix_target, "layer3")[0]
    aP_pix_t = to_aligned(ds_pix_target, "pool")[0]
    a3_el, aP_el = mask_data_cache[("elem", best_choice["elem_p"])]
    a3_ch, aP_ch = mask_data_cache[("channel", best_choice["channel_p"])]

    sources = [
        ("pixel", "Input pixel noise (σ=%g)" % ts, a3_pix_t, aP_pix_t, ts),
        ("elem", "Internal element mask (p=%g)" % best_choice["elem_p"], a3_el, aP_el, 0.0),
        ("channel", "Internal channel mask (p=%g)" % best_choice["channel_p"], a3_ch, aP_ch, 0.0),
    ]

    # NC comparison on layer3 and pool (active filtered units)
    nc_compare = {}
    for layer_tag, idx_arr_tuple in [("layer3", (a3_pix_t, a3_el, a3_ch)), ("pool", (aP_pix_t, aP_el, aP_ch))]:
        nc_compare[layer_tag] = {}
        for (tag_s, label_s, _, _, _), arr_l in zip(sources, idx_arr_tuple):
            keep = (arr_l.mean(axis=(0, 1)) > MIN_MEAN_ACTIVE) & (np.median(arr_l.std(axis=1), axis=0) > 1e-5)
            idx_k = np.flatnonzero(keep)
            sub = arr_l[:, :, idx_k]
            nc_m, frac_m = noise_corr_pairwise(sub)
            # SC from clean pass for those unit indices
            clean_layer_key = "layer3" if layer_tag == "layer3" else "pool"
            Ac_clean = to_aligned(clean, clean_layer_key)[0][:, 0, :][:, idx_k]
            T_tun = np.stack([Ac_clean[yc == c].mean(axis=0) for c in range(10)], axis=1)
            sc_m, _ = signal_corr_matrix(T_tun)
            iu = np.triu_indices(len(idx_k), k=1)
            okp = frac_m[iu] > 0.5
            a, b = iu[0][okp], iu[1][okp]
            nc_compare[layer_tag][tag_s] = {
                "label": label_s,
                "mean_abs_nc": float(np.mean(np.abs(nc_m[a, b]))) if len(a) > 0 else None,
                "corr_sc_nc": safe_corr(sc_m[a, b], nc_m[a, b]) if len(a) > 0 else None,
                "n_units": int(len(idx_k)),
            }

    # Shuffle CV decoding test for the 3 sources on layer3 and pool via shared spawn engine
    N_sh = [8, 16, 32, 64]
    D_dr, R_sh, CV_f = 4, 2, 3
    shuffle_c, train_trials = 1.0, 4
    rng = np.random.default_rng(20261229)
    cond_arrays = {}
    tasks = []
    meta_rows = []
    for s_idx, (tag_s, label_s, a3, aP, _) in enumerate(sources):
        for layer_tag, arr_l in [("layer3", a3), ("pool", aP)]:
            tag_j = '%s|%s' % (tag_s, layer_tag)
            ck_o = 'o|' + tag_j
            ck_s = 's|' + tag_j
            X = arr_l.reshape(-1, arr_l.shape[2])
            cond_arrays[ck_o] = [X]
            cond_arrays[ck_s] = [trial_shuffle(arr_l, seed=95000 + 100 * r + s_idx * 7 + (0 if layer_tag == 'layer3' else 1)).reshape(-1, arr_l.shape[2]) for r in range(R_sh)]
            active = np.flatnonzero(X.mean(axis=0) > MIN_MEAN_ACTIVE)
            for N in N_sh:
                for d_i in range(D_dr):
                    u = rng.choice(active, size=N, replace=False)
                    tasks.append((tag_j + '|orig', ck_o, N, d_i, u))
                    tasks.append((tag_j + '|shuf', ck_s, N, d_i, u))
            meta_rows.append((tag_s, label_s, layer_tag, tag_j))

    collected, nonconv_tot = run_spawn_cv_jobs(
        cond_arrays, y_rep, n_img, T, tasks, method='logreg', C=shuffle_c, n_splits=CV_f,
        train_trials_per_img=train_trials,
        max_workers=6, cache_dir=ACT_DIR / '_work', cache_tag='internal_noise')

    shuffle_compare = {}
    for tag_s, label_s, layer_tag, tag_j in meta_rows:
        d_dict = {'label': label_s, 'N': N_sh, 'delta_acc': [], 'delta_ci95': [], 'orig_acc': [], 'shuf_acc': []}
        for N in N_sh:
            mo = np.mean([collected[(tag_j + '|orig', 'o|' + tag_j, N, d_i)] for d_i in range(D_dr)], axis=0)
            ms = np.mean([collected[(tag_j + '|shuf', 's|' + tag_j, N, d_i)] for d_i in range(D_dr)], axis=0)
            m_d, lo_d, hi_d = paired_t_ci(ms - mo)
            d_dict['delta_acc'].append(m_d)
            d_dict['delta_ci95'].append([lo_d, hi_d])
            d_dict['orig_acc'].append(float(mo.mean()))
            d_dict['shuf_acc'].append(float(ms.mean()))
        shuffle_compare.setdefault(layer_tag, {})[tag_s] = d_dict

    inj_results = run_fc_probe(clean, d1)

    res = {
        "model_has_native_dropout": False,
        "mask_injection_detail": "Injected into layer3 output in eval() mode via forward hook with inverted scaling O' = O*m/(1-p); BN uses running statistics",
        "cv2_grid": {"pixel_layer3": pix_cv2_l3, "pixel_pool": pix_cv2_pool, "masks": mask_cv2_l3},
        "matched_pair_selection": best_choice,
        "nc_compare": nc_compare,
        "shuffle_cv_compare": {"C": shuffle_c, "train_trials_per_image": train_trials,
                               "test_trials_per_image": T, "n_draws": D_dr, "n_shuffle_reps": R_sh, "cv_folds": CV_f, "n_nonconverged": nonconv_tot, "layers": shuffle_compare},
        "fc_activation_noise_probe": inj_results,
    }
    save_json(ACT_DIR / "internal_noise_results.json", res)

    # ---------------- Figures ----------------
    plt = setup_matplotlib()
    from config import COLORS

    fig16, axes16 = plt.subplots(2, 2, figsize=(13.0, 9.2))
    axA = axes16[0, 0]
    labels_bar = ["Pixel noise\nσ=%g" % ts, "Elem mask\np=%g" % best_choice["elem_p"], "Channel mask\np=%g" % best_choice["channel_p"]]
    vals_cv = [best_choice["cv2_pix"], best_choice["cv2_elem"], best_choice["cv2_chan"]]
    bars = axA.bar(range(3), vals_cv, color=[COLORS["teal"], COLORS["slate"], COLORS["persimmon"]], alpha=0.90)
    axA.set_xticks(range(3), labels_bar, fontsize=9)
    axA.set_ylabel("Median layer3 CV²")
    axA.set_ylim(0, max(vals_cv) * 1.3 + 1e-6)
    for b, v in zip(bars, vals_cv):
        axA.text(b.get_x() + b.get_width() / 2, v, "%.3f" % v, ha="center", va="bottom", fontsize=9)
    axA.set_title("A. Layer3 relative trial variability (CV²) matching\nclosest grid match, not exact equality", fontsize=9.8)

    axB = axes16[0, 1]
    xb = np.arange(2)
    w = 0.25
    for i_s, (tag_s, col_s) in enumerate([("pixel", COLORS["teal"]), ("elem", COLORS["slate"]), ("channel", COLORS["persimmon"])]):
        vals_nc = [(nc_compare["layer3"][tag_s]["mean_abs_nc"] or 0.0), (nc_compare["pool"][tag_s]["mean_abs_nc"] or 0.0)]
        axB.bar(xb + (i_s - 1) * w, vals_nc, width=w, color=col_s, label=sources[i_s][1])
    axB.set_xticks(xb, ["layer3", "pool (= layer3 GAP)"])
    axB.set_ylabel("Mean absolute noise correlation")
    axB.set_title("B. Noise correlation strength across variability sources", fontsize=9.8)
    axB.legend(fontsize=7.5)

    for col_i, layer_tag in enumerate(["layer3", "pool"]):
        axC = axes16[1, col_i]
        for (tag_s, col_s) in [("pixel", COLORS["teal"]), ("elem", COLORS["slate"]), ("channel", COLORS["persimmon"])]:
            d_l = shuffle_compare[layer_tag][tag_s]
            Ns_l = d_l["N"]
            axC.axhline(0.0, color="black", ls="--", lw=1)
            axC.errorbar(Ns_l, np.array(d_l["delta_acc"]) * 100,
                         yerr=[(np.array(d_l["delta_acc"]) - np.array([c[0] for c in d_l["delta_ci95"]])) * 100,
                               (np.array([c[1] for c in d_l["delta_ci95"]]) - np.array(d_l["delta_acc"])) * 100],
                         fmt="o-", color=col_s, lw=2, capsize=3, label=d_l["label"])
        axC.set_xlabel("Population size N")
        axC.set_ylabel("Shuffle − original accuracy (percentage points)")
        axC.set_xticks(N_sh)
        axC.set_title("%s. Effect of trial-shuffle on CV decoding (%s)" % ("CD"[col_i], layer_tag), fontsize=9.8)
        axC.legend(fontsize=7.5)
    fig16.tight_layout()
    save_fig(fig16, "fig16_internal_vs_input_noise.png")
    plt.close(fig16)

    plot_fc_probe(inj_results)

    print("Internal noise analysis done. Match choice:", best_choice)
    print("Shuffle nonconv:", nonconv_tot)


if __name__ == "__main__":
    main()
