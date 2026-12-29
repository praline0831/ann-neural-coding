# -*- coding: utf-8 -*-
"""RQ4 Noise correlations and trial-shuffle main test on cross-validated decoding accuracy."""
import numpy as np
import scipy
import sklearn

from config import ACT_DIR, LR_C_SHUFFLE, MIN_MEAN_ACTIVE
from data_utils import aligned_labels, load_dataset, load_meta, to_aligned, trial_shuffle
from spawn_cv import run_spawn_cv_jobs
from stats_utils import (
    noise_corr_pairwise,
    paired_t_ci,
    safe_corr,
    save_fig,
    setup_matplotlib,
    signal_corr_matrix,
    save_json,
)

SCATTER_PAIRS = 20000
N_DRAWS_SHUF = 6
R_SHUF_REPS = 2
N_GRID_L3 = [4, 8, 16, 32, 64]
N_GRID_POOL = [4, 8, 16, 32, 64]
CV_FOLDS_SHUF = 3
TRAIN_TRIALS = 4

def spatial_xy_coords(meta, layer_key):
    """Return (h, w) coordinates for each sampled unit of a conv layer."""
    shape = meta["shapes"][layer_key]  # [C, H, W]
    C, H, W = shape
    uidx = np.asarray(meta["unit_idx"][layer_key], dtype=np.int64)
    c_idx = uidx // (H * W)
    rem = uidx % (H * W)
    h_idx = rem // W
    w_idx = rem % W
    return c_idx, h_idx, w_idx, H, W


def main():
    meta = load_meta()
    clean, _ = load_dataset(meta, "clean")
    yc = aligned_labels(clean)
    d1, info1 = load_dataset(meta, "pix_s010")
    d001, info001 = load_dataset(meta, "pix_s001")
    T1 = int(info1["trials"])
    yimg1 = aligned_labels(d1)
    n_img = len(yimg1)
    y_rep = np.repeat(yimg1, T1)
    rng = np.random.default_rng(20261227)

    # ---------------- 1. SC vs NC and spatial structure ----------------
    layers_sc = ["layer2", "layer3", "pool"]
    nc_json = {}
    plot_data = {}
    for layer in layers_sc:
        arr = to_aligned(d1, layer)[0]  # (n_img, T, U)
        keep = (arr.mean(axis=(0, 1)) > MIN_MEAN_ACTIVE) & (np.median(arr.std(axis=1), axis=0) > 1e-5)
        idx = np.flatnonzero(keep)
        sub = arr[:, :, idx]
        nc_m, frac_m = noise_corr_pairwise(sub)
        T_tun = np.stack([to_aligned(clean, layer)[0][yc == c][:, 0, :][:, idx].mean(axis=0) for c in range(10)], axis=1)
        sc_m, _ = signal_corr_matrix(T_tun)
        iu = np.triu_indices(len(idx), k=1)
        okp = frac_m[iu] > 0.5
        a, b = iu[0][okp], iu[1][okp]
        pick = rng.choice(len(a), size=min(SCATTER_PAIRS, len(a)), replace=False)
        xs, ys = sc_m[a[pick], b[pick]], nc_m[a[pick], b[pick]]
        entry = {
            "n_active_units_kept": int(len(idx)),
            "n_pairs_all_valid": int(len(a)),
            "mean_abs_nc_all_valid": float(np.mean(np.abs(nc_m[a, b]))),
            "median_nc_all_valid": float(np.median(nc_m[a, b])),
            "corr_sc_nc_all_valid": float(np.corrcoef(sc_m[a, b], nc_m[a, b])[0, 1]),
            "scatter_n_pairs": int(len(pick)),
        }
        plot_data[layer] = (xs, ys, entry)
        if layer in ("layer2", "layer3"):
            c_idx, h_idx, w_idx, Hmap, Wmap = spatial_xy_coords(meta, layer)
            c_sub, h_sub, w_sub = c_idx[idx], h_idx[idx], w_idx[idx]
            # map a,b indices in idx-array positions to (h,w) coords directly via a,b (indices into filtered arrays!)
            dh = np.abs(h_sub[a] - h_sub[b])
            dw = np.abs(w_sub[a] - w_sub[b])
            dhw = np.maximum(dh, dw).astype(float)
            xs_all, ys_all = sc_m[a, b], nc_m[a, b]
            bins = []
            for lo, hi, lab in [(0, 0, "d=0 (same pos)"), (1, 1, "d=1"), (2, 3, "d=2-3"), (4, 100, "d>=4")]:
                m = (dhw >= lo) & (dhw <= hi)
                bins.append({
                    "bin": lab, "n_pairs": int(m.sum()),
                    "mean_sc": float(xs_all[m].mean()) if m.sum() else None,
                    "mean_abs_nc": float(np.abs(ys_all[m]).mean()) if m.sum() else None,
                    "corr_sc_nc_within_bin": safe_corr(xs_all[m], ys_all[m]) if m.sum() > 10 else None,
                })
            # partial correlation controlling for dhw
            A_mat = np.column_stack([np.ones_like(dhw), dhw])
            rx = xs_all - A_mat @ np.linalg.lstsq(A_mat, xs_all, rcond=None)[0]
            ry = ys_all - A_mat @ np.linalg.lstsq(A_mat, ys_all, rcond=None)[0]
            entry["spatial_bins"] = bins
            entry["partial_corr_sc_nc_given_dhw"] = float(np.corrcoef(rx, ry)[0, 1])
            entry["map_size_hw"] = [int(Hmap), int(Wmap)]
        nc_json[layer] = entry

    # ---------------- 2. Trial-shuffle effect on CV 10-class decoding (shared spawn engine) ----------------
    cond_arrays = {}
    fixed_tests = {}
    tasks = []
    layout_info = {}
    for layer, grid in [("layer3", N_GRID_L3), ("pool", N_GRID_POOL)]:
        arr1 = to_aligned(d1, layer)[0]
        arr001 = to_aligned(d001, layer)[0]
        X1 = arr1.reshape(-1, arr1.shape[2])
        X001 = arr001.reshape(-1, arr1.shape[2])
        active = np.flatnonzero(X1.mean(axis=0) > MIN_MEAN_ACTIVE)
        sh_arrays = [trial_shuffle(arr1, seed=91000 + 100 * r + (0 if layer == 'layer3' else 1)).reshape(-1, arr1.shape[2]) for r in range(R_SHUF_REPS)]
        ck_orig = 'orig__' + layer
        ck_shuf = 'shuf__' + layer
        ck_ref = 'ref__' + layer
        cond_arrays[ck_orig] = [X1]
        cond_arrays[ck_shuf] = sh_arrays
        fixed_tests[ck_orig] = ck_shuf
        cond_arrays[ck_ref] = [X001]
        n_ref_draws = N_DRAWS_SHUF
        layout_info[layer] = (grid, n_ref_draws, ck_orig, ck_shuf, ck_ref)
        for N in grid:
            for draw_i in range(N_DRAWS_SHUF):
                u = rng.choice(active, size=N, replace=False)
                tasks.append((('pair', layer), ck_orig, N, draw_i, u))
                tasks.append((('pair', layer), ck_shuf, N, draw_i, u))
            for draw_i in range(n_ref_draws):
                u = rng.choice(active, size=N, replace=False)
                tasks.append((('ref', layer), ck_ref, N, draw_i, u))

    # job_id is tuple -> convert to string for spawn engine key, keep mapping
    flat_tasks = []
    for jid_t, ck, N, d_i, u in tasks:
        jid_s = '%s__%s' % (jid_t[0], jid_t[1])
        flat_tasks.append((jid_s, ck, N, d_i, u))
    collected, n_nonconv_total = run_spawn_cv_jobs(
        cond_arrays, y_rep, n_img, T1, flat_tasks, method='logreg', C=LR_C_SHUFFLE, n_splits=CV_FOLDS_SHUF,
        max_workers=6, cache_dir=ACT_DIR / '_work', cache_tag='noise_shuffle',
        train_trials_per_img=TRAIN_TRIALS, fixed_tests=fixed_tests)

    shuf_res = {}
    for layer in ['layer3', 'pool']:
        grid, n_ref_draws, ck_orig, ck_shuf, ck_ref = layout_info[layer]
        jid_pair = 'pair__' + layer
        jid_ref = 'ref__' + layer
        L = {'N': grid, 's001_ref_mean': []}
        for N in grid:
            # Average within image first. All contrasts share folds, units and test trials.
            orig = np.mean([collected[jid_pair, ck_orig, N, d] for d in range(N_DRAWS_SHUF)], axis=0)
            fixed = np.mean([collected[jid_pair, ck_orig, N, d, ck_shuf] for d in range(N_DRAWS_SHUF)], axis=0)
            refit = np.mean([collected[jid_pair, ck_shuf, N, d] for d in range(N_DRAWS_SHUF)], axis=0)
            for key, ci_key, per_image in [
                ("orig_mean", "orig_ci95", orig),
                ("fixed_shuf_mean", "fixed_shuf_ci95", fixed),
                ("shuf_mean", "shuf_ci95", refit),
                ("delta_fixed_minus_orig", "delta_fixed_ci95", fixed - orig),
                ("delta_shuf_minus_orig", "delta_ci95", refit - orig),
                ("delta_refit_minus_fixed", "delta_refit_minus_fixed_ci95", refit - fixed),
            ]:
                mean, lo, hi = paired_t_ci(per_image)
                L.setdefault(key, []).append(mean)
                L.setdefault(ci_key, []).append([lo, hi])
            im_ref = np.array([collected[(jid_ref, ck_ref, N, d)] for d in range(n_ref_draws)])
            L['s001_ref_mean'].append(float(im_ref.mean()))
        shuf_res[layer] = L

    res = {
        "sc_nc": nc_json,
        "shuffle_cv": {
            "C": LR_C_SHUFFLE,
            "metric": "10-class single-trial cross-validated LogReg accuracy (C=%.1f, StandardScaler fit within training fold, fixed fold partitions shared across original and all shuffles)" % LR_C_SHUFFLE,
            "shuffle_definition": "Within each base image, permute trial indices independently per unit (preserves each unit's exact conditional distribution given that image, breaks cross-unit co-fluctuation)",
            "training_protocol": "orig_mean: train/test original. fixed_shuf_mean: reuse that fold's original scaler, weights and intercept on shuffled test trials. shuf_mean: train/test within each shuffled replicate.",
            "train_trials_per_image": TRAIN_TRIALS, "test_trials_per_image": T1, "n_images": n_img,
            "activation_device": meta["device"], "torch_version": meta["torch_version"],
            "numpy_version": np.__version__, "sklearn_version": sklearn.__version__, "scipy_version": scipy.__version__,
            "cv_folds": CV_FOLDS_SHUF, "n_unit_draws": N_DRAWS_SHUF, "n_shuffle_replicates": R_SHUF_REPS,
            "ci_method": "95%% paired t-intervals over %d base images after averaging draws and shuffle replicates within image. Contrasts: fixed minus original, refit minus original, refit minus fixed." % n_img,
            "n_nonconverged_folds_total": int(n_nonconv_total),
            "layers": shuf_res,
        },
    }
    save_json(ACT_DIR / "noise_results.json", res)

    # ---------------- Figures ----------------
    plt = setup_matplotlib()
    from config import COLORS
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(14.5, 9.2))
    gs = gridspec.GridSpec(2, 6, figure=fig, height_ratios=[1.15, 1.0])
    for i, layer in enumerate(layers_sc):
        ax = fig.add_subplot(gs[0, 2 * i:2 * (i + 1)])
        xs, ys, e = plot_data[layer]
        ax.scatter(xs, ys, s=5, alpha=0.20, color="#4A5A6A", edgecolor="none", rasterized=True)
        ax.axhline(0.0, color="black", lw=0.8, ls=":")
        ax.axvline(0.0, color="#dddddd", lw=0.6)
        ax.set_xlabel("Signal correlation (clean class-tuning similarity)")
        if i == 0:
            ax.set_ylabel("Noise correlation (pairwise-valid same-image)")
        ax.set_title("%s. %s (SC vs NC)\ncorr=%.3f, mean abs(NC)=%.3f" % ("ABC"[i], layer, e["corr_sc_nc_all_valid"], e["mean_abs_nc_all_valid"]), fontsize=10)

    # Bottom left: mean|NC| by spatial distance for layer2 and layer3
    ax_bl = fig.add_subplot(gs[1, 0:3])
    bin_labs = ["d=0 (same pos)", "d=1", "d=2-3", "d>=4"]
    xpos = np.arange(len(bin_labs))
    w = 0.36
    for offset, layer, col in [(-w / 2, "layer2", COLORS["blue"]), (w / 2, "layer3", COLORS["green"])]:
        vals = [b["mean_abs_nc"] for b in nc_json[layer]["spatial_bins"]]
        ax_bl.bar(xpos + offset, vals, width=w, color=col, label="%s (map %dx%d)" % (layer, nc_json[layer]["map_size_hw"][0], nc_json[layer]["map_size_hw"][1]), alpha=0.85)
        for x, v in zip(xpos + offset, vals):
            ax_bl.text(x, v + 0.004, "%.3f" % v, ha="center", va="bottom", fontsize=8)
    ax_bl.set_xticks(xpos, ["d=0\n(same pos)", "d=1", "d=2–3", "d≥4\n(far apart)"], fontsize=9)
    ax_bl.set_ylabel("Mean absolute noise correlation")
    ax_bl.set_title("D. Noise correlation decays with receptive-field spatial separation", fontsize=10)
    ax_bl.legend(fontsize=8.5)

    # Bottom right: within-bin corr(SC, NC)
    ax_br = fig.add_subplot(gs[1, 3:6])
    for offset, layer, col in [(-w / 2, "layer2", COLORS["blue"]), (w / 2, "layer3", COLORS["green"])]:
        vals = [b["corr_sc_nc_within_bin"] if b["corr_sc_nc_within_bin"] is not None else 0.0 for b in nc_json[layer]["spatial_bins"]]
        ax_br.bar(xpos + offset, vals, width=w, color=col, label=layer, alpha=0.85)
        for x, v in zip(xpos + offset, vals):
            ax_br.text(x, v + 0.02, "%.2f" % v, ha="center", va="bottom", fontsize=8)
    ax_br.set_xticks(xpos, ["d=0\n(same pos)", "d=1", "d=2–3", "d≥4\n(far apart)"], fontsize=9)
    ax_br.set_ylabel("Within-bin corr(SC, NC)")
    ax_br.set_ylim(0, 1.0)
    ax_br.set_title("E. Within fixed distance bins, tuning similarity still predicts NC", fontsize=10)
    ax_br.legend(fontsize=8.5)
    fig.suptitle("Fig 13. Signal vs noise correlation and receptive-field spatial structure (σ=0.1)", y=1.0)
    fig.tight_layout()
    save_fig(fig, "fig13_sc_nc_spatial.png")
    plt.close(fig)

    fig14, axes14 = plt.subplots(2, 2, figsize=(12.5, 8.8), sharex="col")
    for col_i, layer in enumerate(["layer3", "pool"]):
        col_main = COLORS["teal"]
        L = shuf_res[layer]
        Ns = L["N"]
        ax_top = axes14[0, col_i]
        ax_top.plot(Ns, L["orig_mean"], "o-", color=col_main, lw=2.2, label="Original trials (σ=0.1)")
        ax_top.fill_between(Ns, [c[0] for c in L["orig_ci95"]], [c[1] for c in L["orig_ci95"]], color=col_main, alpha=0.15)
        ax_top.plot(Ns, L["fixed_shuf_mean"], "d--", color=COLORS["slate"], lw=2, label="Shuffled test, original decoder")
        ax_top.fill_between(Ns, *np.asarray(L["fixed_shuf_ci95"]).T, color=COLORS["slate"], alpha=0.12)
        ax_top.plot(Ns, L["shuf_mean"], "s-", color=COLORS["vermillion"], lw=2, label="Shuffled train and test, refit decoder")
        ax_top.fill_between(Ns, [c[0] for c in L["shuf_ci95"]], [c[1] for c in L["shuf_ci95"]], color=COLORS["vermillion"], alpha=0.12)
        ax_top.plot(Ns, L["s001_ref_mean"], ":", color="gray", lw=1.8, marker="^", label="Original at σ=0.01 (low-noise ref)")
        ax_top.set_ylabel("10-class single-trial CV accuracy")
        ax_top.set_title("%s. %s: cross-validated decoding accuracy" % ("AB"[col_i], layer))
        ax_top.legend(fontsize=8.5, loc="lower right")
        ax_top.set_ylim(0, 1.0)

        ax_bot = axes14[1, col_i]
        ax_bot.axhline(0.0, color="black", ls="--", lw=1.1)
        ax_bot.plot(Ns, L["delta_fixed_minus_orig"], "d--", color=COLORS["slate"], lw=2, label="Fixed decoder − original")
        ax_bot.fill_between(Ns, *np.asarray(L["delta_fixed_ci95"]).T, color=COLORS["slate"], alpha=0.15)
        ax_bot.plot(Ns, L["delta_shuf_minus_orig"], "s-", color=COLORS["vermillion"], lw=2.2, label="Refit decoder − original")
        ax_bot.fill_between(Ns, *np.asarray(L["delta_ci95"]).T, color=COLORS["vermillion"], alpha=0.18)
        ax_bot.set_xlabel("Population size N (active units)")
        ax_bot.set_ylabel("Accuracy difference")
        ax_bot.set_title("%s. %s: shuffled − original (paired 95%% CI over images)" % ("CD"[col_i], layer))
        ax_bot.set_xticks(Ns)
        ax_bot.legend(fontsize=8.5, loc="upper left")
    fig14.suptitle("Fig 14. Effect of trial-to-trial noise correlations on 10-class decodability", y=1.0)
    fig14.tight_layout()
    save_fig(fig14, "fig14_shuffle_cv_decoding.png")
    plt.close(fig14)

    print("Noise analysis done. nonconv folds:", n_nonconv_total)
    for layer in ["layer3", "pool"]:
        L = shuf_res[layer]
        for key in ("delta_fixed_minus_orig", "delta_shuf_minus_orig", "delta_refit_minus_fixed"):
            print(" ", layer, key, "(pp):", [round(100 * x, 2) for x in L[key]])


if __name__ == "__main__":
    main()
