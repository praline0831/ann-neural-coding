# -*- coding: utf-8 -*-
"""M10-D Evaluation of noise-augmentation training vs baseline clean-trained ResNet-20.

Reuses already-saved noise-augmented activation bundles on server disk (m10d_clean, m10d_pix_*)
when present and complete; otherwise extracts them from checkpoints/m10d_final.pt and saves bundles.
All CV refit probes run on the shared spawn-based parallel engine (fork-safe).
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from sklearn.metrics import roc_auc_score

from config import (
    ACT_DIR, CKPT_DIR, CV_FOLDS, LR_C_CLEAN, LR_C_NOISY, MEAN, NOISE_SEED_BASE,
    PAIR_CAT_DOG, PIXEL_SIGMAS, ROOT, STD,
)
from data_utils import (
    aligned_labels, build_model, load_dataset, load_meta,
    run_image_pass, save_npz, to_aligned, weight_sha256,
)
from spawn_cv import run_spawn_cv_jobs
from stats_utils import (fit_scaler_lr, paired_t_ci, save_fig, setup_matplotlib, save_json)

PROBE_LAYERS = ["pool", "layer3"]


@torch.no_grad()
def forward_clean_only(model, imgs_tensor, device, batch_size=512):
    dev = torch.device(device)
    mean_t = torch.tensor(MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    preds = []
    model.eval()
    for b0 in range(0, len(imgs_tensor), batch_size):
        x = (imgs_tensor[b0:b0 + batch_size].to(dev).float() - mean_t) / std_t
        preds.append(model(x).argmax(1).detach().cpu().numpy())
    return np.concatenate(preds)


def augmented_cache_key(meta, key, checkpoint_hash):
    inputs = [checkpoint_hash, meta["model_revision"], meta["unit_idx"], meta["datasets"][key],
              MEAN, STD, NOISE_SEED_BASE]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def load_saved_bundle_if_complete(meta, key, cache_key):
    try:
        return load_dataset(meta, key, ACT_DIR, bundle_name="m10d_" + key, cache_key=cache_key)[0]
    except (ValueError, TypeError, KeyError, OSError, EOFError) as exc:
        print("Regenerating m10d_%s: %s" % (key, exc), flush=True)
        return None


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = load_meta()
    final_ckpt = CKPT_DIR / "m10d_final.pt"
    if not final_ckpt.exists():
        raise FileNotFoundError("Trained final checkpoint not found: " + str(final_ckpt))

    model_base = build_model(pretrained=True, device=dev)
    model_aug = build_model(pretrained=False, device=dev)
    ck = torch.load(final_ckpt, map_location=dev, weights_only=False)
    model_aug.load_state_dict(ck["model"])
    model_aug.eval()
    model_base.eval()

    dataset = torchvision.datasets.CIFAR10(root=str(ROOT / "data"), train=False, download=False,
                                           transform=torchvision.transforms.ToTensor())
    test_imgs = torch.stack([dataset[i][0] for i in range(len(dataset))])
    test_labels = np.asarray(dataset.targets, dtype=np.int64)
    full_test_base_acc = float((forward_clean_only(model_base, test_imgs, dev) == test_labels).mean())
    full_test_aug_acc = float((forward_clean_only(model_aug, test_imgs, dev) == test_labels).mean())

    clean_base, _ = load_dataset(meta, "clean")
    y_clean_base = aligned_labels(clean_base)
    clean_ct_ids = np.asarray(meta["splits"]["clean_train"], dtype=np.int64)
    clean_base_ids = np.unique(clean_base["image_idx"]).astype(np.int64)
    m_ct_clean = np.isin(clean_base_ids, clean_ct_ids)

    unit_idx = {k: [int(x) for x in v] for k, v in meta["unit_idx"].items()}
    checkpoint_hash = weight_sha256(final_ckpt)
    cache_key = augmented_cache_key(meta, "clean", checkpoint_hash)
    clean_aug = load_saved_bundle_if_complete(meta, "clean", cache_key)
    if clean_aug is None:
        clean_aug = run_image_pass(model_aug, unit_idx, test_imgs, list(test_labels), meta["splits"]["clean"],
                                   sigma=0.0, trials=1, noise_type="pixel_gauss", noise_seed=NOISE_SEED_BASE,
                                   batch_size=int(meta.get("batch_size", 256)), device=dev)
        save_npz(ACT_DIR / "m10d_clean.npz", clean_aug, cache_key=cache_key)
    y_clean_aug = aligned_labels(clean_aug)
    assert np.array_equal(y_clean_base, y_clean_aug)

    aug_noisy, base_noisy = {}, {}
    reused_count = 0
    for s in PIXEL_SIGMAS:
        key = "pix_s%03d" % int(round(s * 100))
        ds_b, info = load_dataset(meta, key)
        bname = "m10d_pix_s%03d" % int(round(s * 100))
        cache_key = augmented_cache_key(meta, key, checkpoint_hash)
        ds_a = load_saved_bundle_if_complete(meta, key, cache_key)
        if ds_a is None:
            ds_a = run_image_pass(model_aug, unit_idx, test_imgs, list(test_labels), meta["splits"]["noisy"],
                                  sigma=s, trials=int(info["trials"]), noise_type="pixel_gauss",
                                  noise_seed=NOISE_SEED_BASE + 1000, batch_size=int(meta.get("batch_size", 256)), device=dev)
            save_npz(ACT_DIR / (bname + ".npz"), ds_a, cache_key=cache_key)
        else:
            reused_count += 1
        assert len(aligned_labels(ds_a)) == len(aligned_labels(ds_b))
        aug_noisy[s] = ds_a
        base_noisy[s] = (ds_b, int(info["trials"]))
    print("Reused %d/8 saved m10d noisy bundles from server disk" % reused_count, flush=True)

    # Clean-fixed probes per model per layer (fit on its own clean_train activations)
    probes_clean = {"base": {}, "aug": {}}
    for tag_m, cl_d, yc_cl in [("base", clean_base, y_clean_base), ("aug", clean_aug, y_clean_aug)]:
        for layer in PROBE_LAYERS:
            A_cl = to_aligned(cl_d, layer)[0][:, 0, :]
            Actr = A_cl[m_ct_clean]
            ytr = yc_cl[m_ct_clean]
            sc, clf, _ = fit_scaler_lr(Actr, ytr, C=LR_C_CLEAN)
            probes_clean[tag_m][layer] = (sc, clf)

    A_pair, B_pair = PAIR_CAT_DOG
    comp = {
        "pair_2afc_protocol": "Cat-vs-dog 2AFC evaluated on noisy_halfB base images (identical split as SDT); PC uses argmax over logits[cat], logits[dog] (= default criterion margin>=0); AUC uses binary y=(label==cat) and score=logit_cat-logit_dog",

        "baseline_model": "Pretrained chenyaofo ResNet-20 (clean-trained)",
        "aug_model": {
            "training": "From scratch on CIFAR-10 train (45,000 train / 5,000 train-split validation for logging only), per-sample Gaussian pixel noise sigma drawn uniformly from {0, 0.02, 0.05, 0.1, 0.2}, RandomCrop(32,4) + HorizontalFlip, SGD lr=0.1 momentum=0.9 wd=5e-4 cosine 160 epochs, batch 128, AMP on server GPU",
            "checkpoint_selection": "Pre-specified FINAL epoch checkpoint (m10d_final.pt, epoch 160); neither validation nor test accuracy was used to select the epoch",
            "final_ckpt_epoch_index": int(ck.get("epoch", -1)) + 1,
            "aug_sigma_choices": ck.get("aug_sigma_choices"),
        },
        "clean_accuracy": {
            "full_cifar10_test_baseline": full_test_base_acc,
            "full_cifar10_test_noise_aug": full_test_aug_acc,
        },
        "per_sigma": {},
        "layer_probes_clean_fixed": {"sigmas": PIXEL_SIGMAS, "base": {l: [] for l in PROBE_LAYERS}, "aug": {l: [] for l in PROBE_LAYERS}},
        "layer_probes_noise_refit": {"sigmas": PIXEL_SIGMAS, "base": {l: [] for l in PROBE_LAYERS}, "aug": {l: [] for l in PROBE_LAYERS}},
    }

    nonconv_total = 0
    for s in PIXEL_SIGMAS:
        ds_a = aug_noisy[s]
        ds_b, Tn = base_noisy[s]
        yb = aligned_labels(ds_b)
        ya = aligned_labels(ds_a)
        assert np.array_equal(yb, ya)
        n_img = len(yb)

        lg_b = to_aligned(ds_b, "logits")[0].reshape(-1, 10)
        lg_a = to_aligned(ds_a, "logits")[0].reshape(-1, 10)
        p_base_t = torch.from_numpy(lg_b).argmax(dim=1).reshape(n_img, Tn)
        p_aug_t = torch.from_numpy(lg_a).argmax(dim=1).reshape(n_img, Tn)
        y_t = torch.from_numpy(np.repeat(yb, Tn)).reshape(n_img, Tn)
        im_b = (p_base_t == y_t).float().mean(dim=1).numpy()
        im_a = (p_aug_t == y_t).float().mean(dim=1).numpy()
        d_mean, d_lo, d_hi = paired_t_ci(im_a - im_b)

        # cat-vs-dog restricted 2AFC on the exact held-out half-B images used by SDT module
        u_ids_ds = np.unique(np.asarray(ds_b["image_idx"], dtype=np.int64))
        m_halfB = np.isin(u_ids_ds, np.asarray(meta["splits"]["noisy_halfB"], dtype=np.int64))
        sel_img = np.flatnonzero(m_halfB & ((yb == A_pair) | (yb == B_pair)))
        yb_sel_rep = np.repeat(yb[sel_img], Tn)
        lg_b_sel = to_aligned(ds_b, "logits")[0][sel_img].reshape(-1, 10)
        lg_a_sel = to_aligned(ds_a, "logits")[0][sel_img].reshape(-1, 10)
        pb2_t = torch.tensor([A_pair, B_pair])[torch.from_numpy(lg_b_sel)[:, [A_pair, B_pair]].argmax(dim=1)].numpy()
        pa2_t = torch.tensor([A_pair, B_pair])[torch.from_numpy(lg_a_sel)[:, [A_pair, B_pair]].argmax(dim=1)].numpy()
        pc2_b = float((pb2_t == yb_sel_rep).mean())
        pc2_a = float((pa2_t == yb_sel_rep).mean())
        m_b_score = (lg_b_sel[:, A_pair] - lg_b_sel[:, B_pair])
        m_a_score = (lg_a_sel[:, A_pair] - lg_a_sel[:, B_pair])
        yb01_sel = (yb_sel_rep == A_pair).astype(int)
        auc_b2 = float(roc_auc_score(yb01_sel, m_b_score))
        auc_a2 = float(roc_auc_score(yb01_sel, m_a_score))
        if (ACT_DIR / "sdt_results.json").exists():
            sdt_ref = json.loads((ACT_DIR / "sdt_results.json").read_text(encoding="utf-8"))
            sdt_sig_idx = sdt_ref["sigma_grid"].index(s) if s in sdt_ref["sigma_grid"] else None
            if sdt_sig_idx is not None:
                assert abs(pc2_b - sdt_ref["thresholds"]["net_default_pc"]["pc_curve"][sdt_sig_idx]) < 1e-9, \
                    "2AFC baseline pc mismatch vs SDT halfB default curve at sigma %g" % s

        comp["per_sigma"][f"{s:g}"] = {
            "acc10_base": float(im_b.mean()), "acc10_aug": float(im_a.mean()),
            "diff_aug_minus_base_ci95": [d_mean, d_lo, d_hi],
            "pair_2afc_pc_base": pc2_b, "pair_2afc_pc_aug": pc2_a,
            "pair_2afc_auc_base": auc_b2, "pair_2afc_auc_aug": auc_a2,
        }

        # Clean-fixed probe accuracies on noisy trials
        labels_rep = np.repeat(yb, Tn)
        for layer in PROBE_LAYERS:
            arr_b_l = to_aligned(ds_b, layer)[0]
            arr_a_l = to_aligned(ds_a, layer)[0]
            Rb = arr_b_l.reshape(-1, arr_b_l.shape[-1])
            Ra = arr_a_l.reshape(-1, arr_a_l.shape[-1])
            sb_c = probes_clean["base"][layer][1].predict(probes_clean["base"][layer][0].transform(Rb))
            sa_c = probes_clean["aug"][layer][1].predict(probes_clean["aug"][layer][0].transform(Ra))
            comp["layer_probes_clean_fixed"]["base"][layer].append(float(np.mean(sb_c == labels_rep)))
            comp["layer_probes_clean_fixed"]["aug"][layer].append(float(np.mean(sa_c == labels_rep)))

        # Noise-refit CV probes on shared spawn engine for this sigma (4 conditions in parallel)
        cond_s, tasks_s = {}, []
        for m_tag, ds_use in [("base", ds_b), ("aug", ds_a)]:
            for layer in PROBE_LAYERS:
                ck = "%s_%s" % (m_tag, layer)
                arr_l = to_aligned(ds_use, layer)[0]
                cond_s[ck] = [arr_l.reshape(-1, arr_l.shape[2])]
                tasks_s.append(("refit", ck, int(arr_l.shape[2]), 0, list(range(int(arr_l.shape[2])))))
        res_s, nc_s = run_spawn_cv_jobs(cond_s, labels_rep, n_img, Tn, tasks_s, method="logreg", C=LR_C_NOISY,
                                        n_splits=3, max_workers=6, cache_dir=ACT_DIR / "_work",
                                        cache_tag="m10d_refit_%g" % s)
        nonconv_total += nc_s
        for m_tag in ["base", "aug"]:
            for layer in PROBE_LAYERS:
                ck = "%s_%s" % (m_tag, layer)
                Ncol = cond_s[ck][0].shape[1]
                im_rf = res_s[("refit", ck, Ncol, 0)]
                comp["layer_probes_noise_refit"][m_tag][layer].append(float(im_rf.mean()))

    comp["n_nonconverged_fits_total"] = int(nonconv_total)
    comp["runtime_seconds"] = round(time.time() - t0, 1)
    save_json(ACT_DIR / "noise_aug_results.json", comp)

    # ---------------- Figure ----------------
    plt = setup_matplotlib()
    from config import COLORS

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    base10 = [comp["per_sigma"][f"{s:g}"]["acc10_base"] for s in PIXEL_SIGMAS]
    aug10 = [comp["per_sigma"][f"{s:g}"]["acc10_aug"] for s in PIXEL_SIGMAS]
    ax = axes[0]
    ax.plot(PIXEL_SIGMAS, base10, "o-", color=COLORS["black"], lw=2.2, label="Baseline ResNet-20 (clean test acc %.1f%%)" % (100 * full_test_base_acc))
    ax.plot(PIXEL_SIGMAS, aug10, "s-", color=COLORS["persimmon"], lw=2.2, label="Noise-augmented ResNet-20 (clean test acc %.1f%%)" % (100 * full_test_aug_acc))
    ax.axhline(0.1, color="gray", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS], fontsize=8.5)
    ax.set_ylim(0, 1.02); ax.set_xlabel("Input Gaussian pixel noise σ"); ax.set_ylabel("10-class accuracy")
    ax.set_title("A. 10-class noise robustness (identical input trials)", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1]
    b2 = [comp["per_sigma"][f"{s:g}"]["pair_2afc_pc_base"] for s in PIXEL_SIGMAS]
    a2 = [comp["per_sigma"][f"{s:g}"]["pair_2afc_pc_aug"] for s in PIXEL_SIGMAS]
    ax.plot(PIXEL_SIGMAS, b2, "o-", color=COLORS["black"], lw=2.2, label="Baseline cat-vs-dog")
    ax.plot(PIXEL_SIGMAS, a2, "s-", color=COLORS["green"], lw=2.2, label="Noise-aug cat-vs-dog")
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS], fontsize=8.5)
    ax.set_ylim(0.4, 1.02); ax.set_xlabel("Input noise σ"); ax.set_ylabel("Cat vs dog accuracy")
    ax.set_title("B. Cat-vs-dog restricted-choice behavior", fontsize=10)
    ax.legend(fontsize=8.5, loc="lower left")

    ax = axes[2]
    for layer, ls in [("pool", "-"), ("layer3", "--")]:
        ax.plot(PIXEL_SIGMAS, comp["layer_probes_clean_fixed"]["base"][layer], ls, color=COLORS["blue"], lw=1.8,
                marker="o" if layer == "pool" else None, label="Baseline clean-fixed probe (%s)" % layer)
        ax.plot(PIXEL_SIGMAS, comp["layer_probes_clean_fixed"]["aug"][layer], ls, color=COLORS["vermillion"], lw=1.8,
                marker="s" if layer == "pool" else None, label="Noise-aug clean-fixed probe (%s)" % layer)
    ax.axhline(0.1, color="gray", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xticks(PIXEL_SIGMAS, labels=[f"{s:g}" for s in PIXEL_SIGMAS], fontsize=8.5)
    ax.set_ylim(0, 1.02); ax.set_xlabel("Input noise σ"); ax.set_ylabel("10-class linear probe accuracy")
    ax.set_title("C. Clean-fixed linear probes on each model's layers", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle("Fig 19. Noise-augmentation training separates training-distribution fragility from architecture limits (M10-D)", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig19_noise_augmentation_robustness.png")
    plt.close(fig)

    print("M10-D eval done. Full test clean acc base=%.4f aug=%.4f, nonconv=%d" % (full_test_base_acc, full_test_aug_acc, nonconv_total))
    for s in [0.05, 0.1, 0.2]:
        e = comp["per_sigma"][f"{s:g}"]
        print(f"  sigma={s}: 10-class base={e['acc10_base']:.4f} -> aug={e['acc10_aug']:.4f} (diff {e['diff_aug_minus_base_ci95'][0]:+.4f} [{e['diff_aug_minus_base_ci95'][1]:+.4f}, {e['diff_aug_minus_base_ci95'][2]:+.4f}])")


if __name__ == "__main__":
    main()
