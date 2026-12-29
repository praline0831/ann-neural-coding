# -*- coding: utf-8 -*-
"""Shared spawn-based cross-validated classifier engine (fork-safe after BLAS initialization).

Design:
  * Uses multiprocessing 'spawn' context -> brand-new clean Python interpreters, no inherited
    OpenBLAS/malloc mutex locks from parent process.
  * Never pickles large arrays to workers: condition arrays are saved once to uncompressed `.npy`
    files on disk and their file paths are passed in initializer payload; each worker loads a
    condition's arrays from OS page cache and caches them for subsequent tasks of that condition.
  * Medium array slicing (column subset by unit indices) is done with PyTorch index_select, and
    Gaussian predictions with PyTorch tensor math, avoiding slow large numpy allocations on hosts
    with heavy THP/memory-reclaim pressure.
  * Supports method='logreg' (StandardScaler + LogisticRegression per fold) and method='gauss'
    (class-conditional mean/variance Gaussian MLE estimated per training fold).

Each task is (job_id, cond_key, N, draw_i, u_list). Returns per-image mean accuracy (averaged over
datasets in cond_paths[cond_key], so a condition can represent R shuffle replicates averaged cleanly).
"""
import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

_W = {}


def _init_worker(payload):
    global _W
    y = np.load(payload["y_path"])
    folds = [(np.load(trp), np.load(tep)) for (trp, tep) in payload["fold_files"]]
    _W = {
        "y": y, "folds": folds, "cond_paths": payload["cond_paths"],
        "fixed_tests": {
            src: [np.load(p, mmap_mode="r") for p in payload["cond_paths"][dst]]
            for src, dst in payload["fixed_tests"].items()
        },
        "n_img": int(payload["n_img"]), "T": int(payload["T"]),
        "method": payload["method"], "C": float(payload["C"]), "eps_v": float(payload["eps_v"]),
        "cache_k": None, "cache_X": None,
    }


def _gauss_predict_fold(R_tr, y_tr, R_te, eps_v):
    C = 10
    Tm = np.stack([R_tr[y_tr == c].mean(axis=0) for c in range(C)], axis=1)  # (U, 10)
    Vv = np.stack([R_tr[y_tr == c].var(axis=0, ddof=1) for c in range(C)], axis=1) + eps_v  # (U, 10)
    mu_t = torch.from_numpy(Tm.T.astype(np.float32))     # (C, U)
    var_t = torch.from_numpy(Vv.T.astype(np.float32))    # (C, U)
    const = 0.5 * torch.log(var_t).sum(dim=-1)
    out = []
    for b0 in range(0, len(R_te), 1000):
        rb = torch.from_numpy(np.ascontiguousarray(R_te[b0:b0 + 1000], dtype=np.float32))[:, None, :]
        ll = -0.5 * ((rb - mu_t[None, :, :]) ** 2 / var_t[None, :, :]).sum(dim=-1) - const[None, :]
        out.append(ll.argmax(dim=1).numpy())
    return np.concatenate(out)


def _work(task):
    job_id, cond_key, N, draw_i, u_list = task
    W = _W
    if W["cache_k"] != cond_key:
        W["cache_X"] = [np.load(p, mmap_mode="r") for p in W["cond_paths"][cond_key]]
        W["cache_k"] = cond_key
    y, folds, n_img, T = W["y"], W["folds"], W["n_img"], W["T"]
    u_t = torch.tensor(u_list, dtype=torch.long)

    im_per_ds = []
    fixed_tests = W["fixed_tests"].get(cond_key, ())
    fixed_hits = np.zeros(len(y), dtype=np.float64) if fixed_tests else None
    nonconv = 0
    for XX in W["cache_X"]:
        sums = np.zeros(n_img, dtype=np.float64)
        cnts = np.zeros(n_img, dtype=np.float64)
        for tr, te in folds:
            X_tr = np.asarray(XX[tr])[:, u_list]
            X_te = np.asarray(XX[te])[:, u_list]
            if W["method"] == "logreg":
                with warnings.catch_warnings(record=True) as wlist:
                    warnings.simplefilter("always", ConvergenceWarning)
                    sc = StandardScaler().fit(X_tr)
                    clf = LogisticRegression(C=W["C"], solver="lbfgs", max_iter=300, tol=1e-3)
                    clf.fit(sc.transform(X_tr), y[tr])
                    pred = clf.predict(sc.transform(X_te))
                    # Reuse this exact fit. Only held-out rows may enter the extra test.
                    for test in fixed_tests:
                        test_pred = clf.predict(sc.transform(test[np.ix_(te, u_list)]))
                        fixed_hits[te] += test_pred == y[te]
                nonconv += sum(issubclass(w.category, ConvergenceWarning) for w in wlist)
            elif W["method"] == "gauss":
                pred = _gauss_predict_fold(X_tr, y[tr], X_te, W["eps_v"])
            else:
                raise ValueError("Unknown method " + W["method"])
            del X_tr, X_te
            te_g = np.asarray(te, dtype=np.int64) // T
            hit = (pred == y[te]).astype(np.float64)
            sums += np.bincount(te_g, weights=hit, minlength=n_img)
            cnts += np.bincount(te_g, minlength=n_img)
        im_mean_ds = sums / np.maximum(cnts, 1.0)
        im_per_ds.append(im_mean_ds.tolist())

    im_mean = np.mean(np.asarray(im_per_ds, dtype=np.float64), axis=0)
    fixed_mean = None
    if fixed_tests:
        fixed_mean = fixed_hits.reshape(n_img, T).mean(axis=1) / len(fixed_tests)
    return (job_id, cond_key, int(N), int(draw_i)), im_mean.tolist(), int(nonconv), fixed_mean


def run_spawn_cv_jobs(cond_arrays, y, n_img, T, tasks, method="logreg", C=0.1, n_splits=3,
                      max_workers=6, cache_dir=None, cache_tag="cv", eps_v=1e-3, train_trials_per_img=None,
                      fixed_tests=None):
    """Run cross-validated evaluations on a spawn pool.

    cond_arrays: dict cond_key(str) -> list of 2-D arrays (n_samples, U_j) for this condition.
        Note: arrays inside a condition's list may differ in column count ONLY if u indices stay valid
        for all of them (in our pipeline they have identical U_j). Per-image accuracies are averaged
        across the datasets in the list.
    tasks: list of tuples (job_id_str, cond_key_str, N, draw_i, u_array_or_list).
        Results keyed by the tuple (job_id_str, cond_key_str, int(N), int(draw_i)).
    fixed_tests: optional logreg mapping {training condition: extra test condition}.
        Reuse the training fold's scaler and classifier on the same held-out rows
        of every target replicate. Results use the original key + (test condition,).
    Returns (results_dict, n_nonconverged_total).
    """
    fixed_tests = fixed_tests or {}
    for src, dst in fixed_tests.items():
        if method != "logreg" or len(cond_arrays[src]) != 1 or not cond_arrays[dst]:
            raise ValueError("Fixed tests require one logreg training matrix and at least one test matrix")
        shape = cond_arrays[src][0].shape
        if shape[0] != n_img * T or any(x.shape != shape for x in cond_arrays[dst]):
            raise ValueError("Fixed tests require matching trial and unit dimensions")
    cache_dir = Path(cache_dir) if cache_dir is not None else Path("activations") / "_work"
    cache_dir = Path(cache_dir) / cache_tag
    cache_dir.mkdir(parents=True, exist_ok=True)

    cond_paths = {}
    for cond_key, arr_list in cond_arrays.items():
        safe = "".join(ch if ch.isalnum() else "_" for ch in cond_key)[:60]
        paths = []
        for idx_a, arr in enumerate(arr_list):
            fp = cache_dir / ("cond_%s_%d.npy" % (safe, idx_a))
            arr_np = np.asarray(arr)
            tmp_fp = fp.with_suffix(".tmp.npy")
            np.save(str(tmp_fp), arr_np)
            os.replace(str(tmp_fp), str(fp))
            paths.append(str(fp.resolve()))
        cond_paths[cond_key] = paths

    y_arr = np.asarray(y, dtype=np.int64)
    y_path = cache_dir / "y_labels.npy"
    np.save(str(y_path), y_arr)

    groups_arr = np.repeat(np.arange(int(n_img), dtype=np.int64), int(T))
    n_samples = len(y_arr)
    folds = list(GroupKFold(n_splits=n_splits).split(np.zeros((n_samples, 1)), y_arr, groups_arr))
    if train_trials_per_img is None:
        train_trials_per_img = 4 if method == "logreg" else 10
    fold_files = []
    for f_i, (tr, te) in enumerate(folds):
        tr_sorted = np.sort(np.asarray(tr, dtype=np.int64))
        g_tr = groups_arr[tr_sorted]
        starts = np.flatnonzero(np.r_[True, g_tr[1:] != g_tr[:-1]])
        tr_sub_parts = [tr_sorted[s:s + train_trials_per_img] for s in starts]
        tr_use = np.sort(np.concatenate(tr_sub_parts)) if tr_sub_parts else np.array([], dtype=np.int64)
        te_use = np.sort(np.asarray(te, dtype=np.int64))
        trp = cache_dir / ("fold_%d_tr.npy" % f_i)
        tep = cache_dir / ("fold_%d_te.npy" % f_i)
        np.save(str(trp), tr_use)
        np.save(str(tep), te_use)
        fold_files.append((str(trp.resolve()), str(tep.resolve())))

    payload = {
        "y_path": str(y_path.resolve()), "fold_files": fold_files, "cond_paths": cond_paths,
        "fixed_tests": fixed_tests,
        "n_img": int(n_img), "T": int(T), "method": method, "C": float(C), "eps_v": float(eps_v),
    }

    task_tuples = [(str(jid), str(ck), int(N), int(d), [int(x) for x in u]) for (jid, ck, N, d, u) in tasks]
    task_tuples.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

    results = {}
    nonconv_total = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx,
                             initializer=_init_worker, initargs=(payload,)) as pool:
        for key_t, im_list, nc, fixed_mean in pool.map(_work, task_tuples, chunksize=2):
            results[key_t] = np.asarray(im_list, dtype=np.float64)
            if fixed_mean is not None:
                results[key_t + (fixed_tests[key_t[1]],)] = fixed_mean
            nonconv_total += nc
    return results, int(nonconv_total)
