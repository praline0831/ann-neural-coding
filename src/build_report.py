# -*- coding: utf-8 -*-
"""Build 报告.md and README.md deterministically from templates and result JSONs.

Every result table comes from export_tables.build_all_tables(ACT_DIR) and every numeric
placeholder in prose comes from JSON metadata/result files (or config constants).
Never hand-edit 报告.md or README.md directly; edit report_src/*_template.md and rerun.

Usage from repo root:
  python src/build_report.py             # regenerate 报告.md, README.md, and tables/*.md
  python src/build_report.py --verify    # byte-level check that committed files match generation
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from export_tables import build_all_tables  # noqa: E402
from matched_summary import load_summary  # noqa: E402

PLACEHOLDER_RE = re.compile(r"\{\{(table|get):([^}]+)\}\}")

JSON_SOURCES = {
    "meta": "meta.json",
    "basics": "basics_results.json",
    "sdt": "sdt_results.json",
    "dec": "decoding_results.json",
    "info": "info_results.json",
    "noise": "noise_results.json",
    "cs": "corr_sweep_results.json",
    "ino": "internal_noise_results.json",
    "rot": "rotation_results.json",
    "na": "noise_aug_results.json",
    "matched": "matched_seed_summary.json",
    "rob": "robustness_results.json",
}

AUDIT_JSON_SOURCES = {
    "runall": "run_all_summary.json",
    "traindone": "m10d_train_done.json",
}

FORBIDDEN_TRACE_PHRASES = ["旧报告", "原版报告", "写反了", "之前写错", "修订前报告"]


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def resolve_path(ctx, path):
    """Resolve dot path with longest-dictionary-key matching (supports keys like '0.1') and int list indices."""
    parts = path.strip().split(".")
    ns = parts[0]
    if ns not in ctx:
        raise KeyError("Unknown context namespace '%s' in path '%s'" % (ns, path))
    cur = ctx[ns]
    rest = ".".join(parts[1:]) if len(parts) > 1 else ""
    while rest:
        if isinstance(cur, dict):
            candidates = [k for k in cur.keys() if rest == k or rest.startswith(str(k) + ".")]
            if not candidates:
                raise KeyError("Key '%s' not found under '%s' (available: %s)" % (rest, path, list(cur.keys())[:20]))
            best = max(candidates, key=len)
            cur = cur[best]
            rest = rest[len(str(best)):]
            if rest.startswith("."):
                rest = rest[1:]
        elif isinstance(cur, (list, tuple)):
            k_str = rest.split(".", 1)[0]
            idx = int(k_str)
            cur = cur[idx]
            rest = rest[len(k_str):]
            if rest.startswith("."):
                rest = rest[1:]
        else:
            raise KeyError("Cannot index scalar at '%s' with remaining '%s'" % (path, rest))
    return cur


def _fnum(v, nd):
    return f"{float(v):.{nd}f}"


def format_value(val, fmt):
    fmt = (fmt or "raw").strip()
    if fmt == "raw":
        if isinstance(val, bool):
            return "是" if val else "否"
        if isinstance(val, float):
            return f"{val:.6g}"
        if isinstance(val, (list, tuple)):
            return ", ".join(format_value(v, "raw") for v in val)
        return str(val)
    if fmt == "int":
        return str(int(round(float(val))))
    kind, _, arg = fmt.partition(":")
    nd = int(arg) if arg else {"pct": 1, "pp": 2, "spp": 2, "num": 3, "ci": 4, "ppci": 2}.get(kind, 3)
    if kind == "pct":
        return f"{100.0 * float(val):.{nd}f}%"
    if kind == "num":
        return _fnum(val, nd)
    if kind == "pp":
        return f"{100.0 * float(val):.{nd}f}"
    if kind == "spp":
        return f"{100.0 * float(val):+.{nd}f}"
    if kind == "ci":
        arr = [float(x) for x in val]
        if len(arr) == 2:
            return f"[{_fnum(arr[0], nd)}, {_fnum(arr[1], nd)}]"
        if len(arr) == 3:
            return f"{_fnum(arr[0], nd)} [{_fnum(arr[1], nd)}, {_fnum(arr[2], nd)}]"
        raise ValueError("ci format expects 2 or 3 elements, got %s" % (arr,))
    if kind == "ppci":
        arr = [100.0 * float(x) for x in val]
        if len(arr) == 2:
            return f"[{arr[0]:+.{nd}f}, {arr[1]:+.{nd}f}]"
        if len(arr) == 3:
            return f"{arr[0]:+.{nd}f} [{arr[1]:+.{nd}f}, {arr[2]:+.{nd}f}]"
        raise ValueError("ppci format expects [lo, hi] or [mean, lo, hi]")
    raise ValueError("Unknown format '%s'" % fmt)


def validate_provenance(ctx):
    import config as cfg

    if ctx["meta"].get("model_revision") != cfg.MODEL_REVISION:
        raise ValueError("meta.json model revision does not match src/config.py")
    if ctx["meta"].get("weight_sha256") != cfg.PRETRAINED_WEIGHT_SHA256:
        raise ValueError("meta.json pretrained weight hash does not match src/config.py")
    if ctx["noise"]["shuffle_cv"].get("C") != cfg.LR_C_SHUFFLE:
        raise ValueError("noise_results.json LogReg C does not match src/config.py")
    if (ctx["na"]["aug_model"].get("final_ckpt_epoch_index") != 160
            or ctx["traindone"].get("epochs") != 160 or ctx["train_last"].get("epoch") != 160):
        raise ValueError("M10-D results and archived training records must match the reported epoch 160")
    pair = ctx["matched"]
    training = pair["training"]
    if training["epochs"] != 160 or training["model_revision"] != cfg.MODEL_REVISION:
        raise ValueError("Expected 160 matched epochs with the configured model revision")
    if (pair["primary_sigma"] != 0.1 or pair["noise_seed"] != cfg.NOISE_SEED_BASE + 1000
            or pair["fixed_probe_C"] != cfg.LR_C_CLEAN
            or any(pair["split_hashes"][k] != ctx["meta"]["split_hashes"][k] for k in ("noisy", "clean_train"))):
        raise ValueError("Matched evaluation differs from the main test or probe protocol")
    probe, ref = pair["probe_protocol"], ctx["dec"]["lr_params"]
    if (pair["probe_train_images"] != len(ctx["meta"]["splits"]["clean_train"])
            or pair["probe_batch_size"] != ctx["meta"]["batch_size"]
            or probe["cv_folds"] != ref["cv_folds"] or probe["cv_C"] != ref["noise_C"]
            or probe["cv_train_trials"] != ref["train_trials_per_image_logreg"]
            or probe["same_images_C"] != pair["fixed_probe_C"] or probe["same_images_trials"] != 1):
        raise ValueError("Probe comparison differs from the reported refit or same-image protocol")
    for layer, result in ctx["cs"]["layers"].items():
        if result.get("cv_folds") != cfg.CORR_CV_FOLDS:
            raise ValueError("corr_sweep_results.json CV folds mismatch for " + layer)
    for layer in ("pool", "layer3"):
        available = set(ctx["rob"]["main_gaussian_reference"][layer])
        if not {"0.05", "0.1", "0.2"}.issubset(available):
            raise ValueError("Missing same-image Gaussian references for Fig 20B in " + layer)


def build_context(act_dir, repo_root):
    import config as cfg_mod

    act_dir = Path(act_dir)
    ctx = {}
    for ns, fn in JSON_SOURCES.items():
        p = act_dir / fn
        if not p.exists():
            raise FileNotFoundError("Missing required result file: %s" % p)
        ctx[ns] = load_json(p)
    if ctx["matched"] != load_summary(act_dir):
        raise ValueError("Matched training summary is stale. Run analyze_matched.py --summarize-only")

    # These are reference measurements from the archived server run. Local logs
    # can be incomplete and run_all.py writes its summary after building the report.
    audit = Path(repo_root) / "audit"
    for ns, fn in AUDIT_JSON_SOURCES.items():
        ctx[ns] = load_json(audit / fn)
    train_log = audit / "m10d_train_log.jsonl"
    rows = [json.loads(line) for line in train_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    ctx["train_first"] = rows[0]
    ctx["train_last"] = rows[-1]
    ctx["train_n_logged_epochs"] = len(rows)

    ctx["cfg"] = {
        "PIXEL_SIGMAS": list(cfg_mod.PIXEL_SIGMAS),
        "TRIALS_NOISY": cfg_mod.TRIALS_NOISY,
        "N_UNITS_PER_LAYER": cfg_mod.N_UNITS_PER_LAYER,
        "N_POOL_UNITS": cfg_mod.N_POOL_UNITS,
        "UNIT_SEED": cfg_mod.UNIT_SEED,
        "SPLIT_SEED": cfg_mod.SPLIT_SEED,
        "N_CLEAN_PER_CLASS": cfg_mod.N_CLEAN_PER_CLASS,
        "N_NOISY_PER_CLASS": cfg_mod.N_NOISY_PER_CLASS,
        "N_ROB_PER_CLASS": cfg_mod.N_ROB_PER_CLASS,
        "ROT_PER_CLASS": cfg_mod.ROT_PER_CLASS,
        "LR_C_CLEAN": cfg_mod.LR_C_CLEAN,
        "LR_C_NOISY": cfg_mod.LR_C_NOISY,
        "CORR_CV_FOLDS": cfg_mod.CORR_CV_FOLDS,
        "MODEL_REVISION": cfg_mod.MODEL_REVISION,
        "N_BOOTSTRAP": cfg_mod.N_BOOTSTRAP,
        "MIN_MEAN_ACTIVE": cfg_mod.MIN_MEAN_ACTIVE,
        "PAIR_CAT_DOG": list(cfg_mod.PAIR_CAT_DOG),
        "CLASSES": list(cfg_mod.CLASSES),
        "CLASSES_ZH": list(cfg_mod.CLASSES_ZH),
        "MASK_PS": list(cfg_mod.MASK_PS),
        "ROB_SIGMAS": list(cfg_mod.ROB_SIGMAS),
        "UNIF_SIGMAS": list(cfg_mod.UNIF_SIGMAS),
    }

    splits = ctx["meta"]["splits"]
    main_names = ["clean", "noisy", "rob", "rot"]
    overlaps = []
    for i in range(len(main_names)):
        for j in range(i + 1, len(main_names)):
            inter = set(splits[main_names[i]]) & set(splits[main_names[j]])
            overlaps.append(len(inter))
    clean_full_base = ctx["na"]["clean_accuracy"]["full_cifar10_test_baseline"]
    clean_full_aug = ctx["na"]["clean_accuracy"]["full_cifar10_test_noise_aug"]
    _, fixed_lo, fixed_hi = ctx["dec"]["by_layer"]["pool"]["per_sigma"]["0.1"]["diff_vs_net_ci95"]["lr_clean_fixed"]

    ctx["computed"] = {
        "pool_fixed_ci_position": (
            "区间完全低于 0" if fixed_hi < 0 else "区间完全高于 0" if fixed_lo > 0 else "区间包含 0"
        ),
        "sdt_recompute_note": ctx["sdt"]["protocol"].get("representative_recompute", ""),
        "split_max_pairwise_overlap_images": max(overlaps),
        "clean_total_images": len(splits["clean"]),
        "clean_halfA_count": len(splits["clean_train"]),
        "clean_val_count": len(splits["clean_val"]),
        "noisy_total_images": len(splits["noisy"]),
        "noisy_halfA_count": len(splits["noisy_halfA"]),
        "noisy_halfB_count": len(splits["noisy_halfB"]),
        "clean_full_diff_frac": clean_full_aug - clean_full_base,
        "clean_full_diff_pp_signed": 100.0 * (clean_full_aug - clean_full_base),
        "clean_full_drop_pp": 100.0 * (clean_full_base - clean_full_aug),
        "pool_cv2_at_01_over_layer3_single_cv2": (
            ctx["basics"]["cv2_by_sigma"]["single"]["pool"]["median"][4]
            / ctx["basics"]["cv2_by_sigma"]["single"]["layer3"]["median"][4]
        ),
        "cv2_elem_excess_pct": 100.0 * (
            ctx["ino"]["matched_pair_selection"]["cv2_elem"] / ctx["ino"]["matched_pair_selection"]["cv2_pix"] - 1.0
        ),
        "cv2_chan_excess_pct": 100.0 * (
            ctx["ino"]["matched_pair_selection"]["cv2_chan"] / ctx["ino"]["matched_pair_selection"]["cv2_pix"] - 1.0
        ),
        "cs_pool_sim1_real_abs_diff_pp": 100.0 * abs(
            ctx["cs"]["layers"]["pool"]["rho_cv_acc"]["1"]["mean"][4] - ctx["cs"]["layers"]["pool"]["real_anchor"]["mean"][4]
        ),
        "cs_l3_sim1_real_abs_diff_pp": 100.0 * abs(
            ctx["cs"]["layers"]["layer3"]["rho_cv_acc"]["1"]["mean"][4] - ctx["cs"]["layers"]["layer3"]["real_anchor"]["mean"][4]
        ),
        "preble_iso_over_sig_damage_ratio_s005": abs(
            ctx["ino"]["fc_activation_noise_probe"]["by_ext_sigma"]["0.05"]["curves"]["isotropic"]["diff_vs_baseline"][3]
        ) / abs(
            ctx["ino"]["fc_activation_noise_probe"]["by_ext_sigma"]["0.05"]["curves"]["signal_aligned"]["diff_vs_baseline"][3]
        ),
        "base_pool_01_refit_minus_cf_pp": 100.0 * (
            ctx["dec"]["by_layer"]["pool"]["per_sigma"]["0.1"]["acc"]["lr_noise_refit_cv"]
            - ctx["dec"]["by_layer"]["pool"]["per_sigma"]["0.1"]["acc"]["lr_clean_fixed"]
        ),
        "aug_pool_01_abs_refit_cf_diff_pp": abs(100.0 * (
            ctx["na"]["layer_probes_noise_refit"]["aug"]["pool"][4]
            - ctx["na"]["layer_probes_clean_fixed"]["aug"]["pool"][4]
        )),
        "dec_pool_refit_001_minus_01_pp": 100.0 * (
            ctx["dec"]["by_layer"]["pool"]["per_sigma"]["0.01"]["acc"]["lr_noise_refit_cv"]
            - ctx["dec"]["by_layer"]["pool"]["per_sigma"]["0.1"]["acc"]["lr_noise_refit_cv"]
        ),
        "template_pool_01_min_acc": min(
            ctx["dec"]["by_layer"]["pool"]["per_sigma"]["0.1"]["acc"][k]
            for k in ("wta", "pref_vote_centered", "poisson_mle_full", "poisson_no_f_term", "gauss_clean_mle")
        ),
        "template_pool_01_max_acc": max(
            ctx["dec"]["by_layer"]["pool"]["per_sigma"]["0.1"]["acc"][k]
            for k in ("wta", "pref_vote_centered", "poisson_mle_full", "poisson_no_f_term", "gauss_clean_mle")
        ),
        "shallow_clean_mi_over_layer3_ratio": (
            sum(ctx["info"]["per_unit"]["clean"][l]["mi_median"] for l in ("relu", "layer1", "layer2")) / 3.0
        ) / ctx["info"]["per_unit"]["clean"]["layer3"]["mi_median"],
    }
    validate_provenance(ctx)
    return ctx


def render_template(text, ctx, tables):
    def repl(m):
        kind, body = m.group(1), m.group(2).strip()
        if kind == "table":
            name = body
            if name not in tables:
                raise KeyError("Unknown table name '%s' (available: %s)" % (name, sorted(tables.keys())))
            return tables[name]
        body_norm = body.replace("\\|", "|")
        parts = body_norm.split("|")
        path = parts[0].strip()
        fmt = parts[1].strip() if len(parts) > 1 else "raw"
        val = resolve_path(ctx, path)
        if val is None:
            raise ValueError("Resolved None for placeholder '%s' (refuse to print None silently)" % body)
        return format_value(val, fmt)

    out = PLACEHOLDER_RE.sub(repl, text)
    if PLACEHOLDER_RE.search(out) or re.search(r"\{\{(table|get)\b", out):
        raise AssertionError("Unresolved placeholder remains after rendering")
    for ph in FORBIDDEN_TRACE_PHRASES:
        assert ph not in out, "Forbidden revision-trace phrase '%s' found in generated document" % ph
    return out


def validate_generated_markdown(name, text, repo_root):
    assert not PLACEHOLDER_RE.search(text), "Unresolved placeholder in " + name
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            block, start = [], i + 1
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                assert chr(13) not in lines[i], "CR inside table line at %s:%d" % (name, i + 1)
                block.append(lines[i])
                i += 1
            counts = {b.count("|") for b in block}
            assert len(counts) == 1, "Inconsistent GFM table columns in %s starting line %d: %s" % (name, start, counts)
        else:
            i += 1
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
        rel_img = m.group(1)
        assert (Path(repo_root) / rel_img).exists(), "Image missing referenced by %s: %s" % (name, rel_img)
    stripped_code = re.sub(r"`[^`]*`", "", text)
    assert not re.search(r"\bNaN\b|\bnan\b", stripped_code), "NaN literal in " + name


def generate(repo_root=ROOT, write_tables=True):
    repo_root = Path(repo_root)
    act_dir = repo_root / "activations"
    ctx = build_context(act_dir, repo_root)
    tables = build_all_tables(act_dir)

    tpl_dir = repo_root / "report_src"
    report_tpl = (tpl_dir / "报告_template.md").read_text(encoding="utf-8")
    readme_tpl = (tpl_dir / "README_template.md").read_text(encoding="utf-8")

    report_out = render_template(report_tpl, ctx, tables)
    readme_out = render_template(readme_tpl, ctx, tables)
    validate_generated_markdown("报告.md", report_out, repo_root)
    validate_generated_markdown("README.md", readme_out, repo_root)

    if write_tables:
        tdir = repo_root / "tables"
        tdir.mkdir(parents=True, exist_ok=True)
        for name, content in tables.items():
            (tdir / (name + ".md")).write_bytes((content + "\n").encode("utf-8"))

    return {
        "报告.md": report_out,
        "README.md": readme_out,
    }, len(tables)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Check generated files match committed files byte-for-byte")
    args = ap.parse_args()

    outputs, n_tables = generate(write_tables=not args.verify)
    if args.verify:
        ok = True
        for name, expected in outputs.items():
            p = ROOT / name
            if not p.exists():
                print("MISSING %s" % name)
                ok = False
                continue
            actual_bytes = p.read_bytes()
            expected_bytes = expected.encode("utf-8")
            if actual_bytes != expected_bytes:
                print("MISMATCH %s (disk %d bytes vs generated %d bytes)" % (name, len(actual_bytes), len(expected_bytes)))
                ok = False
            else:
                print("OK %s (%d bytes, exact byte match)" % (name, len(expected_bytes)))
        if not ok:
            print("VERIFY FAILED: run `python src/build_report.py` to regenerate.")
            sys.exit(1)
        print("VERIFY PASSED: both documents match deterministic generation (%d embedded tables)." % n_tables)
    else:
        for name, content in outputs.items():
            (ROOT / name).write_bytes(content.encode("utf-8"))
            print("Wrote %s (%d bytes)" % (ROOT / name, len(content.encode("utf-8"))))
        print("Wrote %d Markdown tables under tables/ (gitignored)." % n_tables)


if __name__ == "__main__":
    main()
