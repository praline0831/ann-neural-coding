# -*- coding: utf-8 -*-
"""Generate Markdown tables directly from result JSONs (single source of truth for report numbers).

Used by build_report.py via {{table:TABLE_NAME}} placeholders, and runnable standalone to write
tables/<TABLE_NAME>.md files into tables/ for direct inspection.
"""
import json
import math
from pathlib import Path
from statistics import NormalDist

LAYERS_S = ["relu", "layer1", "layer2", "layer3", "pool"]
SIG_STRS = ["0.01", "0.02", "0.03", "0.05", "0.1", "0.2", "0.3", "0.4"]


def fnum(v, nd=3):
    if v is None:
        return "—"
    try:
        x = float(v)
    except Exception:
        return str(v)
    if not math.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


def pct(v, nd=2):
    if v is None:
        return "—"
    x = float(v)
    if not math.isfinite(x):
        return "—"
    return f"{100.0 * x:.{nd}f}%"


def pp(v, nd=2, sign=False):
    if v is None:
        return "—"
    x = 100.0 * float(v)
    if not math.isfinite(x):
        return "—"
    if sign:
        return f"{x:+.{nd}f}"
    return f"{x:.{nd}f}"


def sci(v):
    if v is None:
        return "—"
    x = float(v)
    if not math.isfinite(x):
        return "—"
    if x != 0.0 and (abs(x) < 1e-3 or abs(x) >= 1e4):
        return f"{x:.2e}"
    return f"{x:.4f}"


STATUS_ZH = {
    "interpolated": "对数噪声轴插值可测",
    "below_crit_at_min_sigma": "最小噪声档已低于 75%",
    "never_reaches_crit": "未降到 75% 或全程高于 75%",
}


def star_ci(entry, nd=4):
    st = entry.get("sigma_star")
    ci = entry.get("ci95")
    status_zh = STATUS_ZH.get(entry.get("status", ""), entry.get("status", ""))
    if st is None:
        return f"不可测（{status_zh}）"
    if ci is not None:
        return f"{st:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
    return f"{st:.{nd}f}（区间不可估）"


def diff_ci(d3, nd=2, scale100=True):
    """d3 = [mean, lo, hi]; format as percentage points with sign."""
    if d3 is None:
        return "—"
    m, lo, hi = d3[0], d3[1], d3[2]
    if m is None or lo is None or hi is None:
        return "—"
    if scale100:
        # Preserve the direction for tiny effects that would display as -0.00.
        digits = nd + 1 if m and round(100 * m, nd) == 0 else nd
        return f"{100*m:+.{digits}f} [{100*lo:+.{nd}f}, {100*hi:+.{nd}f}]"
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def md_table(headers, rows):
    all_rows = [list(headers)] + [list(r) for r in rows]
    for row in all_rows:
        assert len(row) == len(headers), "Row column count mismatch in md_table: %s vs %d headers" % (row, len(headers))
        for cell in row:
            assert "|" not in str(cell), "Raw pipe '|' inside Markdown table cell breaks GFM column splitting: %r" % (cell,)
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def load_json(act_dir, name):
    p = Path(act_dir) / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_all_tables(act_dir):
    act_dir = Path(act_dir)
    T = {}

    basics = load_json(act_dir, "basics_results.json")
    if basics:
        rows = []
        for l in LAYERS_S:
            s = basics["clean_sparseness"][l]
            cv_single = basics["cv2_by_sigma"]["single"][l]["median"][4]  # index 4 = sigma 0.1
            rows.append([l, str(s["n_active"]) + "/" + str(s["n_units"]), fnum(s["s_class_median"]), fnum(s["s_class_q1"]) + "–" + fnum(s["s_class_q3"]),
                         pct(s["zero_fraction_clean_mean"], 1), fnum(cv_single, 3)])
        T["basics_sparseness_cv"] = md_table(
            ["层（单空间位置单元）", "活跃单元数/抽样数", "类别均值稀疏度 S 中位数", "S 四分位区间（25%–75%）", "clean 单图零激活比例", "σ=0.1 时 CV² 中位数"], rows)

        gap_rows = []
        for k in ["gap_relu", "gap_layer1", "gap_layer2", "gap_layer3"]:
            cv_m = basics["cv2_by_sigma"]["gap"][k]["median"]
            cv_01 = cv_m[4]
            gap_rows.append([k, fnum(cv_m[0], 4), fnum(cv_m[2], 4), fnum(cv_01, 4), fnum(cv_m[-1], 4)])
        T["basics_gap_cv"] = md_table(["通道空间均值特征（GAP）", "σ=0.01 时 CV² 中位", "σ=0.03 时 CV² 中位", "σ=0.1 时 CV² 中位", "σ=0.4 时 CV² 中位"], gap_rows)

    sdt = load_json(act_dir, "sdt_results.json")
    if sdt:
        th = sdt["thresholds"]
        lbl_map = [
            ("net_default_pc", "网络默认 fc argmax（固定判据，行为参照）"),
            ("net_margin_learnA_pc", "网络 logit 差 margin（半 A 学判据阈值）"),
            ("unit_medfixed_learnA_pc", f"中位表现固定单元 #{sdt['median_perf_unit_selected_on_halfA']['unit_index']}（半 A 学阈值）"),
            ("unit_pop_mean_learnA_pc", "随机固定单元期望曲线（跨单元平均正确率，半 A 学阈值）"),
            ("unit_rep_learnA_pc", f"代表单元 #{sdt['best_unit_selected_on_halfA']['unit_index']}（半 A 学阈值）"),
            ("unit_rep_cleanfix_pc", f"代表单元 #{sdt['best_unit_selected_on_halfA']['unit_index']}（干净固定阈值）"),
            ("lr_clean_pool_pc", "干净训练固定 2AFC LogReg（pool，固定判据）"),
            ("lr_clean_layer3_pc", "干净训练固定 2AFC LogReg（layer3，固定判据）"),
            ("lr_refit_pool_pc", "噪声重拟合 2AFC LogReg（pool，半 A 训练与学阈值）"),
            ("lr_refit_layer3_pc", "噪声重拟合 2AFC LogReg（layer3，半 A 训练与学阈值）"),
        ]
        rows = []
        for k, lab in lbl_map:
            e = th.get(k, {})
            rows.append([lab, star_ci(e), STATUS_ZH.get(e.get("status", ""), str(e.get("status", ""))), str(e.get("n_leaveout_measurable", "—")) + "/10"])
        T["sdt_sigma_thresholds"] = md_table(
            ["读出方式与判据规则（均在留出半 B 测试）", "阈值 σ*（75% 正确率对应噪声）及 95% CI", "曲线阈值状态", "jackknife 可测组数"], rows)

        rows2 = []
        keys2 = [("net_default_pc", "网络默认 fc"), ("lr_clean_pool_pc", "干净固定 LR pool"), ("lr_refit_pool_pc", "重拟合 LR pool"),
                 ("lr_clean_layer3_pc", "干净固定 LR layer3"), ("lr_refit_layer3_pc", "重拟合 LR layer3")]
        show_sig_idx = [0, 2, 3, 4, 5]
        for s_idx in show_sig_idx:
            sv = sdt["sigma_grid"][s_idx]
            row = ["σ=" + f"{sv:g}"] + [pct(th[k]["pc_curve"][s_idx], 1) for k, _ in keys2]
            rows2.append(row)
        T["sdt_pc_table"] = md_table(["噪声档", "网络默认 fc", "干净固定 LR pool", "重拟合 LR pool", "干净固定 LR layer3", "重拟合 LR layer3"], rows2)

        au = sdt["all_units_thresholds"]
        rows3 = []
        for kk, lab in [("halfA_learned", "噪声半 A 学阈值、半 B 测试（两边同规则）"), ("clean_fixed", "干净集学阈值并固定（两边同规则）")]:
            d = au[kk]
            rows3.append([lab, str(d["n_measurable_both"]), pct(d["frac_unit_sigma_less_than_net"], 1),
                          fnum(d["median_unit_sigma"], 4), fnum(d["median_net_sigma"], 4),
                          fnum(d["median_unit_over_net_ratio"], 3), fnum(d["q1_ratio"], 3) + "–" + fnum(d["q3_ratio"], 3),
                          fnum(d["median_net_over_unit_ratio"], 2)])
        T["sdt_allunits_threshold"] = md_table(
            ["两边统一判据规则", "双阈值可测单元数", "单元 σ* 低于网络比例", "单元 σ* 中位", "网络 σ* 中位", "单元/网络比值中位", "比值 IQR", "网络/单元比值中位"], rows3)
        nd = NormalDist()
        def auc_to_dprime(arr):
            out = []
            for x in arr:
                if x is None or not (0.0 < float(x) < 1.0):
                    out.append("—")
                else:
                    out.append(fnum(math.sqrt(2.0) * nd.inv_cdf(float(x)), 2))
            return out
        T["sdt_aucs"] = (
            "| 指标 | " + " | ".join("σ=" + s for s in SIG_STRS) + " |\n| --- | " + " | ".join(["---"] * len(SIG_STRS)) + " |\n" +
            "\n".join("| " + r[0] + " | " + " | ".join(r[1:]) + " |" for r in [
                ["网络 logit margin AUC"] + [fnum(x, 3) for x in sdt["auc_curves"]["net_margin"]],
                ["网络 logit margin $d'$（等方差高斯换算）"] + auc_to_dprime(sdt["auc_curves"]["net_margin"]),
                ["重拟合 LR layer3 AUC"] + [fnum(x, 3) for x in sdt["auc_curves"]["lr_refit_layer3"]],
                ["干净固定 LR pool AUC"] + [fnum(x, 3) for x in sdt["auc_curves"]["lr_clean_pool"]],
                ["代表单元 AUC"] + [fnum(x, 3) for x in sdt["auc_curves"]["unit_rep"]],
                ["代表单元 $d'$（等方差高斯换算）"] + auc_to_dprime(sdt["auc_curves"]["unit_rep"]),
            ]))

    dec = load_json(act_dir, "decoding_results.json")
    if dec:
        rows = []
        for l in LAYERS_S:
            for sk in ["0.01", "0.05", "0.1", "0.2"]:
                entry = dec["by_layer"][l]["per_sigma"][sk]
                a, diff = entry["acc"], entry["diff_vs_net_ci95"]
                rows.append([l, "σ=" + sk, pct(a["net_logits"]), pct(a["lr_clean_fixed"]), pct(a["lr_noise_refit_cv"]),
                             diff_ci(diff["lr_clean_fixed"]), diff_ci(diff["lr_noise_refit_cv"])])
        T["dec_probe_key_sigma"] = md_table(
            ["层", "噪声档", "网络 logits", "干净固定 LogReg", "重拟合 LogReg（CV）",
             "干净固定−网络（百分点 [95% CI]）", "重拟合−网络（百分点 [95% CI]）"], rows)

        trows = []
        for l in ["pool", "layer3"]:
            for sk in ["0.01", "0.05", "0.1"]:
                e = dec["by_layer"][l]["per_sigma"][sk]
                a = e["acc"]
                trows.append([l, "σ=" + sk, pct(a["net_logits"]), pct(a["wta"]), pct(a["pref_vote_centered"]),
                              pct(a["poisson_mle_full"]), pct(a["gauss_clean_mle"]), pct(a["gauss_refit_cv_mle"]), pct(a["lr_noise_refit_cv"])])
        pf_rows = []
        for l in ["pool", "layer3"]:
            for sk in ["0.01", "0.05", "0.1"]:
                a = dec["by_layer"][l]["per_sigma"][sk]["acc"]
                pf_rows.append([l, "σ=" + sk, pct(a["net_logits"]), pct(a["poisson_mle_full"]), pct(a["poisson_no_f_term"])])
        T["dec_poisson_f_term"] = md_table(
            ["层", "噪声档", "网络 logits", "完整泊松 MLE（含 $-f$ 项）", "课件 L4 p45 末行字面形式（略去 $-f$ 项）"], pf_rows)
        T["dec_templates"] = md_table(
            ["层", "噪声档", "网络 logits", "WTA", "中心化偏好投票", "完整泊松 MLE", "干净高斯 MLE", "重拟合高斯 MLE", "重拟合 LogReg CV"], trows)

    info = load_json(act_dir, "info_results.json")
    if info:
        rows = []
        for l in LAYERS_S:
            c = info["per_unit"]["clean"][l]
            n = info["per_unit"]["noisy_s01"][l]
            rows.append([l, fnum(c["mi_median"], 4), fnum(c["null_mean"], 4),
                         fnum(c["p_empirical"], 3), fnum(c["p_bonferroni"], 3),
                         fnum(n["mi_median"], 4), fnum(n["null_mean"], 4),
                         fnum(n["p_empirical"], 3), fnum(n["p_bonferroni"], 3)])
        T["info_perunit_table"] = md_table(
            ["层", "干净 MI 中位数 (bit)", "干净置换均值", "干净 p", "校正 p",
             "σ=0.1 MI 中位数 (bit)", "块置换均值", "带噪 p", "校正 p"], rows)

        srows = []
        for layer in ["layer3", "pool"]:
            L = info["small_word"]["layers"][layer]
            for i, N in enumerate(L["class"]["N"]):
                srows.append([layer, str(N), fnum(L["class"]["mean"][i], 4), fnum(L["class"]["null_mean"][i], 4),
                              fnum(L["class"]["p_empirical"][i], 3), fnum(L["class"]["p_bonferroni"][i], 3),
                              fnum(L["image_stim"]["mean"][i], 4), fnum(L["image_stim"]["null_mean"][i], 4),
                              fnum(L["image_stim"]["p_empirical"][i], 3), fnum(L["image_stim"]["p_bonferroni"][i], 3)])
        T["info_smallword"] = md_table(
            ["层", "单元数 N", "类别 MI (bit)", "块置换均值", "类别 p", "校正 p",
             "底图身份 MI (bit)", "试次置换均值", "身份 p", "校正 p"], srows)

    nz = load_json(act_dir, "noise_results.json")
    if nz:
        rows = []
        for l in ["layer2", "layer3", "pool"]:
            e = nz["sc_nc"][l]
            pc = e.get("partial_corr_sc_nc_given_dhw")
            rows.append([l, str(e["n_active_units_kept"]), fnum(e["mean_abs_nc_all_valid"], 4), fnum(e["corr_sc_nc_all_valid"], 3),
                         fnum(pc, 3) if pc is not None else "—"])
        T["noise_nc_summary"] = md_table(["层", "保留活跃单元数", "平均绝对 NC（成对有效底图）", "corr(SC, NC)", "控制空间距离后偏相关"], rows)

        if "spatial_bins" in nz["sc_nc"]["layer3"]:
            srows = []
            for b in nz["sc_nc"]["layer3"]["spatial_bins"]:
                srows.append([b["bin"], str(b["n_pairs"]), fnum(b["mean_sc"], 3), fnum(b["mean_abs_nc"], 4), fnum(b["corr_sc_nc_within_bin"], 3)])
            T["noise_spatial_bins"] = md_table(["layer3 空间切比雪夫距离分组", "配对数", "平均 SC", "平均绝对 NC", "组内 corr(SC, NC)"], srows)

        sh = nz["shuffle_cv"]["layers"]
        shrows = []
        for layer in ["layer3", "pool"]:
            L = sh[layer]
            for i, N in enumerate(L["N"]):
                shrows.append([
                    layer, str(N), pct(L["orig_mean"][i]), pct(L["fixed_shuf_mean"][i]), pct(L["shuf_mean"][i]),
                    diff_ci([L["delta_fixed_minus_orig"][i], *L["delta_fixed_ci95"][i]]),
                    diff_ci([L["delta_shuf_minus_orig"][i], *L["delta_ci95"][i]]),
                    diff_ci([L["delta_refit_minus_fixed"][i], *L["delta_refit_minus_fixed_ci95"][i]]),
                ])
        T["noise_shuffle_cv"] = md_table(
            ["层", "N", "原始", "打乱·固定", "打乱·重训",
             "固定−原始（百分点 [95% CI]）", "重训−原始（百分点 [95% CI]）", "重训−固定（百分点 [95% CI]）"], shrows)

    cs = load_json(act_dir, "corr_sweep_results.json")
    if cs:
        crows = []
        for layer in ["layer3", "pool"]:
            L = cs["layers"][layer]
            for i, N in enumerate(L["N"]):
                row = [layer, str(N)]
                for rho_k in ["0", "0.25", "0.5", "0.75", "1"]:
                    row.append(pct(L["rho_cv_acc"][rho_k]["mean"][i], 1))
                row.append(pct(L["real_anchor"]["mean"][i], 1))
                row.append(pct(L["shuf_anchor"]["mean"][i], 1))
                crows.append(row)
        T["corr_sweep_table"] = md_table(
            ["层", "N", "模拟 ρ=0", "模拟 ρ=0.25", "模拟 ρ=0.5", "模拟 ρ=0.75", "模拟 ρ=1", "真实数据锚点", "真实打乱锚点"], crows)

    ino = load_json(act_dir, "internal_noise_results.json")
    if ino:
        mp = ino["matched_pair_selection"]
        rows = [
            ["输入像素噪声（对照目标）", "σ=" + fnum(mp["target_sigma"], 2), fnum(mp["cv2_pix"], 4), fnum(ino["nc_compare"]["layer3"]["pixel"]["mean_abs_nc"], 4), fnum(ino["nc_compare"]["pool"]["pixel"]["mean_abs_nc"], 4)],
            ["内部逐元素随机掩码", "p=" + fnum(mp["elem_p"], 2), fnum(mp["cv2_elem"], 4), fnum(ino["nc_compare"]["layer3"]["elem"]["mean_abs_nc"], 4), fnum(ino["nc_compare"]["pool"]["elem"]["mean_abs_nc"], 4)],
            ["内部通道共享掩码", "p=" + fnum(mp["channel_p"], 2), fnum(mp["cv2_chan"], 4), fnum(ino["nc_compare"]["layer3"]["channel"]["mean_abs_nc"], 4), fnum(ino["nc_compare"]["pool"]["channel"]["mean_abs_nc"], 4)],
        ]
        T["internal_cv_nc"] = md_table(["变异性来源", "噪声参数", "layer3 实际 CV² 中位", "layer3 平均绝对 NC", "pool 平均绝对 NC"], rows)

        shrows = []
        for l in ["layer3", "pool"]:
            for tag_s in ["pixel", "elem", "channel"]:
                d = ino["shuffle_cv_compare"]["layers"][l][tag_s]
                i_last = len(d["N"]) - 1
                i_first = 0
                shrows.append([l, d["label"], f"{100*d['delta_acc'][i_first]:+.2f}", f"{100*d['delta_acc'][i_last]:+.2f} [{100*d['delta_ci95'][i_last][0]:+.2f}, {100*d['delta_ci95'][i_last][1]:+.2f}]"])
        T["internal_shuffle_table"] = md_table(
            ["层", "变异性来源", f"N=8 时打乱−原始 (pp)", f"N=64 时打乱−原始（百分点 [95% CI]）"], shrows)

        prows = []
        pr = ino["fc_activation_noise_probe"]
        for sk in pr["ext_sigmas"]:
            entry = pr["by_ext_sigma"][f"{sk:g}"]
            for st_key, lab in [("isotropic", "各向同性噪声"), ("signal_aligned", "沿信号协方差 S_sig"), ("empirical_noise", "经验噪声协方差")]:
                c = entry["curves"][st_key]
                d_end = c["diff_vs_baseline"][-1]
                d_ci = c["diff_ci95"]
                prows.append(["外部 σ=" + f"{sk:g}", lab, fnum(entry["baseline_acc"], 4), fnum(c["acc"][-1], 4),
                              f"{100*d_end:+.2f} [{100*d_ci[0][-1]:+.2f}, {100*d_ci[1][-1]:+.2f}]"])
        T["preble_probe_table"] = md_table(
            ["外部输入扰动", "注入激活噪声结构", "不注入时准确率 (γ=0)", f"最大 γ 档时准确率（γ={pr['gamma_values'][-1]:g}）", "相对基线差值（百分点 [95% CI]）"], prows)

    rot = load_json(act_dir, "rotation_results.json")
    if rot:
        g = rot["pilot_gate_sigma_005"]
        grows = []
        for lk in ["pool", "layer3"]:
            e = g[lk]
            count = f"{e['n_pairs_above_threshold']}/{e['n_image_unit_pairs']}"
            proportion = pct(e["frac_image_unit_pairs_heldout_R2_gt_0.3"], 1)
            grows.append([lk, str(e["n_active_units"]), fnum(e["median_heldout_R2"], 3),
                          f"{count}（{proportion}）", fnum(e["median_tuning_snr_amp_over_sd"], 2),
                          "通过" if e["gate_pass"] else "未通过"])
        T["rotation_gate_table"] = md_table(["层（σ=0.05）", "活跃单元数", "留出 R² 中位数", "R²>0.3 的底图与单元组合数（占比）", "调谐信噪比中位数", "预设判据"], grows)

        rrows = []
        drows = []
        for sk, layers_d in rot["results_by_sigma"].items():
            for lk in ["pool", "layer3"]:
                e = layers_d[lk]
                rrows.append(["σ=" + sk, lk, fnum(e["median_rmse_mle_deg"], 2), fnum(e["median_rmse_com_deg"], 2),
                              fnum(e["median_rmse_mle_shuffled_deg"], 2), fnum(e["median_rmse_sim_indep_gauss_deg"], 2),
                              fnum(e["median_rmse_crb_equiv_deg"], 2),
                              fnum(e["median_ratio_mse_to_crb"], 2), fnum(e["median_ratio_mse_sim_to_crb"], 2)])
                drows.append(["σ=" + sk, lk, fnum(e["median_abs_ang_err_mle_deg"], 2),
                              fnum(e["median_abs_ang_err_shuf_deg"], 2), fnum(e["median_abs_ang_err_sim_deg"], 2),
                              pct(e["median_frac_err_gt_60deg_mle"], 1), pct(e["median_frac_err_gt_60deg_sim"], 1),
                              fnum(e["model_resid_norm_median"], 4) + " / " + fnum(e["model_resid_norm_expected_if_exact_curve"], 4)
                              + "（比值 " + fnum(e["model_resid_excess_ratio_median"], 2) + "）"])
        T["rotation_table"] = md_table(
            ["噪声档", "特征层", "MLE RMSE 中位 (°)", "圆重心 COM RMSE 中位 (°)", "trial 打乱去相关 MLE RMSE 中位 (°)",
             "独立高斯模拟 MLE RMSE 中位 (°)", "CRB 对应 RMSE 中位 (°)", "实测 MSE/CRB 中位", "模拟 MSE/CRB 中位"], rrows)
        T["rotation_diag_table"] = md_table(
            ["噪声档", "特征层", "实测 MLE 绝对角误差中位 (°)", "打乱后绝对角误差中位 (°)", "模拟绝对角误差中位 (°)",
             r"实测 $\lvert e\rvert>60^\circ$ 比例", r"模拟 $\lvert e\rvert>60^\circ$ 比例", "曲线模型归一化残差 vs 理论期望"], drows)

    na = load_json(act_dir, "noise_aug_results.json")
    if na:
        crows = []
        for sk in SIG_STRS:
            e = na["per_sigma"][sk]
            crows.append(["σ=" + sk, pct(e["acc10_base"]), pct(e["acc10_aug"]), f"{e['diff_aug_minus_base_ci95'][0]*100:+.2f} [{e['diff_aug_minus_base_ci95'][1]*100:+.2f}, {e['diff_aug_minus_base_ci95'][2]*100:+.2f}]",
                          pct(e["pair_2afc_pc_base"]), pct(e["pair_2afc_pc_aug"])])
        T["m10d_robustness"] = md_table(
            ["噪声档", "基线干净训练模型 10 类 acc", "噪声增强模型 10 类 acc", "增强−基线差值（百分点 [95% CI]）", "基线猫狗 acc", "增强猫狗 acc"], crows)

        prows = []
        for l in ["pool", "layer3"]:
            for i, sk in enumerate(SIG_STRS):
                if sk in ("0.01", "0.05", "0.1", "0.2"):
                    prows.append([l, "σ=" + sk, pct(na["layer_probes_clean_fixed"]["base"][l][i]),
                                  pct(na["layer_probes_clean_fixed"]["aug"][l][i]),
                                  pct(na["layer_probes_noise_refit"]["base"][l][i]),
                                  pct(na["layer_probes_noise_refit"]["aug"][l][i])])
        T["m10d_probes"] = md_table(
            ["层", "噪声档", "基线干净固定 probe", "增强模型干净固定 probe", "基线重拟合 probe", "增强模型重拟合 probe"], prows)

    matched = load_json(act_dir, "matched_seed_summary.json")
    if matched:
        T["matched_by_seed"] = md_table(
            ["训练种子", "σ=0.1 干净组", "σ=0.1 增强组", "σ=0.1 差值 [95% CI]", "全部干净图差值 [95% CI]"],
            [[str(r["seed"]), pct(r["primary"]["clean"]), pct(r["primary"]["aug"]),
              diff_ci(r["primary"]["delta_ci95"]), diff_ci(r["full_clean"]["delta_ci95"])]
             for r in matched["per_seed"]])
        T["matched_training"] = md_table(
            ["测试噪声 σ", "干净组均值", "增强组均值", "差值均值（百分点）", "种子间标准差", "差值范围"],
            [[s, pct(r["clean"]), pct(r["aug"]), pp(r["gain"]["mean"], sign=True), pp(r["gain"]["sd"]),
              f'{pp(r["gain"]["min"], sign=True)} 至 {pp(r["gain"]["max"], sign=True)}']
             for s, r in matched["by_sigma"].items()])
        probes, reductions = [], []
        for method, label in [("cv", "三折重拟合"), ("same_images", "相同训练底图")]:
            for layer in ("layer3", "pool"):
                fixed = matched["fixed_probes"][layer]
                row = matched["probe_comparison"][layer][method]
                probes.append([label, layer, pct(fixed["clean"]), pct(row["clean"]),
                               pp(row["clean_gap"]["mean"], sign=True), pct(fixed["aug"]), pct(row["aug"]),
                               pp(row["aug_gap"]["mean"], sign=True)])
                delta = row["absolute_reduction"]
                reductions.append([label, layer, *[pp(v, sign=True) for v in row["by_seed"]],
                                   pp(delta["mean"], sign=True), pp(delta["sd"]),
                                   fnum(row["sign_test"]["p_two_sided"])])
        T["matched_probes"] = md_table(
            ["带噪拟合方式", "层", "干净组固定", "干净组重拟合", "差值", "增强组固定", "增强组重拟合", "差值"],
            probes)
        T["matched_probe_reductions"] = md_table(
            ["带噪拟合方式", "层", *map(str, matched["seeds"]), "平均缩小量", "样本标准差", "双侧 p 值"],
            reductions)

    rb = load_json(act_dir, "robustness_results.json")
    if rb:
        rrows = []
        for sk in ["0.05", "0.1"]:
            m = rb["main_gaussian_reference"]["pool"].get(sk)
            r_g = rb["rob_pool_gaussian"]["pool"].get(sk)
            r_u = rb["uniform_noise"]["pool"].get(sk)
            if m:
                rrows.append(["高斯噪声·主底图池（pool）", "σ=" + sk, pct(m["net"]), pct(m["clean_fixed"]), pct(m["noise_refit"]), diff_ci(m["refit_minus_net"])])
            if r_g:
                rrows.append(["高斯噪声·独立新底图池（pool）", "σ=" + sk, pct(r_g["net"]), pct(r_g["clean_fixed"]), pct(r_g["noise_refit"]), diff_ci(r_g["refit_minus_net_ci95"])])
            if r_u:
                rrows.append(["均匀分布像素噪声（pool）", "σ=" + sk, pct(r_u["net"]), pct(r_u["clean_fixed"]), pct(r_u["noise_refit"]), diff_ci(r_u["refit_minus_net_ci95"])])
        T["robustness_table"] = md_table(
            ["评估条件", "噪声档", "网络 logits", "干净固定 LR", "重拟合 LR（CV）", "重拟合−网络（百分点 [95% CI]）"], rrows)

    return T


def main():
    from config import ACT_DIR, TABLE_DIR
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    T = build_all_tables(ACT_DIR)
    for k, v in T.items():
        (TABLE_DIR / (k + ".md")).write_text(v + "\n", encoding="utf-8")
    print("Wrote %d Markdown tables to %s" % (len(T), TABLE_DIR))


if __name__ == "__main__":
    main()
