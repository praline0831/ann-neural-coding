# -*- coding: utf-8 -*-
"""Slides 23-28: Limitations & takeaway (member 4) + 4 Q&A backup slides (native editable)."""
from statistics import NormalDist
from math import sqrt

from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

from slides_helpers import (
    BG_ALT, BG_LIGHT, DARK, GRAY, PERSIMMON, PERSIMMON_BG, SLATE, TEAL, TEAL_BG, TEAL_MID, WHITE,
    add_bar_chart, add_bullets, add_card, add_line_chart, add_metric_box, add_rect, add_table, add_text,
    fci, fnum, fpct, fspp,
)


def build_c(ctx):
    D = ctx.D
    ino = D["ino"]
    sdt = D["sdt"]
    dec = D["dec"]
    cs = D["cs"]
    matched = D["matched"]
    pair = matched["by_sigma"]["0.1"]

    # ---- Slide 23: Limitations and follow-ups ----
    s = ctx.add_slide(
        "研究局限与后续实验",
        "讨论  ·  LIMITATIONS",
        "研究范围  |  单一网络架构、三组配对训练、20 张旋转底图",
        "当前结果来自一种网络架构和有限的单元样本。我们可以更换单元子集和旋转底图，增加训练重复。"
        "若要检验噪声方向的作用，还需要在控制总方差时测量判别分数的波动。",
        speaker="成员 4", duration_sec=40, kind="必讲",
    )
    lims = [
        ("① 单元抽样", "卷积层各抽取 512 个单元，区间主要反映底图差异。", "更换单元子集，分别估计两种抽样带来的变异。", SLATE),
        ("② 旋转角估计", "20 张底图分别拟合调谐曲线。", "扩大底图样本，检验调谐曲线能否跨图泛化。", TEAL),
        ("③ 噪声来源", "掩码组与像素噪声组的变异程度仍有差异。", "细化掩码概率，并测量噪声在判别方向上的投影。", TEAL_MID),
        ("④ 训练重复", "三个训练种子共用同一数据划分。", "增加训练重复，比较不同数据划分和网络结构。", PERSIMMON),
    ]
    for i, (t_, l1_, l2_, col_) in enumerate(lims):
        xx = 0.55 + (i % 2) * 6.22
        yy = 1.3 + (i // 2) * 2.78
        add_card(s, xx, yy, 6.0, 2.56, title=t_, accent=col_, fill=BG_LIGHT if i % 2 == 0 else BG_ALT)
        add_text(s, xx + 0.2, yy + 0.62, 5.6, 0.8, l1_, size=13.5, bold=True, color=DARK)
        add_text(s, xx + 0.2, yy + 1.48, 5.6, 0.9, l2_, size=13, color=col_)

    # ---- Slide 24: Summary ----
    s = ctx.add_slide(
        "总结  ｜  读出方式、群体规模和训练条件均影响解码表现",
        "总结  ·  TAKEAWAYS",
        "CIFAR-10  |  ResNet-20  |  像素噪声下的视觉编码与群体解码",
        "本项目用同一架构比较单个单元、线性读出和整体网络在噪声下的表现。"
        "网络阈值的点估计高于代表单元。重拟合提高了高噪声下的正确率，但仍低于低噪声下的表现。pool 用全部通道时，打乱试次使固定读出的正确率下降，重训后才超过原始组。增强训练后，两层固定探针与带噪重拟合探针的正确率更接近。这个观察限于三个训练种子。三个种子的配对实验都观察到带噪识别改善，同时完整干净测试集的平均正确率有所下降。",
        speaker="成员 4（收尾）", duration_sec=50, kind="总结必讲",
    )
    add_card(s, 0.55, 1.22, 12.23, 0.92, accent=TEAL, fill=TEAL_BG)
    add_text(s, 0.75, 1.32, 11.85, 0.72,
             "高噪声下仍可线性解码类别。打乱试次后的解码表现取决于群体规模和读出是否重训。",
             size=15.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    pool_acc = dec["by_layer"]["pool"]["per_sigma"]["0.1"]["acc"]
    pool_shuffle = D["noise"]["shuffle_cv"]["layers"]["pool"]
    t_cards = [
        ("1 · 单神经元 vs 群体行为", f"网络 margin σ* = {fnum(sdt['thresholds']['net_margin_learnA_pc']['sigma_star'], 4)}\n代表单元 #{sdt['best_unit_selected_on_halfA']['unit_index']} σ* = {fnum(sdt['thresholds']['unit_rep_learnA_pc']['sigma_star'], 4)}\n同一半 B 上比较阈值点估计", TEAL),
        ("2 · 固定读出与重拟合", f"σ=0.1 pool 网络 {fpct(pool_acc['net_logits'])}\n干净固定探针 {fpct(pool_acc['lr_clean_fixed'])}\n重拟合探针 {fpct(pool_acc['lr_noise_refit_cv'])}", SLATE),
        ("3 · 试次打乱与解码器重训", f"pool 全部 64 个通道，相对原始组\n固定读出 {fspp(pool_shuffle['delta_fixed_minus_orig'][4])} pp\n重训读出 {fspp(pool_shuffle['delta_shuf_minus_orig'][4])} pp", TEAL_MID),
        ("4 · 三次配对训练的均值", f"σ=0.1 正确率 {fpct(pair['clean'])} → {fpct(pair['aug'])}\n全量干净图差值 {fspp(matched['full_clean_test']['gain']['mean'])} pp\n两层固定与重拟合探针的差距均缩小", PERSIMMON),
    ]
    for i, (t_, body_, col_) in enumerate(t_cards):
        xx = 0.55 + (i % 2) * 6.22
        yy = 2.35 + (i // 2) * 2.25
        add_card(s, xx, yy, 6.0, 2.08, title=t_, accent=col_, fill=BG_LIGHT)
        add_text(s, xx + 0.2, yy + 0.5, 5.6, 1.5, body_, size=13.5, bold=False, color=DARK, line_spacing=1.2)

    # ---- Slide 25: Backup AUC and d' ----
    s = ctx.add_slide(
        "AUC 与等方差高斯 d′：感受性指标细节",
        "备查页 · 答辩提问用（不占正讲时间）  ·  RQ2 AUC",
        "d′ = √2 Φ⁻¹(AUC) 为等方差二项高斯近似换算；AUC 本身不做高斯假设",
        "AUC 衡量两个类别得分的排序能力。假设两类得分为方差相同的高斯分布，才能按这里的公式将 AUC 换算为 d′。我们以 AUC 为主要指标。",
        speaker="成员 2（答疑）", duration_sec=0, kind="Q&A 备查",
    )
    auc_sig_labels = [f"{x:g}" for x in sdt["sigma_grid"]]
    add_line_chart(s, 0.55, 1.32, 7.2, 5.45, auc_sig_labels,
                   [("网络 margin AUC", sdt["auc_curves"]["net_margin"], TEAL, False),
                    (f"代表单元 #{sdt['best_unit_selected_on_halfA']['unit_index']} AUC", sdt["auc_curves"]["unit_rep"], PERSIMMON, False),
                    ("猫狗偏好单元中位 AUC", sdt["auc_curves"]["unit_pop_median"], SLATE, True)],
                   y_min=0.4, y_max=1.02, y_num_fmt="0.00", legend_size=10.5)

    nd = NormalDist()
    def dpr(x):
        return fnum(sqrt(2.0) * nd.inv_cdf(x), 2)

    rows_dp = []
    for idx_s, lab in [(0, "0.01"), (3, "0.05"), (4, "0.1"), (5, "0.2")]:
        rows_dp.append([f"σ={lab}",
                        f"{fnum(sdt['auc_curves']['net_margin'][idx_s], 3)} (d′={dpr(sdt['auc_curves']['net_margin'][idx_s])})",
                        f"{fnum(sdt['auc_curves']['unit_rep'][idx_s], 3)} (d′={dpr(sdt['auc_curves']['unit_rep'][idx_s])})"])
    add_table(s, 8.0, 1.42, 4.78, 3.5,
              ["噪声档", "网络 margin AUC (d′)", "代表单元 AUC (d′)"],
              rows_dp, col_widths=[0.85, 1.55, 1.55], font_size=11, header_size=10.5, row_height=0.68)
    add_text(s, 8.0, 5.15, 4.78, 1.5,
             f"#{sdt['best_unit_selected_on_halfA']['unit_index']} 在半 A 的定向 AUC = {fnum(sdt['best_unit_selected_on_halfA']['auc_on_halfA_at_sigma002'], 3)}（σ=0.02），半 B 测试曲线完全独立。",
             size=12.5, color=DARK)

    # ---- Slide 26: Backup template decoder table ----
    s = ctx.add_slide(
        "模板解码全表与泊松 −f 项数值",
        "备查页 · 答辩提问用（不占正讲时间）  ·  RQ3 模板解码",
        "单试次十分类正确率  |  固定模板使用干净图像，重拟合模板只使用训练折图像",
        "完整的泊松评分包含类别模板总响应的负项。若各类模板的总响应不同，省略这项会改变类别间的得分差。从表中可以比较该项在不同噪声水平下的影响。",
        speaker="成员 3（答疑）", duration_sec=0, kind="Q&A 备查",
    )
    t_rows_d = []
    for lk in ["pool", "layer3"]:
        for sk in ["0.01", "0.05", "0.1"]:
            a = dec["by_layer"][lk]["per_sigma"][sk]["acc"]
            t_rows_d.append([
                lk, f"σ={sk}", fpct(a["net_logits"]), fpct(a["wta"]), fpct(a["pref_vote_centered"]),
                fpct(a["poisson_mle_full"]), fpct(a["poisson_no_f_term"]), fpct(a["gauss_refit_cv_mle"]),
            ])
    add_table(s, 0.55, 1.3, 12.23, 4.8,
              ["层", "噪声档", "网络 logits", "WTA", "中心化投票", "完整泊松（含 −f）", "略去 −f 项", "重拟合高斯"],
              t_rows_d, col_widths=[0.8, 0.85, 1.1, 0.85, 1.2, 1.5, 1.1, 1.2],
              font_size=11.5, header_size=10, row_height=0.58)
    add_text(s, 0.55, 6.28, 12.23, 0.55,
             "注意：离散类别没有欧氏质心，“中心化投票”是基线扣减后的偏好投票（非连续 COM）；完整泊松保留 −Σ(fᵢ+10⁻³)，略去 −f 对应课件 L4 p45 末行字面式。",
             size=11.5, color=GRAY)

    # ---- Slide 27: Backup Preble probe figure native ----
    pr = ino["fc_activation_noise_probe"]
    e05 = pr["by_ext_sigma"]["0.05"]
    s = ctx.add_slide(
        "等总方差下，噪声结构如何影响分类？",
        "备查页 · 答辩提问用（不占正讲时间）  ·  E1 噪声协方差探针",
        "外部噪声 σ=0.05  |  tr(K)=γ·tr(S_sig)  |  差值与 95% 区间以无注入组为基线",
        "固定网络权重，在分类层输入端加入高斯噪声。每个强度下三组总方差一致。看右表，γ 为 1 时，各向同性组的降幅最小，经验噪声协方差组的降幅最大。外部噪声 σ 为 0.1 时，少数组的正确率略有提高，但区间均包含零。这里没有检验针对特定扰动优化的协方差。",
        speaker="成员 4（答疑）", duration_sec=0, kind="Q&A 备查",
    )
    g_labels = [f"{x:g}" for x in pr["gamma_values"]]
    add_line_chart(s, 0.55, 1.32, 7.35, 5.45, g_labels,
                   [("各向同性 (I)", e05["curves"]["isotropic"]["acc"], SLATE, False),
                    ("沿信号协方差 S_sig", e05["curves"]["signal_aligned"]["acc"], TEAL, False),
                    ("沿经验噪声协方差 S_noise", e05["curves"]["empirical_noise"]["acc"], TEAL_MID, True),
                    ("不注入基线 (γ=0)", [e05["baseline_acc"]] * len(g_labels), PERSIMMON, True, False)],
                   y_min=0, y_max=0.7, y_num_fmt="0%", legend_size=10.5)

    p_rows = []
    for st, lab in [("isotropic", "各向同性"), ("signal_aligned", "沿 S_sig"), ("empirical_noise", "沿 S_noise")]:
        c = e05["curves"][st]
        d_ci = [c["diff_ci95"][0][3], c["diff_ci95"][1][3]]
        p_rows.append([lab, fpct(c["acc"][3], 1), f"{fspp(c['diff_vs_baseline'][3])} pp", fci(d_ci, 2)])
    add_table(s, 8.15, 1.4, 4.63, 2.85,
              ["结构 (γ=1, σ=0.05)", "准确率", "差值", "95% CI (pp)"],
              p_rows, col_widths=[1.25, 0.85, 0.95, 1.3], font_size=10.8, header_size=10, row_height=0.62)
    add_card(s, 8.15, 4.48, 4.63, 2.3, title="结论与适用范围", accent=PERSIMMON, fill=PERSIMMON_BG)
    add_text(s, 8.32, 5.0, 4.3, 1.65,
             "γ=1 时，各向同性组的正确率降幅最小。三种预设结构均未显示稳定增益。\nPreble 等（2026）依据目标扰动构造噪声，本实验未检验该方法。",
             size=11.5, color=DARK)

    # ---- Slide 28: Backup Gaussian log-det bound & reproduction ----
    ab = cs["layers"]["pool"]["appendix_gaussian_bound_bits"]
    s = ctx.add_slide(
        "为什么高斯模型的上界会超过十个类别的熵？",
        "备查页  ·  信息上界与类别互信息",
        "十个类别等概率出现时，类别熵为 log₂(10) ≈ 3.32 比特",
        "十分类任务的互信息最多是类别熵。高斯模型的上界来自连续变量的协方差，可以比类别熵更高。"
        "当这条曲线超过红线时，类别熵本身给出了更紧的上界。实际类别信息由离散响应互信息与标签置换检验评估（见正讲互信息页）。",
        speaker="成员 4（答疑）/ 全员", duration_sec=0, kind="Q&A 备查",
    )
    Ns_ab = [str(x) for x in ab["N"]]
    cb = ab["curves"]
    ceil_line = [ab["H_S_bits"]] * len(Ns_ab)
    add_line_chart(s, 0.55, 1.32, 7.4, 5.45, Ns_ab,
                   [("c=0（无附加相关）", cb["c=0"]["values_bits"], SLATE, True),
                    ("c=0.1", cb["c=0.1"]["values_bits"], TEAL_MID, False),
                    ("c=0.8", cb["c=0.8"]["values_bits"], TEAL, False),
                    ("真实经验协方差", cb["real"]["values_bits"], PERSIMMON, False),
                    ("H(S) = log₂(10) = 3.32 bits 硬上限", ceil_line, PERSIMMON, True, False)],
                   y_min=0, y_max=10.5, y_num_fmt="0.0", legend_size=10)

    add_card(s, 8.2, 1.28, 4.58, 3.25, title="两种上界的含义", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 8.39, 1.92, 4.15, 2.35, [
        "红色虚线表示十个等概率类别的熵。任何响应提供的类别信息都不能超过它。",
        "其余曲线根据连续高斯模型的协方差计算。超过红线后，类别熵给出的上界更紧。",
    ], size=13, space_after_pt=10, valign=MSO_ANCHOR.MIDDLE)
    add_card(s, 8.2, 4.75, 4.58, 2.05, title="如何估计实际类别信息？", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.38, 5.31, 4.2, 1.22,
             "对单元响应分箱估计类别互信息；按底图置换类别标签，检验观测值是否高于随机水平。",
             size=13, color=DARK, line_spacing=1.2, valign=MSO_ANCHOR.MIDDLE)
