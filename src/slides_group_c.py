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
    na = D["na"]

    # ---- Slide 23: Limitations and follow-ups ----
    s = ctx.add_slide(
        "局限与可检验的下一步：哪些结论还需要再推一步？",
        "讨论  ·  LIMITATIONS",
        "边界说明：所有局限对应的实验扩展均可在同一 GroupKFold 与底图互斥纪律下执行",
        "【口头讲稿】最后收束之前，把四个最重要的局限主动讲在前面。第一，卷积层只抽了 512 个空间位置单元，shuffle 的置信区间主要反映底图抽样变异，下一步可以在服务器上存全量激活、同时对底图和单元子集两层重抽样。第二，我们的‘信息还剩多少’都是用线性探针和高斯模板测的，所以剩余损失严格说是对线性家族不可恢复，下一步可以加 MLP 非线性探针做对照。第三，像素高斯噪声是分布外人工扰动，不等同于自然视觉噪声或相干度。第四，内部掩码是在未做 dropout 训练的网络上临时注入的，Preble 探针也用的是先验固定协方差、没按原方法优化协方差——所以我们的阴性结果只限定在简化探针条件下，不否定原论文。",
        speaker="成员 4", duration_sec=40, kind="必讲",
    )
    lims = [
        ("① 抽样与区间口径", "卷积层抽 512 单元；shuffle 区间不含全部子集变异", "后续：全量激活 + 底图×单元双层 bootstrap", SLATE),
        ("② 线性读出边界", "“恢复约一半”是相对 LogReg / 对角高斯读出而言", "后续：同折同底图隔离下加小型 MLP 探针对照", TEAL),
        ("③ 噪声生态性", "独立像素噪声破坏自然图像相关性，属 OOD 扰动", "后续：加入散粒噪声、模糊、对比度等自然退化", TEAL_MID),
        ("④ 掩码与探针设定", "掩码未参与训练；激活噪声协方差未按扰动优化", "后续：训练引入 dropout；按 Preble 原式构造协方差", PERSIMMON),
    ]
    for i, (t_, l1_, l2_, col_) in enumerate(lims):
        xx = 0.55 + (i % 2) * 6.22
        yy = 1.3 + (i // 2) * 2.78
        add_card(s, xx, yy, 6.0, 2.56, title=t_, accent=col_, fill=BG_LIGHT if i % 2 == 0 else BG_ALT)
        add_text(s, xx + 0.2, yy + 0.62, 5.6, 0.8, l1_, size=13.5, bold=True, color=DARK)
        add_text(s, xx + 0.2, yy + 1.48, 5.6, 0.9, l2_, size=13, color=col_)

    # ---- Slide 24: Summary ----
    s = ctx.add_slide(
        "总结：抗噪表现取决于噪声几何与训练所得表征",
        "总结  ·  TAKEAWAYS",
        "全文数字与表格由 src/build_report.py 自动生成并通过 --verify 字节级校验  |  汇报完毕，欢迎提问",
        "【总结讲稿】用一句话总结整个项目：一个神经网络在噪声下的表现，既不只看单个神经元有多敏感，也不只看噪声有多大，还要看噪声协方差在判别方向上的几何投影，以及训练所得表征是否稳定。"
        "四个具体结论请大家带走：第一，深层类均值稀疏度上升，但典型单神经元抗噪远低于群体行为，与 MT 的经典模式相反；第二，群体解码损失里既有固定读出失配，也有真实表征退化，两者缺一不可；第三，噪声相关对编码是好是坏取决于椭圆相对判别边界的朝向，并随群体规模转换；第四，同架构经噪声训练后可以达到很强的抗噪表现，内部表征也更稳定，但非匹配对照不能把全部增益唯一归因于噪声。谢谢大家，欢迎批评指正！",
        speaker="成员 4（收尾）", duration_sec=50, kind="总结必讲",
    )
    add_card(s, 0.55, 1.22, 12.23, 0.92, accent=TEAL, fill=TEAL_BG)
    add_text(s, 0.75, 1.32, 11.85, 0.72,
             "噪声伤害取决于判别方向上的协方差二次型 wᵀKw，而非总方差 tr(K)；训练所得表征可与噪声解耦",
             size=15.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    t_cards = [
        ("1 · 单神经元 vs 群体行为", f"网络 margin σ* = {fnum(sdt['thresholds']['net_margin_learnA_pc']['sigma_star'], 4)}\n代表单元 #{sdt['best_unit_selected_on_halfA']['unit_index']} σ* = {fnum(sdt['thresholds']['unit_rep_learnA_pc']['sigma_star'], 4)}\n同一半 B 上比较阈值点估计", TEAL),
        ("2 · 读出失配 + 信息退化", f"σ=0.1 pool：网络 {fpct(na['per_sigma']['0.1']['acc10_base'])}\n干净固定探针 {fpct(na['layer_probes_clean_fixed']['base']['pool'][4])}\n重拟合探针恢复至 {fpct(na['layer_probes_noise_refit']['base']['pool'][4])}", SLATE),
        ("3 · 相关好坏随 N 转换", f"pool 打乱−原始：N=8 时 {fspp(D['noise']['shuffle_cv']['layers']['pool']['delta_shuf_minus_orig'][1])} pp\nN=64 时 {fspp(D['noise']['shuffle_cv']['layers']['pool']['delta_shuf_minus_orig'][4])} pp\n同一网络同时具 p66 与 p67 两种状态", TEAL_MID),
        ("4 · 噪声训练稳定表征", f"σ=0.1 正确率：{fpct(na['per_sigma']['0.1']['acc10_base'])} → {fpct(na['per_sigma']['0.1']['acc10_aug'])}\n干净精度代价仅 {fnum(100*(na['clean_accuracy']['full_cifar10_test_baseline'] - na['clean_accuracy']['full_cifar10_test_noise_aug']), 2)} pp\n增强模型“干净固定 ≈ 重拟合”", PERSIMMON),
    ]
    for i, (t_, body_, col_) in enumerate(t_cards):
        xx = 0.55 + (i % 2) * 6.22
        yy = 2.35 + (i // 2) * 2.25
        add_card(s, xx, yy, 6.0, 2.08, title=t_, accent=col_, fill=BG_LIGHT)
        add_text(s, xx + 0.2, yy + 0.5, 5.6, 1.5, body_, size=13.5, bold=False, color=DARK, line_spacing=1.2)

    # ---- Slide 25: Backup AUC and d' ----
    s = ctx.add_slide(
        "【Q&A 备查】AUC 与等方差高斯 d′：感受性指标细节",
        "备查页 · 答辩提问用（不占正讲时间）  ·  RQ2 AUC",
        "数据：sdt_results.json  |  d′ = √2 Φ⁻¹(AUC) 为等方差二项高斯近似换算；AUC 本身不做高斯假设",
        "【答疑提示（成员 2 准备）】如果老师问 d′ 在哪里、为什么 AUC 比单点正确率重要：d′ 定义在课件 L4 p22（均值差除以标准差），在等方差高斯假设下与 AUC 一一对应 d′=√2Φ⁻¹(AUC)，本表两行自动换算。但 AUC 本身不依赖高斯假设，所以在真实非高斯激活上我们主推 AUC。干净响应定方向，半 A 选出代表单元，半 B 独立评估。",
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
        "【Q&A 备查】模板解码全表与泊松 −f 项数值",
        "备查页 · 答辩提问用（不占正讲时间）  ·  RQ3 模板解码",
        "数据：decoding_results.json  |  pool 与 layer3，单试次 10 类准确率；所有模板只用 clean_train 估计",
        "【答疑提示（成员 3 准备）】如果老师追问泊松公式里 −f 项的具体数字：直接看这张表。低噪 σ=0.01 完整泊松在 pool 和 layer3 都到 91.5%，略去 −f 掉到约 90%；高噪 σ=0.1 时所有干净固定模板都挤在 17%–24% 之间，略去 −f 在数值上略高一点点，但都不具备实用精度。这也说明基线交叉或反常现象在严格 clean_train 模板与补全似然后不能归因给单一伪影。",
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
        "【Q&A 备查】等总方差激活噪声探针（Preble 对照）",
        "备查页 · 答辩提问用（不占正讲时间）  ·  E1 噪声协方差探针",
        "数据：internal_noise_results.json (fc_activation_noise_probe)  |  注入迹 tr(K)=γ·tr(S_sig) 严格相同",
        "【答疑提示（成员 4 准备）】如果老师问 Preble 2026 你们复现了吗：如实回答——我们做的是简化矩匹配探针，不是原方法复现。Preble 原文（arXiv:2606.13801）用修改图和干净图下的激活协方差构造噪声，测试对抗攻击和自然图像修改；我们测试的是三种事先固定的协方差（单位阵、干净类均值信号协方差、σ=0.1 噪声协方差），网络 fc 也不重训。在这个设定下三种注入都降低准确率，所以是阴性结果，不能写‘推翻 Preble’。但同总方差下结构差异巨大：σ=0.05 最大 γ 档各向同性掉约 38 个点，沿 S_sig 只掉约 14 个点，说明决定伤害的是 wᵀKw 而不是总方差。",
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
    add_card(s, 8.15, 4.48, 4.63, 2.3, title="与 Preble (2026) 的精确差异", accent=PERSIMMON, fill=PERSIMMON_BG)
    add_text(s, 8.32, 5.0, 4.3, 1.65,
             "Preble：用修改图/干净图激活协方差针对目标扰动构造结构噪声，测对抗与自然修改；\n本探针：先验固定通用协方差 + 未重训权重 → 阴性增益、强几何效应，互不否定。",
             size=11.5, color=DARK)

    # ---- Slide 28: Backup Gaussian log-det bound & reproduction ----
    ab = cs["layers"]["pool"]["appendix_gaussian_bound_bits"]
    s = ctx.add_slide(
        "【Q&A 备查】高斯 log-det 上界为何不能直接当类别 MI",
        "备查页 · 答辩与复现说明（不占正讲时间）  ·  信息上界与复现",
        "数据：corr_sweep_results.json (appendix_gaussian_bound_bits)  |  0.5·log2 det 比值已换算为 bits",
        "【答疑与复现说明】如果老师问：你们为什么不直接用高斯信道公式 0.5 log2(det Σ_total / det Σ_noise) 画信息曲线？答案在这张图里：这个连续高斯公式给的是上界，一旦超过 log2(10)=3.32 bits 的红色虚线，它已经高于 10 个等概类别互信息的最大可能值——上限不约束任何东西，只是空泛上界。所以正文编码信息用交叉验证解码准确率和小词空间直接法互信息加置换零假设，而不拿虚高上界讲故事。\n右侧给出完整的一键复现与自动字节级校验命令；PPT 本身由 src/build_slides.py 生成，重跑会覆盖同名文件，手改请先另存副本。",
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

    add_card(s, 8.2, 1.28, 4.58, 3.25, title="一键复现与自动校验", accent=TEAL, fill=BG_LIGHT)
    add_rect(s, 8.36, 1.86, 4.26, 2.5, fill=WHITE, line=None)
    add_text(s, 8.48, 1.95, 4.05, 2.35,
             "python src/run_all.py --skip-extract --skip-train\n\npython src/build_report.py --verify\n\npython src/build_slides.py --export-pdf",
             size=12, bold=True, color=TEAL, line_spacing=1.3)

    add_card(s, 8.2, 4.75, 4.58, 2.05, title="交付物说明", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.38, 5.25, 4.25, 1.45,
             "• 本 PPT：原生图表可双击“编辑数据”\n• 改图说明：slides/改图与导出说明.txt\n• 矢量图备份：figures/*.pdf 与 *.svg",
             size=11.5, color=DARK, line_spacing=1.25)
