# -*- coding: utf-8 -*-
"""Slides 1-12: Cover, RQ1 (member 1), RQ2 and E2 continuous rotation (member 2), RQ3 start (member 3)."""
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

from slides_helpers import (
    BG_LIGHT, BG_ALT, BORDER, DARK, GRAY, PERSIMMON, PERSIMMON_BG, PERSIMMON_MID, SLATE, TEAL, TEAL_BG, TEAL_MID, WHITE,
    add_arrow, add_bar_chart, add_bullets, add_card, add_line, add_line_chart, add_metric_box, add_oval,
    add_rect, add_table, add_text, fci, fnum, fpct, fspp,
)


def build_a1(ctx):
    D = ctx.D
    b = D["basics"]
    na = D["na"]
    m = D["meta"]

    # ---- Slide 1: Cover ----
    s = ctx.add_cover(
        notes_text=(
        "同一张图像加上噪声后，网络可能判断错误。此时，内部单元中还保留着多少能用来区分类别的信息？"
        "我们记录 ResNet-20 对重复刺激的响应，比较单元、群体和网络输出的表现。"
        ),
        speaker="成员 1",
        duration_sec=30,
    )
    add_rect(s, 0, 0, 13.333, 7.5, fill=WHITE)
    add_rect(s, 0, 0, 0.22, 7.5, fill=TEAL)
    add_text(s, 0.85, 0.85, 11.6, 0.36, "《系统和计算神经科学导论》  ·  L4 Project", size=15, bold=True, color=TEAL)
    add_text(s, 0.85, 1.5, 11.6, 1.0, "像素噪声下的视觉编码与群体解码", size=40, bold=True, color=DARK)
    add_text(s, 0.85, 2.55, 11.6, 0.65, "从单个单元到网络输出，噪声如何影响图像分类？", size=23, color=SLATE)
    add_rect(s, 0.85, 3.42, 3.2, 0.04, fill=PERSIMMON)
    labels = ["调谐与试次变异", "信号检测论与阈值", "线性/模板解码与信息", "噪声相关与训练分布"]
    for i, lab in enumerate(labels):
        x = 0.85 + i * 2.95
        add_rect(s, x, 3.85, 2.75, 0.62, fill=BG_LIGHT)
        add_rect(s, x, 3.85, 2.75, 0.04, fill=TEAL if i % 2 == 0 else TEAL_MID)
        add_text(s, x + 0.05, 3.93, 2.65, 0.5, lab, size=13.5, bold=True, color=DARK,
                 align=PP_ALIGN.CENTER)
    add_text(s, 0.85, 5.35, 11.6, 0.4, "CIFAR-10 图像分类  ·  ResNet-20", size=16, color=DARK)
    add_text(s, 0.85, 5.88, 11.6, 0.36, "固定模型的响应分析与三组配对训练实验", size=13, color=GRAY)
    add_text(s, 0.85, 6.26, 11.6, 0.34, "汇报人：林大任", size=15.5, bold=True, color=TEAL)
    add_text(s, 0.85, 6.62, 11.6, 0.32, "小组成员：李政轩、续博森、陈怡琼、许浩博、林大任", size=13, color=DARK)
    add_text(s, 11.6, 7.08, 1.18, 0.28, "1 / %d" % ctx.total_pages, size=10, color=GRAY, align=PP_ALIGN.RIGHT)

    # ---- Slide 2: Question map and headline answers ----
    s = ctx.add_slide(
        "单个单元与网络整体，谁的抗噪阈值更高？",
        "研究问题  ·  QUESTION MAP",
        "生物视觉参照  |  Britten 等（1992），猕猴运动方向辨别实验",
        "Britten 等人发现，在特定的运动方向辨别任务中，多数受测神经元的辨别能力接近猕猴的行为表现。"
        "我们在图像分类任务中比较网络和单元，再考察群体读出、噪声来源和训练条件的影响。",
        speaker="成员 1", duration_sec=55, kind="必讲",
    )
    add_card(s, 0.55, 1.28, 4.1, 5.55, title="生物参照：Britten MT (1992)", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 0.7, 1.88, 3.8, 0.6, "“单神经元 ≈ 行为阈值”", size=21, bold=True, color=SLATE, align=PP_ALIGN.CENTER)
    add_bullets(s, 0.75, 2.75, 3.7, 3.9, [
        "在随机点运动任务中，神经元和猕猴的辨别阈值接近",
        "猫狗二选一中，网络阈值的点估计更高",
        [("网络 margin ", {}), (f"σ* = {fnum(D['sdt']['thresholds']['net_margin_learnA_pc']['sigma_star'], 4)}", {"bold": True, "color": TEAL})],
        [(f"代表单元 #{D['sdt']['best_unit_selected_on_halfA']['unit_index']} ", {}), (f"σ* = {fnum(D['sdt']['thresholds']['unit_rep_learnA_pc']['sigma_star'], 4)}", {"bold": True, "color": PERSIMMON})],
    ], size=13, space_after_pt=9)

    cards_q = [
        ("RQ1 编码基础", "类均值稀疏度随深度上升，但深层单点涨落大，空间汇聚后相对涨落较小。",
         f"layer3 CV² {fnum(b['cv2_by_sigma']['single']['layer3']['median'][4], 2)}\npool CV² {fnum(b['cv2_by_sigma']['single']['pool']['median'][4], 2)}", TEAL),
        ("RQ2 信号检测论", "默认判据下预测偏向猫。校准后网络阈值高于代表单元。",
         f"σ=0.1 判猫比例\n{fpct(D['sdt']['network_default_frac_predict_cat'][4], 1)}", TEAL),
        ("RQ3 解码与信息", "重拟合提高正确率，仍低于同一流程的低噪声结果。",
         f"σ=0.1 pool 重拟合\n{fpct(D['dec']['by_layer']['pool']['per_sigma']['0.1']['acc']['lr_noise_refit_cv'], 1)}", TEAL),
        ("RQ4 噪声相关", "pool 全部 64 个通道打乱后，固定读出正确率下降，重训后超过原始组。",
         f"固定 {fspp(D['noise']['shuffle_cv']['layers']['pool']['delta_fixed_minus_orig'][4])} pp\n重训 {fspp(D['noise']['shuffle_cv']['layers']['pool']['delta_shuf_minus_orig'][4])} pp", PERSIMMON),
    ]
    for i, (t_, body_, metric_, col_) in enumerate(cards_q):
        yy = 1.28 + i * 1.42
        add_card(s, 4.92, yy, 7.86, 1.28, title=t_, accent=col_, fill=BG_LIGHT if i % 2 == 0 else BG_ALT)
        add_text(s, 5.12, yy + 0.44, 4.78, 0.8, body_, size=12.5, color=DARK)
        add_text(s, 10.05, yy + 0.4, 2.58, 0.84, metric_, size=12.5, bold=True, color=col_,
                 align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    # ---- Slide 3: Network hierarchy and sampling ----
    s = ctx.add_slide(
        "实验对象与神经元定义：追踪固定空间位置的激活",
        "实验设计  ·  MODEL & UNITS",
        f"模型来源  |  chenyaofo/pytorch-cifar-models  |  单元抽样种子 {m['unit_seed']}",
        "一个卷积单元由通道和空间位置共同确定。每层固定抽取 512 个单元，比较它们在不同噪声水平下的响应。"
        "最后一层卷积输出在空间上取平均，得到 64 个通道的 pool 特征。我们比较平均前后的相对变异。",
        speaker="成员 1", duration_sec=45, kind="必讲",
    )
    stages = [
        ("输入图像", "3×32×32", "加像素噪声\nclip 到 [0,1]", SLATE, 1.55),
        ("stem (relu)", "16×32×32", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("layer1", "16×32×32", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("layer2", "32×16×16", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("layer3", "64×8×8", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("GAP → pool", "64 通道", "全部 64 个\n空间平均通道", PERSIMMON, 1.65),
        ("fc logits", "10 类", "网络分类\n得分最高的类别", SLATE, 1.55),
    ]
    xx = 0.5
    centers = []
    for idx, (nm, shape, desc, col, ww) in enumerate(stages):
        add_rect(s, xx, 1.65, ww, 2.35, fill=BG_LIGHT if col != PERSIMMON else PERSIMMON_BG, line=BORDER, line_pt=0.8)
        add_rect(s, xx, 1.65, ww, 0.08, fill=col)
        add_text(s, xx + 0.05, 1.85, ww - 0.1, 0.4, nm, size=14, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_text(s, xx + 0.05, 2.3, ww - 0.1, 0.38, shape, size=15, bold=True, color=DARK, align=PP_ALIGN.CENTER)
        add_text(s, xx + 0.05, 2.85, ww - 0.1, 0.95, desc, size=12, color=DARK, align=PP_ALIGN.CENTER)
        centers.append(xx + ww)
        if idx < len(stages) - 1:
            add_arrow(s, xx + ww + 0.01, 2.82, xx + ww + 0.17, 2.82, color=GRAY, width_pt=2.0)
        xx += ww + 0.18

    add_card(s, 0.55, 4.45, 5.95, 2.35, title="为什么区分“单空间位置”与“pool”？", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 0.72, 4.98, 5.65, 1.75, [
        "同一通道不同空间位置对应图像不同区域，感受野不同",
        "pool = layer3 全局空间平均（GAP），代表通道汇聚后读出",
    ], size=13.5, space_after_pt=8)
    add_card(s, 6.75, 4.45, 6.03, 2.35, title="如何比较重复试次？", accent=SLATE, fill=BG_LIGHT)
    add_bullets(s, 6.92, 4.98, 5.75, 1.75, [
        "固定网络参数和采样位置，重复呈现同一底图",
        "同一底图与试次在不同噪声水平共用一组随机扰动",
    ], size=13.5, space_after_pt=8)

    # ---- Slide 4: Disjoint splits and anti-leakage ----
    s = ctx.add_slide(
        "底图分组  ｜  用半 A 选单元和学习判据，用半 B 评估",
        "实验设计  ·  DATA SPLITS",
        "CIFAR-10 测试集按类别分层抽样  |  四组底图互不重叠",
        "一张底图的不同试次共享图像内容，因此我们按底图划分数据。"
        "二选一任务在半 A 挑选单元和拟合判据，在半 B 评估。十分类重拟合使用按底图分组的交叉验证。",
        speaker="成员 1", duration_sec=55, kind="必讲",
    )
    rows_bar = [
        ("clean 池\n2,000 张", [("clean_train 140/类（1,400）· 拟合干净固定读出", 0.7, TEAL), ("clean_val\n60/类", 0.3, TEAL_MID)]),
        ("noisy 池\n1,500 张", [("半 A：75 张/类（750）· 选单元/学阈值/重拟合", 0.5, TEAL), ("半 B：75 张/类（750）· 独立留出评估", 0.5, PERSIMMON)]),
        ("rob 池\n1,500 张", [("独立新底图 150/类 · 专做外部稳健性检验", 1.0, SLATE)]),
        ("rot 池\n20 张", [("旋转角实验底图 2/类 · 36 角度", 1.0, GRAY)]),
    ]
    add_text(s, 0.6, 1.26, 7.5, 0.34, "同一测试集按类别分层切分（主池互不重叠）", size=13.5, bold=True, color=DARK)
    for i, (lab, segs) in enumerate(rows_bar):
        yy = 1.75 + i * 1.25
        add_text(s, 0.6, yy + 0.08, 1.55, 0.75, lab, size=12.5, bold=True, color=DARK)
        bx = 2.25
        bw_total = 5.95
        for txt, frac, col in segs:
            ww = bw_total * frac
            add_rect(s, bx, yy, ww - 0.03, 0.88, fill=col)
            add_text(s, bx + 0.05, yy + 0.05, ww - 0.13, 0.78, txt, size=10.8 if ww < 2.6 else 11.5,
                     bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
            bx += ww
        # uniform scale reference bar outline for full main pools
        if i in (0, 1):
            add_rect(s, 2.25, yy + 0.91, 5.95, 0.02, fill=BORDER)

    add_card(s, 8.5, 1.28, 4.28, 5.52, title="选择、训练与评估", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 8.68, 1.86, 3.95, 4.85, [
        f"按半 A 的 AUC 选择单元 #{D['sdt']['best_unit_selected_on_halfA']['unit_index']}",
        "比较固定判据和半 A 学习的判据",
        "十分类线性探针每张训练图取 4 个试次，每张测试图取 30 个试次",
        "按底图计算配对区间，同一底图的试次放在一起",
    ], size=12.8, space_after_pt=10, valign=MSO_ANCHOR.MIDDLE)

    # ---- Slide 5: RQ1 sparseness vs silence ----
    s = ctx.add_slide(
        "深层的类别偏好更集中，零激活比例没有同步上升",
        "RQ1 编码基础  ·  SPARSENESS",
        "干净前向 2,000 底图；活跃单元为干净均值 >1e-4 的固定单元集",
        "稀疏度描述一个单元的平均响应集中在哪些类别上。十类均值相等时为零，只有一类响应时为 0.9。"
        "另一个指标统计单张图像上的零激活比例。右边两层的稀疏度相近，但空间平均后的零激活比例更低。",
        speaker="成员 1", duration_sec=50, kind="必讲",
    )
    layers = ["relu", "layer1", "layer2", "layer3", "pool"]
    s_med = [b["clean_sparseness"][l]["s_class_median"] for l in layers]
    z_frac = [b["clean_sparseness"][l]["zero_fraction_clean_mean"] for l in layers]
    add_text(s, 0.6, 1.22, 7.4, 0.34, "五层对比：类均值稀疏度 S 中位 vs 单图精确零激活比例", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.6, 7.5, 5.2, ["relu\n(stem)", "layer1", "layer2", "layer3", "pool\n(GAP)"],
                  [("类均值稀疏度 S 中位", s_med, TEAL), ("单图零激活比例均值", z_frac, PERSIMMON)],
                  y_min=0.0, y_max=0.62, y_num_fmt="0%", label_fmt="0%", label_size=10)
    add_card(s, 8.35, 1.28, 4.43, 2.15, title="类均值稀疏度与零激活比例", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.55, 1.82, 4.05, 0.55, "S = 1 − (Σ μc)² / (10 Σ μc²)", size=17, bold=True, color=DARK, align=PP_ALIGN.CENTER)
    add_text(s, 8.55, 2.42, 4.05, 0.9, "各类均值相等时 S=0，仅一类响应时 S=0.9\n零激活比例表示响应为零的频率", size=12, color=DARK, align=PP_ALIGN.CENTER)
    add_card(s, 8.35, 3.65, 4.43, 3.15, title="关键结论", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 8.52, 4.2, 4.12, 2.5, [
        [("类均值集中化：", {"bold": True}), (f"layer3 S 中位 {fnum(b['clean_sparseness']['layer3']['s_class_median'], 3)}", {})],
        [("零激活比例 ", {"bold": True}), (f"layer3 零激活 {fpct(b['clean_sparseness']['layer3']['zero_fraction_clean_mean'])}，pool 为 {fpct(b['clean_sparseness']['pool']['zero_fraction_clean_mean'], 0)}", {})],
    ], size=12.8, space_after_pt=8, valign=MSO_ANCHOR.MIDDLE)

    # ---- Slide 6: RQ1 CV2 spatial pooling ----
    s = ctx.add_slide(
        "空间平均后的 pool 特征相对变异较小",
        "RQ1 编码基础  ·  TRIAL VARIABILITY",
        "CV² = 平均试次内方差 / (平均激活)²，跨 σ 固定同一活跃单元集",
        "不同层的激活尺度不同。把激活同时乘以一个正数，方差和均值的平方会按相同倍数变化，因此二者的比值便于跨层比较。"
        "在 σ 为 0.1 时，layer3 单个位置的变异系数平方中位数约为 1.13，空间平均后约为 0.25。",
        speaker="成员 1", duration_sec=50, kind="必讲",
    )
    sigs = b["cv2_by_sigma"]["sigmas"]
    s_labels = [f"{x:g}" for x in sigs]
    s3_single = b["cv2_by_sigma"]["single"]["layer3"]["median"]
    s2_single = b["cv2_by_sigma"]["single"]["layer2"]["median"]
    s_pool = b["cv2_by_sigma"]["single"]["pool"]["median"]
    s_relu = b["cv2_by_sigma"]["single"]["relu"]["median"]
    add_text(s, 0.6, 1.22, 7.4, 0.34, "CV² 中位数随像素噪声 σ 变化（横轴为噪声档位标签）", size=13, bold=True, color=DARK)
    add_line_chart(s, 0.55, 1.6, 7.6, 5.2, s_labels,
                   [("layer3 单空间单元", s3_single, TEAL, False),
                    ("layer2 单空间单元", s2_single, TEAL_MID, True),
                    ("relu (stem) 单空间单元", s_relu, SLATE, False),
                    ("pool (= layer3 GAP)", s_pool, PERSIMMON, False, True)],
                   y_min=0.0, y_max=2.4, y_num_fmt="0.0", legend_size=10.5)
    add_card(s, 8.4, 1.28, 4.38, 3.15, title="尺度不变性 (CV²)", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.6, 1.86, 4.0, 0.55, "CV² = Var_trial / mean²", size=19, bold=True, color=DARK, align=PP_ALIGN.CENTER)
    add_bullets(s, 8.58, 2.5, 4.05, 1.85, [
        "不受激活整体乘以常数 a 的影响（Fano 会放大 a 倍）",
        "固定同一批活跃单元跨全部 σ 追踪",
    ], size=12.8, space_after_pt=8)
    add_metric_box(s, 8.4, 4.65, 2.1, 2.15, fnum(s3_single[4], 3), "layer3 单点 CV²\n@ σ=0.1", accent=TEAL, bg=TEAL_BG)
    add_metric_box(s, 10.68, 4.65, 2.1, 2.15, fnum(s_pool[4], 3), "pool CV²\n@ σ=0.1", accent=PERSIMMON, bg=PERSIMMON_BG)

    # ---- Slide 7: RQ2 criterion drift (member 2 begins) ----
    sd = D["sdt"]
    s = ctx.add_slide(
        "猫狗二选一  ｜  默认判据下，判猫比例随噪声增强先升后降",
        "RQ2 信号检测论  ·  RESPONSE BIAS",
        "猫 vs 狗任务，半 B 留出（猫狗各 75 底图，每图 30 试次）",
        notes_text=(
            "测试集中猫狗数量相同。判猫比例为 50% 意味着两种预测同样频繁。"
            f"随着噪声增大，判猫比例在 σ 为 0.2 时达到 {fpct(sd['network_default_frac_predict_cat'][5], 1)}，"
            f"随后降到 {fpct(sd['network_default_frac_predict_cat'][7], 1)}。"
            "判猫比例描述预测偏向。AUC 衡量模型区分猫和狗的能力，两者要分开看。"
        ),
        speaker="成员 2", duration_sec=60, kind="必讲",
    )
    sdt_sigs = [f"{x:g}" for x in sd["sigma_grid"]]
    pc_def = sd["thresholds"]["net_default_pc"]["pc_curve"]
    pc_mrg = sd["thresholds"]["net_margin_learnA_pc"]["pc_curve"]
    add_text(s, 0.6, 1.22, 7.4, 0.34, "半 B 猫狗正确率：默认 argmax 判据 vs 半 A 学判据阈值", size=13, bold=True, color=DARK)
    add_line_chart(s, 0.55, 1.6, 7.5, 5.2, sdt_sigs,
                   [("默认 argmax 正确率", pc_def, GRAY, True),
                    ("logit margin（半 A 学阈值）", pc_mrg, TEAL, False)],
                   y_min=0.45, y_max=1.0, y_num_fmt="0%", legend_size=11)
    add_card(s, 8.3, 1.28, 4.48, 1.2, title="判猫比例（50% 表示两种预测等频）", accent=PERSIMMON, fill=PERSIMMON_BG)
    fc_arr = sd["network_default_frac_predict_cat"]
    add_text(s, 8.45, 1.78, 4.18, 0.62, f"{fpct(fc_arr[0])}  →  {fpct(fc_arr[5])}  →  {fpct(fc_arr[7])}", size=23, bold=True, color=PERSIMMON, align=PP_ALIGN.CENTER)
    add_text(s, 8.45, 2.34, 4.18, 0.32, "σ = 0.01  →  0.2  →  0.4", size=11, color=GRAY, align=PP_ALIGN.CENTER)

    add_metric_box(s, 8.3, 2.72, 2.16, 1.9, fnum(sd["auc_curves"]["net_margin"][3], 3), "margin AUC\n@ σ=0.05", accent=TEAL, bg=TEAL_BG)
    add_metric_box(s, 10.62, 2.72, 2.16, 1.9, fnum(sd["auc_curves"]["net_margin"][4], 3), "margin AUC\n@ σ=0.1", accent=TEAL, bg=TEAL_BG)
    add_card(s, 8.3, 4.85, 4.48, 1.95, title="SDT 核心原则", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 8.46, 5.36, 4.2, 1.4, [
        "判猫门槛固定，得分分布随噪声变化",
        "感受性用判据无关 AUC 衡量，阈值在半 A 学",
    ], size=12.8, space_after_pt=7)

    # ---- Slide 8: SDT sigma star ----
    th = sd["thresholds"]
    u_rep_id = sd["best_unit_selected_on_halfA"]["unit_index"]
    u_med_id = sd["median_perf_unit_selected_on_halfA"]["unit_index"]
    s = ctx.add_slide(
        "猫狗任务的 75% 阈值 σ* ｜ 网络的点估计高于代表单元",
        "RQ2 信号检测论  ·  THRESHOLD σ*",
        "σ* 为半 B 正确率降至 75% 对应噪声；越大越耐噪；95% 区间为 10 组 jackknife",
        "把正确率降至 75% 时的噪声标准差定义为抗噪阈值。阈值越高，在同一正确率下能承受的噪声就越强。"
        f"先按干净响应统一方向，让高分都代表猫。半 A 选出的 #{u_rep_id} 在半 B 的 σ* 为 {th['unit_rep_learnA_pc']['sigma_star']:.4f}，网络 margin 为 {th['net_margin_learnA_pc']['sigma_star']:.4f}，重拟合 pool 为 {th['lr_refit_pool_pc']['sigma_star']:.4f}。这些是各自的点估计，未检验配对差异。"
        f"中位表现固定单元 #{u_med_id} 和 {sd['n_catdog_preferring_layer3_units']} 个候选单元的平均曲线在最小噪声档就低于 75%，因此不外推阈值。"
        "候选单元的汇总曲线和单个固定单元的曲线需要分开解释。",
        speaker="成员 2", duration_sec=65, kind="必讲",
    )
    add_metric_box(s, 0.55, 1.24, 3.9, 1.66,
                   fnum(th["net_margin_learnA_pc"]["sigma_star"], 4),
                   "网络 margin σ*（半 A 学阈值）",
                   accent=TEAL, bg=TEAL_BG,
                   sub_text=f"95% CI {fci(th['net_margin_learnA_pc']['ci95'], 4, scale=1.0)}")
    add_metric_box(s, 4.71, 1.24, 3.9, 1.66,
                   fnum(th["lr_refit_pool_pc"]["sigma_star"], 4),
                   "噪声重拟合 pool LR σ*",
                   accent=TEAL_MID, bg=TEAL_BG,
                   sub_text=f"95% CI {fci(th['lr_refit_pool_pc']['ci95'], 4, scale=1.0)}")
    add_metric_box(s, 8.87, 1.24, 3.9, 1.66,
                   fnum(th["unit_rep_learnA_pc"]["sigma_star"], 4),
                   f"高 AUC 代表单神经元 #{u_rep_id} σ*",
                   accent=PERSIMMON, bg=PERSIMMON_BG,
                   sub_text=f"95% CI {fci(th['unit_rep_learnA_pc']['ci95'], 4, scale=1.0)}")

    def fmt_star(entry):
        if entry["sigma_star"] is None:
            return "最小噪声档已低于 75%"
        return f"{fnum(entry['sigma_star'], 4)}  {fci(entry['ci95'], 4, scale=1.0)}"

    t_rows = [
        ["网络默认 fc argmax（固定判据）", fmt_star(th["net_default_pc"])],
        ["网络 logit margin（半 A 学阈值）", fmt_star(th["net_margin_learnA_pc"])],
        ["重拟合 LogReg layer3（半 A 学阈值）", fmt_star(th["lr_refit_layer3_pc"])],
        ["干净固定 LogReg pool / layer3", f"pool {fnum(th['lr_clean_pool_pc']['sigma_star'], 4)} / layer3 {fnum(th['lr_clean_layer3_pc']['sigma_star'], 4)}"],
        [f"代表固定单神经元 #{u_rep_id}（半 A 学阈值）", fmt_star(th["unit_rep_learnA_pc"])],
        [f"中位表现固定单神经元 #{u_med_id}（半 A 学阈值）", f"最小噪声档已低于 75%（曲线起点 {100 * th['unit_medfixed_learnA_pc']['pc_curve'][0]:.1f}%）"],
        ["随机固定单神经元期望曲线（跨单元平均）", f"最小噪声档已低于 75%（曲线起点 {100 * th['unit_pop_mean_learnA_pc']['pc_curve'][0]:.1f}%）"],
    ]
    add_table(s, 0.55, 3.08, 12.23, 3.75,
              ["读出方式（均在半 B 留出底图测试）", "σ* [95% CI] 或阈值状态"],
              t_rows, col_widths=[0.52, 0.48], font_size=11.5, header_size=12,
              highlight_rows={1: TEAL_BG, 4: PERSIMMON_BG})

    # ---- Slide 9: all-units pair-matched comparison ----
    au = sd["all_units_thresholds"]
    s = ctx.add_slide(
        "在相同类别对上，多数可测单元的抗噪阈值低于网络",
        "RQ2 信号检测论  ·  PAIR-MATCHED",
        "单元与网络在同一 (p, n) 类别对上测阈值",
        "每个单元选取平均响应最高和最低的两个类别，网络也在同一对类别上测试。我们只统计双方都能测出阈值的单元。"
        f"在半 A 学习判据时，{au['halfA_learned']['n_measurable_both']} 个单元共涉及 {au['halfA_learned']['n_distinct_ordered_pairs']} 个有序类别对。"
        "同一个类别对可能被多个单元选中，表中按单元计数。",
        speaker="成员 2", duration_sec=55, kind="必讲",
    )
    ha = au["halfA_learned"]
    cf_ = au["clean_fixed"]
    add_text(s, 0.6, 1.22, 6.8, 0.34, "单元 σ* 中位 vs 同配对类别任务网络 σ* 中位", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.62, 6.7, 5.15,
                  ["半 A 同规则学阈值", "干净固定同规则阈值"],
                  [("单神经元 σ* 中位", [ha["median_unit_sigma"], cf_["median_unit_sigma"]], PERSIMMON),
                   ("同配对网络 σ* 中位", [ha["median_net_sigma"], cf_["median_net_sigma"]], TEAL)],
                  y_min=0.0, y_max=0.15, y_num_fmt="0.00", label_fmt="0.0000", label_size=10)
    add_metric_box(s, 7.55, 1.3, 2.5, 1.95, fpct(ha["frac_unit_sigma_less_than_net"], 0), "单元 σ* 低于网络\n（半 A 同规则）", accent=TEAL, bg=TEAL_BG,
                   sub_text=f"{ha['n_measurable_both']} 个可测单元")
    add_metric_box(s, 10.28, 1.3, 2.5, 1.95, fpct(cf_["frac_unit_sigma_less_than_net"], 1), "单元 σ* 低于网络\n（干净固定规则）", accent=SLATE, bg=BG_LIGHT,
                   sub_text=f"{cf_['n_measurable_both']} 个可测单元")
    add_card(s, 7.55, 3.48, 5.23, 3.32, title="统计单位与比较范围", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 7.72, 4.02, 4.92, 2.7, [
        f"单元/网络比值中位：{fnum(ha['median_unit_over_net_ratio'], 3)}（半 A）/ {fnum(cf_['median_unit_over_net_ratio'], 3)}（干净固定）",
        f"半 A 学判据时，{ha['n_measurable_both']} 个单元对应 {ha['n_distinct_ordered_pairs']} 个有序类别对。",
        "同一类别对可重复出现。先逐单元计算比值，再取中位数。",
    ], size=12.8, space_after_pt=9, valign=MSO_ANCHOR.MIDDLE)

    # ---- Slide 10: E2 rotation method and tuning gate (member 2 continues) ----
    rt = D["rot"]
    g = rt["pilot_gate_sigma_005"]
    s = ctx.add_slide(
        "从离散判别走向连续估计：旋转角调谐与 Fisher 信息框架",
        "扩展 E2 连续刺激  ·  CONTINUOUS ESTIMATION",
        "20 张独立底图 × 36 角度（步长 10°）× 30 试次；预模糊 σ=0.8px",
        "每张底图上的每个单元都单独拟合一条曲线。对每个角度，取一半试次拟合，另一半检验。"
        f"例如 pool 有 20 张底图和 64 个单元，得到 {g['pool']['n_image_unit_pairs']} 个组合。"
        f"其中 {g['pool']['n_pairs_above_threshold']} 个组合的留出 R² 超过 0.3。这个结果只反映同一底图上的跨试次预测。",
        speaker="成员 2", duration_sec=55, kind="必讲",
    )
    add_metric_box(s, 0.55, 1.24, 3.9, 1.66, fnum(g["pool"]["median_heldout_R2"], 3), "pool 留出 R² 中位（σ=0.05）",
                   accent=TEAL, bg=TEAL_BG, sub_text=f"R²>0.3 的组合占 {fpct(g['pool']['frac_image_unit_pairs_heldout_R2_gt_0.3'], 1)}")
    add_metric_box(s, 4.71, 1.24, 3.9, 1.66, fnum(g["pool"]["median_tuning_snr_amp_over_sd"], 2), "pool 调谐幅度 / 试次 SD 中位",
                   accent=TEAL, bg=TEAL_BG, sub_text="按底图与单元的组合统计")
    add_metric_box(s, 8.87, 1.24, 3.9, 1.66, "均满足判据" if all(x["gate_pass"] for x in g.values()) else "未全部通过", "pool 与 layer3",
                   accent=TEAL, bg=TEAL_BG, sub_text="组合占比 ≥30% 且信噪比中位数 ≥1")

    add_card(s, 0.55, 3.12, 5.95, 3.7, title="刺激与防伪影设计", accent=SLATE, fill=BG_LIGHT)
    add_bullets(s, 0.73, 3.68, 5.6, 3.0, [
        [("旋转前预模糊 ", {"bold": True}), ("减小不同角度间的插值模糊差异", {})],
        [("奇偶试次分半：", {"bold": True}), ("偶数 15 试次拟合傅里叶曲线，奇数 15 试次独立测试", {})],
        [("按底图分别拟合 ", {"bold": True}), ("仅检验相同底图和角度上的新试次", {})],
    ], size=13, space_after_pt=9, valign=MSO_ANCHOR.MIDDLE)

    add_card(s, 6.75, 3.12, 6.03, 3.7, title="高斯 MLE、圆重心 COM 与 Fisher 信息", accent=TEAL, fill=BG_LIGHT)
    add_text(s, 6.95, 3.72, 5.65, 0.5, "I_F(θ) = (π/180)² Σᵤ [μ′ᵤ(θ)]² / vᵤ ,   CRB(θ) = 1 / I_F(θ)", size=15.5, bold=True, color=DARK)
    add_bullets(s, 6.93, 4.3, 5.7, 2.4, [
        "MLE：完整对角高斯对数似然（保留模板能量 −½Σ μ²/v 项）",
        "COM：基线扣减后的圆环向量重心（偏好角方向平均）",
        "CRB 前提：局部、无偏、精确调谐模型、独立高斯噪声",
    ], size=12.8, space_after_pt=8, valign=MSO_ANCHOR.MIDDLE)

    # ---- Slide 11: E2 rotation decoding and CRB attribution ----
    p05 = rt["results_by_sigma"]["0.05"]["pool"]
    l05 = rt["results_by_sigma"]["0.05"]["layer3"]
    s = ctx.add_slide(
        "角度解码误差随试次打乱而减小，仍高于独立高斯模型的下界",
        "扩展 E2 连续刺激  ·  ANGULAR ERROR",
        "σ=0.05  |  图中报告 20 张底图的均方根误差中位数，单位为度",
        "两层的最大似然解码误差都低于圆重心法。在每个角度内独立打乱各单元的试次后，误差进一步下降。"
        "每个单元的响应分布保持不变，这说明单元间的同步波动会影响解码。"
        "曲线的留出残差也高于按同一拟合流程得到的高斯模拟参照。大角度错误会拉高均方根误差。"
        "这些现象可能同时出现，现有对照无法分出各自的贡献。",
        speaker="成员 2", duration_sec=65, kind="必讲",
    )
    cats_rmse = ["pool (σ=0.05)", "layer3 (σ=0.05)"]
    add_text(s, 0.6, 1.2, 7.4, 0.34, "σ=0.05 下各解码基准的整体 RMSE 中位（度）", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.58, 7.5, 5.22, cats_rmse,
                  [("高斯 MLE（原始）", [p05["median_rmse_mle_deg"], l05["median_rmse_mle_deg"]], TEAL),
                   ("圆重心 COM（原始）", [p05["median_rmse_com_deg"], l05["median_rmse_com_deg"]], SLATE),
                   ("MLE（trial 打乱去相关）", [p05["median_rmse_mle_shuffled_deg"], l05["median_rmse_mle_shuffled_deg"]], TEAL_MID),
                   ("独立高斯模拟 MLE", [p05["median_rmse_sim_indep_gauss_deg"], l05["median_rmse_sim_indep_gauss_deg"]], PERSIMMON_MID),
                   ("CRB 等效 RMSE", [p05["median_rmse_crb_equiv_deg"], l05["median_rmse_crb_equiv_deg"]], PERSIMMON)],
                  y_min=0, y_max=98, y_num_fmt="0", label_fmt="0.0", label_size=9, legend_size=9.5)

    add_metric_box(s, 8.3, 1.25, 4.48, 1.42,
                   f"{fnum(l05['median_ratio_mse_sim_to_crb'], 3)}",
                   "独立高斯模拟下的 MSE / CRB（layer3）",
                   accent=TEAL, bg=TEAL_BG)
    add_card(s, 8.3, 2.85, 4.48, 3.95, title="三项观察", accent=PERSIMMON, fill=BG_LIGHT)
    add_bullets(s, 8.46, 3.38, 4.2, 3.35, [
        f"打乱试次后，layer3 的 RMSE 从 {fnum(l05['median_rmse_mle_deg'], 2)}° 降至 {fnum(l05['median_rmse_mle_shuffled_deg'], 2)}°。",
        f"pool 的留出残差是高斯模拟参照值的 {fnum(p05['residual_ratio'], 2)} 倍。",
        f"pool 的绝对角误差中位数为 {fnum(p05['median_abs_ang_err_mle_deg'], 1)}°，误差超过 60° 的试次占比中位数为 {fpct(p05['median_frac_err_gt_60deg_mle'], 1)}。",
    ], size=12.5, space_after_pt=8, valign=MSO_ANCHOR.MIDDLE)

    # ---- Slide 12: RQ3 linear probes fork (member 3 begins) ----
    dec = D["dec"]
    pool_dec = dec["by_layer"]["pool"]["per_sigma"]
    fixed = pool_dec["0.1"]["diff_vs_net_ci95"]["lr_clean_fixed"]
    refit = pool_dec["0.1"]["diff_vs_net_ci95"]["lr_noise_refit_cv"]
    s = ctx.add_slide(
        "十分类解码  ｜  带噪重拟合提高了高噪声下的正确率",
        "RQ3 群体解码  ·  LINEAR PROBES",
        "1,500 张底图配对 bootstrap，括号内为 95% 置信区间，pp 表示百分点",
        f"在 σ=0.1 时，网络正确率为 {fpct(pool_dec['0.1']['acc']['net_logits'], 2)}，干净固定探针为 {fpct(pool_dec['0.1']['acc']['lr_clean_fixed'], 2)}。后者减前者为 {fspp(fixed[0])} 个百分点，95% 区间为 {fci(fixed[1:])}。"
        f"带噪重拟合探针比网络高 {100*refit[0]:.2f} 个百分点，比干净固定探针高 {100*(refit[0]-fixed[0]):.2f} 个百分点。训练底图、试次数和正则化都有差别。重拟合仍低于低噪声时的 {fpct(pool_dec['0.01']['acc']['lr_noise_refit_cv'], 2)}。这些差距衡量当前线性解码表现，不能换算成信息损失。",
        speaker="成员 3", duration_sec=60, kind="必讲",
    )
    sig_keys_d = [f"{x:g}" for x in dec["sigmas"]]
    add_text(s, 0.6, 1.22, 7.4, 0.34, "pool 特征 10 类单试次准确率（1,500 底图配对评估）", size=13, bold=True, color=DARK)
    add_line_chart(s, 0.55, 1.6, 7.55, 5.2, sig_keys_d,
                   [("网络 logits（固定）", [pool_dec[k]["acc"]["net_logits"] for k in sig_keys_d], TEAL, False),
                    ("干净固定 LogReg", [pool_dec[k]["acc"]["lr_clean_fixed"] for k in sig_keys_d], SLATE, True),
                    ("噪声重拟合 LogReg（CV）", [pool_dec[k]["acc"]["lr_noise_refit_cv"] for k in sig_keys_d], PERSIMMON, False)],
                   y_min=0.05, y_max=1.0, y_num_fmt="0%", legend_size=11)

    rows_p = []
    for lk in ["pool", "layer3"]:
        for sk in ["0.05", "0.1"]:
            e = dec["by_layer"][lk]["per_sigma"][sk]
            d3 = e["diff_vs_net_ci95"]["lr_noise_refit_cv"]
            rows_p.append([lk, f"σ={sk}", fpct(e["acc"]["lr_noise_refit_cv"]),
                           f"{fspp(d3[0])} pp\n{fci([d3[1], d3[2]], 2)}"])
    add_table(s, 8.35, 1.32, 4.43, 3.45,
              ["层", "噪声", "重拟合 acc", "重拟合−网络 (pp)"],
              rows_p, col_widths=[1.2, 0.95, 1.2, 1.55], font_size=11, header_size=10.5,
              highlight_rows={1: TEAL_BG, 3: TEAL_BG}, row_height=0.55)
    add_card(s, 8.35, 5.0, 4.43, 1.8, title="pool 干净固定探针减网络（σ=0.1）", accent=TEAL, fill=BG_LIGHT)
    add_text(s, 8.55, 5.5, 4.05, 1.2,
             f"{fspp(fixed[0])} pp，95% CI {fci(fixed[1:])} pp\n分类正确率无法量化信息损失。",
             size=12.5, color=DARK)
