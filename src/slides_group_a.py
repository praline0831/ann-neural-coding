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
            "【开场讲稿】各位老师、同学好。我们的项目题目是“把人工神经网络看作神经群体”。"
            "我们选择课件 L4 第 70 页给出的项目建议：把神经科学里研究神经编码、解码和信息的方法，用到卷积神经网络 ResNet-20 的内部单元上。"
            "输入噪声增强时，原网络的正确率会降低。换用带噪数据重新训练的线性读出，能够改善多少？"
            "（提醒：汇报前请在封面括号处填入四位组员姓名。）"
        ),
        speaker="成员 1",
        duration_sec=30,
    )
    add_rect(s, 0, 0, 13.333, 7.5, fill=WHITE)
    add_rect(s, 0, 0, 0.22, 7.5, fill=TEAL)
    add_text(s, 0.85, 0.85, 11.6, 0.36, "《系统和计算神经科学导论》  ·  L4 Project", size=15, bold=True, color=TEAL)
    add_text(s, 0.85, 1.5, 11.6, 1.0, "把人工神经网络看作神经群体", size=40, bold=True, color=DARK)
    add_text(s, 0.85, 2.55, 11.6, 0.65, "ResNet-20 在像素噪声下的编码、解码、信息与噪声相关分析", size=23, color=SLATE)
    add_rect(s, 0.85, 3.42, 3.2, 0.04, fill=PERSIMMON)
    labels = ["调谐与试次变异", "信号检测论与阈值", "线性/模板解码与信息", "噪声相关与训练分布"]
    for i, lab in enumerate(labels):
        x = 0.85 + i * 2.95
        add_rect(s, x, 3.85, 2.75, 0.62, fill=BG_LIGHT)
        add_rect(s, x, 3.85, 2.75, 0.04, fill=TEAL if i % 2 == 0 else TEAL_MID)
        add_text(s, x + 0.05, 3.93, 2.65, 0.5, lab, size=13.5, bold=True, color=DARK,
                 align=PP_ALIGN.CENTER)
    add_text(s, 0.85, 5.35, 11.6, 0.4, "小组成员：（姓名 1）  ·  （姓名 2）  ·  （姓名 3）  ·  （姓名 4）", size=16, color=DARK)
    add_text(s, 0.85, 5.88, 11.6, 0.36, "实验对象：CIFAR-10 预训练 ResNet-20（开源权重）  |  权重离线固定 · 测试底图严格互斥划分", size=12.5, color=GRAY)
    add_text(s, 11.6, 7.08, 1.18, 0.28, "1 / %d" % ctx.total_pages, size=10, color=GRAY, align=PP_ALIGN.RIGHT)

    # ---- Slide 2: Question map and headline answers ----
    s = ctx.add_slide(
        "一个对照问题：单神经元和整体行为，谁的抗噪极限更高？",
        "研究问题  ·  QUESTION MAP",
        "对照：课件 L4 p23–31 Britten et al. (1992) MT 实验  |  结果源：各模块 results.json",
        "【口头讲稿】在生物视觉里有一个经典结论：Britten 等人 1992 年在猕猴 MT 区发现，单神经元的运动方向阈值和心理物理阈值差不多在同一对角线上。"
        "在这项猫狗二选一任务中，网络的抗噪阈值点估计高于半 A 选出的代表单元。后面还会检查其他类别对。"
        "接下来介绍四个研究问题，并讨论噪声来源、连续变量估计与训练条件。",
        speaker="成员 1", duration_sec=55, kind="必讲",
    )
    add_card(s, 0.55, 1.28, 4.1, 5.55, title="生物参照：Britten MT (1992)", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 0.7, 1.88, 3.8, 0.6, "“单神经元 ≈ 行为阈值”", size=21, bold=True, color=SLATE, align=PP_ALIGN.CENTER)
    add_bullets(s, 0.75, 2.75, 3.7, 3.9, [
        "课件 L4 p31 原图：神经测量与心理测量阈值散点沿对角线分布",
        "本项目的猫狗任务中，网络阈值更高",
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
        f"权重 SHA-256 前 16 位：{m['weight_sha256'][:16]}…  |  抽样种子 unit_seed={m['unit_seed']}  |  模型：chenyaofo ResNet-20",
        "【口头讲稿】我们把 CNN 特征图上的单元类比成神经元。每个卷积层不是只取通道平均，而是在全部通道和空间位置里固定随机抽 512 个具体坐标 (c,h,w) 的单元，保证加噪前后追踪的是同一个空间感受野。"
        "另外单独取 fc 输入的 pool，它是 layer3 全局空间平均后的 64 个通道，用来对比‘单空间位置单元’和‘空间汇聚特征’的差别。"
        "所有网络前向都在 eval 模式下进行，批归一化用训练好的运行统计量，内部掩码 hook 会真实传到下游网络。",
        speaker="成员 1", duration_sec=45, kind="必讲",
    )
    stages = [
        ("输入图像", "3×32×32", "加像素噪声\nclip 到 [0,1]", SLATE, 1.55),
        ("stem (relu)", "16×32×32", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("layer1", "16×32×32", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("layer2", "32×16×16", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("layer3", "64×8×8", "抽样 512 个\n单空间单元", TEAL, 1.65),
        ("GAP → pool", "64 通道", "全部 64 个\n空间平均通道", PERSIMMON, 1.65),
        ("fc logits", "10 类", "网络默认行为\nlogits.argmax", SLATE, 1.55),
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
    add_card(s, 6.75, 4.45, 6.03, 2.35, title="严格离线可复现", accent=SLATE, fill=BG_LIGHT)
    add_bullets(s, 6.92, 4.98, 5.75, 1.75, [
        "权重离线缓存加载，SHA-256 固定；eval() 模式下 BN 用运行统计",
        "掩码 hook 返回缩放后张量，确保掩码真实传播到 pool 与 logits",
    ], size=13.5, space_after_pt=8)

    # ---- Slide 4: Disjoint splits and anti-leakage ----
    s = ctx.add_slide(
        "底图严格互斥：半 A 学习与挑选，半 B 只做一次评估",
        "实验设计  ·  DATA DISCIPLINE",
        "数据：CIFAR-10 测试集 10,000 张分层划分  |  四主池两两最大交集 = 0 张（程序断言）  |  split_seed=20261225",
        "【口头讲稿】做神经科学阈值得特别注意选择偏差和底图泄漏。我们把 CIFAR-10 测试集每类 1000 张切成四个互斥主池，代码里强制断言两两交集为零。"
        "信号检测实验将主带噪池 1500 张再平分成两半：半 A 用来挑代表神经元、学阈值和重拟合权重；半 B 完全留出，只用来测曲线、AUC、σ* 和置信区间。"
        "所有交叉验证都按底图 GroupKFold 分折，标准差和 scaler 只在训练折拟合；算置信区间时，独立单元是底图而不是同一底图的 30 次重复试次。",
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

    add_card(s, 8.5, 1.28, 4.28, 5.52, title="四条防过拟合纪律", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 8.68, 1.86, 3.95, 4.85, [
        [("代表单元不挑测试集：", {"bold": True}), (f"#{D['sdt']['best_unit_selected_on_halfA']['unit_index']} 按半 A 定向 AUC 选出", {})],
        [("判据规则写清：", {"bold": True}), ("固定判据与半 A 学阈值两种口径并排报告", {})],
        [("训练试次去冗余：", {"bold": True}), ("十分类主探针 训练折每图只用前 4 个试次拟合，测试用全部 30 个试次", {})],
        [("底图配对区间：", {"bold": True}), ("1,000 次底图 bootstrap 或底图配对 t 区间，不把试次当独立样本", {})],
    ], size=12.8, space_after_pt=10)

    # ---- Slide 5: RQ1 sparseness vs silence ----
    s = ctx.add_slide(
        "RQ1：类均值稀疏度随深度上升，但单图静默在 pool 消失",
        "RQ1 编码基础  ·  SPARSENESS",
        "数据：basics_results.json  |  干净前向 2,000 底图；活跃单元为干净均值 >1e-4 的固定单元集",
        "【口头讲稿】先看 RQ1。我们把两个容易混淆的概念分开：一个是 Treves–Rolls 型类均值稀疏度 S，衡量 10 个类别均值轮廓有多集中，全类相等为 0、只对一类响应为 1；另一个是单张图上的 ReLU 精确零激活比例。"
        "图中深青柱是类均值稀疏度 S、柿色柱是单图零激活比例，对比可以看到：类均值稀疏度从浅层约 0.01–0.02 升到 layer3 和 pool 的约 0.47–0.50，跟深层选择性增强一致。"
        "但单图精确零激活比例在卷积层高达 15%–37%，到了 pool 反而降到 0——因为 pool 对 64 个空间位置做了非负平均，几乎不会再精确为 0。所以‘深层稀疏’要看你指的是哪一种稀疏。",
        speaker="成员 1", duration_sec=50, kind="必讲",
    )
    layers = ["relu", "layer1", "layer2", "layer3", "pool"]
    s_med = [b["clean_sparseness"][l]["s_class_median"] for l in layers]
    z_frac = [b["clean_sparseness"][l]["zero_fraction_clean_mean"] for l in layers]
    add_text(s, 0.6, 1.22, 7.4, 0.34, "五层对比：类均值稀疏度 S 中位 vs 单图精确零激活比例", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.6, 7.5, 5.2, ["relu\n(stem)", "layer1", "layer2", "layer3", "pool\n(GAP)"],
                  [("类均值稀疏度 S 中位", s_med, TEAL), ("单图零激活比例均值", z_frac, PERSIMMON)],
                  y_min=0.0, y_max=0.62, y_num_fmt="0%", label_fmt="0%", label_size=10)
    add_card(s, 8.35, 1.28, 4.43, 2.15, title="两个指标的定义", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.55, 1.82, 4.05, 0.55, "S = 1 − (Σ μc)² / (10 Σ μc²)", size=17, bold=True, color=DARK, align=PP_ALIGN.CENTER)
    add_text(s, 8.55, 2.42, 4.05, 0.9, "S=0 类均值全平；S=1 仅一类有响应\n零激活比例 = 单图 r=0 的频率", size=12, color=DARK, align=PP_ALIGN.CENTER)
    add_card(s, 8.35, 3.65, 4.43, 3.15, title="关键结论", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 8.52, 4.2, 4.12, 2.5, [
        [("类均值集中化：", {"bold": True}), (f"layer3 S 中位 {fnum(b['clean_sparseness']['layer3']['s_class_median'], 3)}", {})],
        [("单图静默不同步：", {"bold": True}), (f"layer3 零激活 {fpct(b['clean_sparseness']['layer3']['zero_fraction_clean_mean'])}，pool 为 {fpct(b['clean_sparseness']['pool']['zero_fraction_clean_mean'], 0)}", {})],
    ], size=12.8, space_after_pt=8)

    # ---- Slide 6: RQ1 CV2 spatial pooling ----
    s = ctx.add_slide(
        "RQ1：单点深层涨落剧烈，空间平均是内置降噪池",
        "RQ1 编码基础  ·  TRIAL VARIABILITY",
        "数据：basics_results.json  |  CV² = 平均试次内方差 / (平均激活)²，跨 σ 固定同一活跃单元集",
        "【口头讲稿】为什么不用 Fano factor 跨层直接比？因为 CNN 激活是连续值，乘以常数 a 方差放大 a²，Fano 也跟着变 a 倍；CV² 是方差除以均值平方，尺度不变，跨层比较公平。"
        "右图画了 CV² 中位数随噪声的变化。在 σ=0.1 时，layer2 和 layer3 的单空间位置单元 CV² 中位数超过 1.1，意味着试次标准差已经超过平均激活本身。"
        "但同样 layer3 的信号经过空间平均变成 pool 后，CV² 降到 0.25，不到单点的四分之一——空间汇聚天然压掉了跨位置不完全同步的噪声。",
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
        "猫狗二选一  ｜  固定判据下的预测逐渐偏向猫",
        "RQ2 信号检测论  ·  RESPONSE BIAS",
        "数据：sdt_results.json  |  猫 vs 狗任务，半 B 留出（猫狗各 75 底图，每图 30 试次）",
        notes_text=(
            "【口头讲稿】下面进入信号检测论。先看一个很容易被忽略的现象：如果不调整分类判据，直接看默认 argmax 的猫狗正确率（图中灰色方块虚线），在 σ=0.05 就掉到 78%，σ=0.1 只剩 54.3%。"
            f"但看右上角的类均衡判猫比例：从 σ=0.01 的 {fpct(sd['network_default_frac_predict_cat'][0], 1)}（接近无偏的 50%）一路涨到 σ=0.05 的 {fpct(sd['network_default_frac_predict_cat'][3], 1)}、σ=0.1 的 {fpct(sd['network_default_frac_predict_cat'][4], 1)}，σ=0.2 更是到 {fpct(sd['network_default_frac_predict_cat'][5], 1)}。"
            "也就是说噪声使网络判别分数相对判猫门槛整体偏向猫一侧，模型大量猜猫，dog 试次被大批误判成 cat，均衡正确率自然跌向 50%。"
            f"同时感受性并没有跌到零：σ=0.05 时 margin 的 AUC 还有 {fnum(sd['auc_curves']['net_margin'][3], 3)}。所以在 SDT 里必须把判据和感受性分开，用半 A 学阈值再测半 B。"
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
    add_card(s, 8.3, 1.28, 4.48, 1.2, title="默认判据判为猫的比例（均衡样本应为 50%）", accent=PERSIMMON, fill=PERSIMMON_BG)
    fc_arr = sd["network_default_frac_predict_cat"]
    add_text(s, 8.45, 1.78, 4.18, 0.62, f"{fpct(fc_arr[0])}  →  {fpct(fc_arr[3])}  →  {fpct(fc_arr[4])}", size=23, bold=True, color=PERSIMMON, align=PP_ALIGN.CENTER)
    add_text(s, 8.45, 2.34, 4.18, 0.32, "σ = 0.01  →  0.05  →  0.1", size=11, color=GRAY, align=PP_ALIGN.CENTER)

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
        "数据：sdt_results.json  |  σ* 为半 B 正确率降至 75% 对应噪声；越大越耐噪；95% 区间为 10 组 jackknife",
        "【口头讲稿】阈值指标 σ* 定义为正确率降到 75% 时的噪声大小。注意方向：75% 是 50% 随机猜和 100% 之间的一半，σ* 越大说明越能扛噪声。"
        f"先按干净响应统一方向，让高分都代表猫。半 A 选出的 #{u_rep_id} 在半 B 的 σ* 为 {th['unit_rep_learnA_pc']['sigma_star']:.4f}，网络 margin 为 {th['net_margin_learnA_pc']['sigma_star']:.4f}，重拟合 pool 为 {th['lr_refit_pool_pc']['sigma_star']:.4f}。这些是各自的点估计，未检验配对差异。"
        f"中位表现固定单元 #{u_med_id} 和 {sd['n_catdog_preferring_layer3_units']} 个候选单元的平均曲线在最小噪声档就低于 75%，因此不外推阈值。"
        "按每张图片分别取跨单元正确率中位数，会随图片更换单元，不能把它解释成某个固定单元的表现。",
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
        "逐单元配对类别对比较：去掉“任务难度不公”后结论不变",
        "RQ2 信号检测论  ·  PAIR-MATCHED",
        "数据：sdt_results.json (all_units_thresholds)  |  单元与网络在同一 (p, n) 类别对上测阈值",
        "【口头讲稿】有同学会问：很多 layer3 单元偏好的是汽车或鸟，不是猫狗，让它们做猫狗比较吃亏。我们专门做了公平对照：对每个单元，挑它自己最偏好的类别 p 和最不偏好的类别 n，让它做 p 对 n 的区分；同时让网络在完全同一个 (p,n) 类别对上用 margin 测阈值，两边用一模一样的判据规则。"
        "这样比完之后，在半 A 学阈值规则下，488 个双可测单元里 100% 的单元 σ* 低于同任务的网络，单元比网络的比值中位是 0.451，反过来网络能承受约 2.22 倍的噪声。即使阈值在干净集学死后固定不动，也有 89.6% 的单元低于网络。",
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
                   sub_text=f"n = {ha['n_measurable_both']} 个双可测单元")
    add_metric_box(s, 10.28, 1.3, 2.5, 1.95, fpct(cf_["frac_unit_sigma_less_than_net"], 1), "单元 σ* 低于网络\n（干净固定规则）", accent=SLATE, bg=BG_LIGHT,
                   sub_text=f"n = {cf_['n_measurable_both']} 个双可测单元")
    add_card(s, 7.55, 3.48, 5.23, 3.32, title="与 Britten MT（L4 p31）方向相反", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 7.72, 4.02, 4.92, 2.7, [
        f"单元/网络比值中位：{fnum(ha['median_unit_over_net_ratio'], 3)}（半 A）/ {fnum(cf_['median_unit_over_net_ratio'], 3)}（干净固定）",
        "结构原因：网络读出整合全部 64 通道加权求和，群体冗余充分释放",
        "噪声原因：像素噪声对 CNN 是训练外 OOD 扰动，不同于 MT 物理相干度",
    ], size=12.8, space_after_pt=9)

    # ---- Slide 10: E2 rotation method and tuning gate (member 2 continues) ----
    rt = D["rot"]
    g = rt["pilot_gate_sigma_005"]
    s = ctx.add_slide(
        "从离散判别走向连续估计：旋转角调谐与 Fisher 信息框架",
        "扩展 E2 连续刺激  ·  CONTINUOUS ESTIMATION",
        "数据：rotation_results.json  |  20 张独立底图 × 36 角度（步长 10°）× 30 试次；预模糊 σ=0.8px",
        "【口头讲稿】接下来把刺激从离散标签换成连续变量——正方形图像的平面旋转角。SDT 研究离散二选一，连续估计就自然引出课件第 48、49 页的 Fisher 信息和 Cramér–Rao 下界。"
        "实验上我们有两个小心思：第一，旋转前统一加 0.8 像素高斯预模糊，否则 0 度和 45 度的双线性插值模糊程度不同，会伪造角度调谐；第二，30 个试次按奇偶分半，偶数试次拟合三阶傅里叶调谐曲线，奇数试次完全独立测留出 R² 和解码误差。"
        "预注册门槛定的是留出 R²>0.3 单元比例至少 30%、且调谐幅度除以试次标准差中位至少 1.0。结果两层都大幅超标：pool 留出 R² 中位 0.682，93.4% 的单元超过 0.3。说明 CNN 单元确实有真实的连续角度调谐。",
        speaker="成员 2", duration_sec=55, kind="必讲",
    )
    add_metric_box(s, 0.55, 1.24, 3.9, 1.66, fnum(g["pool"]["median_heldout_R2"], 3), "pool 留出 R² 中位（σ=0.05）",
                   accent=TEAL, bg=TEAL_BG, sub_text=f"R²>0.3 单元比例：{fpct(g['pool']['frac_units_heldout_R2_gt_0.3'], 1)}")
    add_metric_box(s, 4.71, 1.24, 3.9, 1.66, fnum(g["pool"]["median_tuning_snr_amp_over_sd"], 2), "pool 调谐幅度 / 试次 SD 中位",
                   accent=TEAL, bg=TEAL_BG, sub_text="预注册门槛：≥ 1.0（通过）")
    add_metric_box(s, 8.87, 1.24, 3.9, 1.66, "预注册门槛通过", "pool 与 layer3 同时通过",
                   accent=TEAL, bg=TEAL_BG, sub_text="规则：R²>0.3 比例 ≥30% 且 SNR ≥1.0")

    add_card(s, 0.55, 3.12, 5.95, 3.7, title="刺激与防伪影设计", accent=SLATE, fill=BG_LIGHT)
    add_bullets(s, 0.73, 3.68, 5.6, 3.0, [
        [("统一预模糊 σ=0.8 px：", {"bold": True}), ("消除双线性插值在 0°/45° 模糊不等的重采样伪影", {})],
        [("奇偶试次分半：", {"bold": True}), ("偶数 15 试次拟合傅里叶曲线，奇数 15 试次独立测试", {})],
        [("独立底图池：", {"bold": True}), ("20 张 rot 底图与 clean/noisy/rob 全部互斥", {})],
    ], size=13, space_after_pt=9)

    add_card(s, 6.75, 3.12, 6.03, 3.7, title="高斯 MLE、圆重心 COM 与 Fisher 信息", accent=TEAL, fill=BG_LIGHT)
    add_text(s, 6.95, 3.72, 5.65, 0.5, "I_F(θ) = (π/180)² Σᵤ [μ′ᵤ(θ)]² / vᵤ ,   CRB(θ) = 1 / I_F(θ)", size=15.5, bold=True, color=DARK)
    add_bullets(s, 6.93, 4.3, 5.7, 2.4, [
        "MLE：完整对角高斯对数似然（保留模板能量 −½Σ μ²/v 项）",
        "COM：基线扣减后的圆环向量重心（偏好角方向平均）",
        "CRB 前提：局部、无偏、精确调谐模型、独立高斯噪声",
    ], size=12.8, space_after_pt=8)

    # ---- Slide 11: E2 rotation decoding and CRB attribution ----
    p05 = rt["results_by_sigma"]["0.05"]["pool"]
    l05 = rt["results_by_sigma"]["0.05"]["layer3"]
    s = ctx.add_slide(
        "MLE 优于 COM；实测远超 CRB 的三重来源被定量拆开",
        "扩展 E2 连续刺激  ·  CRB ATTRIBUTION",
        "数据：rotation_results.json（σ=0.05）  |  RMSE 为 20 张底图各自整体 RMSE 的中位数（单位：度）",
        "【口头讲稿】先看解码器本身：高斯 MLE 明显比简单圆重心 COM 准，layer3 上 MLE 中位 9.52 度，COM 要 43.9 度。但为什么实测 RMSE 远高于 CRB 等效线？"
        "我们没有停在‘理论比实测低’就结束，而是做了两个受控基准把原因拆开。第一，用完全独立的高斯模拟噪声喂给同一个 MLE 解码器，layer3 的模拟 MSE 除以 CRB 只有 1.018——证明 Fisher 公式和我们的代码实现本身是对的。"
        "第二，把真实测试试次在每个角度内跨单元打乱去相关，layer3 RMSE 从 9.52 掉到 3.53 度，说明跨单元同步噪声相关是主要推手之一。第三是曲线拟合残差和全局多峰跳峰：pool 的绝对误差中位数其实只有 15 度，但近两成试次跳到 60 度以外，把 RMSE 拉到 58.8 度。CRB 只管真值附近的局部方差，本来就不管跳错峰的离群误差。",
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
                   "独立高斯模拟 MSE / CRB（layer3，理想=1）",
                   accent=TEAL, bg=TEAL_BG)
    add_card(s, 8.3, 2.85, 4.48, 3.95, title="CRB 与实测差距的三点归因", accent=PERSIMMON, fill=BG_LIGHT)
    add_bullets(s, 8.46, 3.38, 4.2, 3.35, [
        [("① 跨单元噪声相关：", {"bold": True}), (f"去相关后 layer3 RMSE {fnum(l05['median_rmse_mle_deg'], 1)}° → {fnum(l05['median_rmse_mle_shuffled_deg'], 2)}°", {})],
        [("② 调谐模型失配：", {"bold": True}), (f"pool 模型残差超出期望 {fnum(p05['model_resid_excess_ratio_median'], 2)} 倍", {})],
        [("③ 全局多峰跳峰：", {"bold": True}), (f"pool 绝对误差中位仅 {fnum(p05['median_abs_ang_err_mle_deg'], 0)}°，但超 60° 误差占 {fpct(p05['median_frac_err_gt_60deg_mle'], 1)}；CRB 不约束局部之外的跳变", {})],
    ], size=12.5, space_after_pt=8)

    # ---- Slide 12: RQ3 linear probes fork (member 3 begins) ----
    dec = D["dec"]
    pool_dec = dec["by_layer"]["pool"]["per_sigma"]
    fixed = pool_dec["0.1"]["diff_vs_net_ci95"]["lr_clean_fixed"]
    refit = pool_dec["0.1"]["diff_vs_net_ci95"]["lr_noise_refit_cv"]
    s = ctx.add_slide(
        "十分类解码  ｜  带噪重拟合提高了高噪声下的正确率",
        "RQ3 群体解码  ·  LINEAR PROBES",
        "数据来自 decoding_results.json  |  1,500 张底图配对 bootstrap，括号内为 95% 置信区间，pp 表示百分点",
        f"【口头讲稿】在 σ=0.1 时，网络正确率为 {fpct(pool_dec['0.1']['acc']['net_logits'], 2)}，干净固定探针为 {fpct(pool_dec['0.1']['acc']['lr_clean_fixed'], 2)}。后者减前者为 {fspp(fixed[0])} 个百分点，95% 区间为 {fci(fixed[1:])}。"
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
