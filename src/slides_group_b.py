# -*- coding: utf-8 -*-
"""Slides 13-22: RQ3 templates/info (member 3) -> E3 noise-aug story (member 3) -> RQ4 and geometry (member 4)."""
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

from slides_helpers import (
    BG_ALT, BG_LIGHT, DARK, GRAY, PERSIMMON, PERSIMMON_BG, SLATE, TEAL, TEAL_BG, TEAL_MID, TEAL_SOFT, WHITE,
    add_arrow, add_bar_chart, add_bullets, add_card, add_line, add_line_chart, add_metric_box, add_oval,
    add_rect, add_table, add_text, fci, fnum, fpct, fspp,
)


def build_b(ctx):
    D = ctx.D
    dec = D["dec"]
    info = D["info"]
    na = D["na"]
    rob = D["rob"]
    nz = D["noise"]

    # ---- Slide 13: Template decoders and Poisson -f term ----
    s = ctx.add_slide(
        "模板解码：分布内泊松/高斯 MLE 追平网络，OOD 高噪同崩",
        "RQ3 群体解码  ·  TEMPLATE MLE",
        "数据：decoding_results.json  |  模板 f_i(s) 只在 clean_train（与带噪底图零重叠）估计",
        "【口头讲稿】除了判别式的 LogReg，我们也试了课件 L4 第 43–45 页基于调谐模板的最大似然解码。在 σ=0.01 低噪时，完整泊松 MLE 达到 91.45%，跟网络 logits 的 91.15% 基本持平——说明低噪下单试次模板匹配已经足够强。"
        "到了 σ=0.1 外推噪声，所有基于干净模板的解码器一起掉到 20% 左右。这一页也顺带把泊松公式里的 −f 项讲清楚：课件第 45 页末行只写了 Σ r_i ln f_i，省略了随候选类别变化的 −Σ f_i 项；我们两种都算了。低噪下含 −f 的完整形式更好（91.5% 对 90.2%）；高噪下两者都失效，差别只是随机水平附近的偏置方向。",
        speaker="成员 3", duration_sec=45, kind="可伸缩页",
    )
    cats_t = ["σ=0.01 (低噪)", "σ=0.1 (高噪)"]
    pk = ["0.01", "0.1"]
    pool_a = dec["by_layer"]["pool"]["per_sigma"]
    add_bar_chart(s, 0.55, 1.35, 7.4, 4.6, cats_t,
                  [("网络 logits", [pool_a[k]["acc"]["net_logits"] for k in pk], TEAL),
                   ("完整泊松 MLE (含 −f)", [pool_a[k]["acc"]["poisson_mle_full"] for k in pk], SLATE),
                   ("干净高斯 MLE", [pool_a[k]["acc"]["gauss_clean_mle"] for k in pk], TEAL_MID),
                   ("重拟合高斯 MLE (CV)", [pool_a[k]["acc"]["gauss_refit_cv_mle"] for k in pk], PERSIMMON)],
                  y_min=0, y_max=1.05, y_num_fmt="0%", label_fmt="0%", label_size=9.5, legend_size=9.5)

    add_card(s, 8.25, 1.28, 4.53, 2.65, title="泊松似然的 −f 项（课件 L4 p45）", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.42, 1.8, 4.2, 0.45, "ℓ(s) = Σ rᵢ ln fᵢ(s) − Σ fᵢ(s)", size=16, bold=True, color=DARK, align=PP_ALIGN.CENTER)
    add_text(s, 8.42, 2.32, 4.2, 1.45,
             f"−Σ fᵢ(s) 随候选类别变化，不能如 ∏rᵢ! 般略去。\n低噪 pool：完整 {fpct(pool_a['0.01']['acc']['poisson_mle_full'], 1)} vs 略去 −f {fpct(pool_a['0.01']['acc']['poisson_no_f_term'], 1)}。",
             size=12.5, color=DARK)

    add_card(s, 8.25, 4.12, 4.53, 1.85, title="分布内 vs 分布外边界", accent=PERSIMMON, fill=PERSIMMON_BG)
    add_text(s, 8.42, 4.65, 4.2, 1.2,
             f"低噪泊松 MLE 追平网络 → 分布内信息充足\n高噪固定泊松/高斯跌至 {fpct(min(pool_a['0.1']['acc'][k] for k in ('poisson_mle_full', 'poisson_no_f_term', 'gauss_clean_mle')), 1)}–{fpct(max(pool_a['0.1']['acc'][k] for k in ('poisson_mle_full', 'poisson_no_f_term', 'gauss_clean_mle')), 1)}\n重拟合高斯另列：{fpct(pool_a['0.1']['acc']['gauss_refit_cv_mle'], 1)}",
             size=12, color=DARK)

    # ---- Slide 14: Mutual information ----
    s = ctx.add_slide(
        "互信息：零值独立分箱 + 底图块置换零假设，结论可检验",
        "RQ3 信息论  ·  MUTUAL INFORMATION",
        "数据：info_results.json  |  未截断双侧 Miller–Madow 校正；小词在 σ=0.1 试次上以中位数二分",
        "【口头讲稿】信息论指标看互信息。这里有两个技术坑我们专门处理了：第一，ReLU 精确零很多，普通分位数分箱会把 0 和正值并到一箱，我们给精确 0 单独设箱；第二，互信息估计不能 max(0) 截断掩盖偏差，而是保留未截断的 Miller–Madow 校正，并配经验置换零假设。"
        "右边表最重要的一点是零假设怎么做：在带噪试次里同一底图的 30 个试次高度相关，如果把试次标签逐个随机打乱，会破坏这种聚类、造出过窄的假零假设。所以我们用底图块置换——把整张图 30 个试次绑在一起换标签。结果显示，即使在 σ=0.1 强噪声下，4 个单元组成的二值词在 pool 里仍携带 0.272 bits 类别信息，而块置换零假设均值只有 0.010 bits。说明信息在单单元里被压缩了，但在小群体组合里仍真实存在。",
        speaker="成员 3", duration_sec=55, kind="必讲",
    )
    layers_m = ["layer3", "pool"]
    mi_c = [info["per_unit"]["clean"][l]["mi_median"] for l in layers_m]
    mi_n = [info["per_unit"]["noisy_s01"][l]["mi_median"] for l in layers_m]
    add_text(s, 0.6, 1.22, 5.2, 0.34, "单单元类别 MI 中位 (bits)：clean vs σ=0.1", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.62, 5.2, 5.15, ["layer3", "pool"],
                  [("干净前向", mi_c, TEAL), ("σ=0.1 带噪试次", mi_n, PERSIMMON)],
                  y_min=0, y_max=0.62, y_num_fmt="0.0", label_fmt="0.000", label_size=10)

    sw = info["small_word"]["layers"]["pool"]
    rows_mi = []
    for i, N in enumerate(sw["class"]["N"]):
        rows_mi.append([str(N), fnum(sw["class"]["mean"][i], 3), fnum(sw["class"]["null_mean"][i], 4)])
    add_text(s, 6.1, 1.22, 6.6, 0.34, "pool 小词 I(class; word) 与底图块置换零假设（σ=0.1）", size=13, bold=True, color=DARK)
    add_table(s, 6.1, 1.65, 6.68, 2.95,
              ["单元数 N", "观察 I(class; word) (bit)", "块置换零假设均值 (bit)"],
              rows_mi, col_widths=[0.8, 1.6, 1.6], font_size=12, header_size=11.5,
              highlight_rows={3: TEAL_BG}, row_height=0.58)

    add_card(s, 6.1, 4.85, 6.68, 1.95, title="为什么用“底图块置换”？", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 6.28, 5.35, 6.35, 1.4, [
        f"同底图 30 个试次高度相关，逐行打乱标签会破坏聚类、伪造过窄零假设",
        f"N=4 时观察值是零假设均值的 {fnum(sw['class']['mean'][3] / sw['class']['null_mean'][3], 1)} 倍；clean 零假设均值约 1e-4 bit",
    ], size=12.3, space_after_pt=6)

    # ---- Slide 15: ACE noise augmentation curve (member 3 E3 begins) ----
    s = ctx.add_slide(
        "关键转折：同架构经噪声训练后实现强抗噪",
        "扩展 E3 训练分布  ·  NOISE AUGMENTATION",
        "数据：noise_aug_results.json  |  同底图同噪声配对；非匹配训练对照；增强模型用预指定第 160 轮权重",
        "【口头讲稿】前面看到基线模型在 σ=0.1 只剩 20%，一个自然疑问是：ResNet-20 就这么小，是不是架构本身不行？"
        "我们做了一个存在性对照：同架构 ResNet-20 从零开始训练，训练时给每个样本随机加一档噪声（从不加噪到 0.2 五个档均匀抽，含 20% 干净图），只用训练集 45,000 张拟合，测试集从不参与训练也不参与挑权重——统一用第 160 轮最终权重。它不是与预训练基线只差噪声开关的匹配消融，所以要分开回答‘架构能否做到’和‘增益是否全由噪声造成’。"
        "全测试集干净准确率从 92.1% 降到 90.55%，代价 1.57 个百分点；但 σ=0.05 从 59% 升到 89%，σ=0.1 从 20.3% 升到 86.4%，提升 66.1 个百分点，置信区间在 64 到 68 个点。这足以说明同架构具备强抗噪能力；由于训练配方和权重来源不同，不能把全部提升都单独归因于噪声增强。",
        speaker="成员 3", duration_sec=65, kind="必讲",
    )
    sig_keys_na = [f"{x:g}" for x in na["layer_probes_clean_fixed"]["sigmas"]]
    add_text(s, 0.6, 1.22, 7.5, 0.34, "10 类准确率对比：基线干净训练 vs 从零噪声增强训练", size=13, bold=True, color=DARK)
    add_line_chart(s, 0.55, 1.6, 7.55, 5.2, sig_keys_na,
                   [("基线（干净训练）", [na["per_sigma"][k]["acc10_base"] for k in sig_keys_na], PERSIMMON, False),
                    ("噪声增强模型", [na["per_sigma"][k]["acc10_aug"] for k in sig_keys_na], TEAL, False)],
                   y_min=0, y_max=1.02, y_num_fmt="0%", legend_size=11.5)

    add_metric_box(s, 8.35, 1.28, 4.43, 1.62,
                   f"{fnum(na['clean_accuracy']['full_cifar10_test_baseline']*100, 2)}% → {fnum(na['clean_accuracy']['full_cifar10_test_noise_aug']*100, 2)}%",
                   "干净测试准确率（仅损失 1.57 pp）",
                   accent=SLATE, bg=BG_LIGHT)
    add_metric_box(s, 8.35, 3.08, 4.43, 1.85,
                   fspp(na["per_sigma"]["0.1"]["diff_aug_minus_base_ci95"][0]) + " pp",
                   "σ=0.1 时增强 − 基线（百分点）",
                   accent=TEAL, bg=TEAL_BG,
                   sub_text="95% CI " + fci([na["per_sigma"]["0.1"]["diff_aug_minus_base_ci95"][1], na["per_sigma"]["0.1"]["diff_aug_minus_base_ci95"][2]], 2) + " pp")
    add_card(s, 8.35, 5.12, 4.43, 1.68, title="训练纪律", accent=TEAL, fill=BG_LIGHT)
    add_text(s, 8.52, 5.6, 4.1, 1.1, "训练噪声档位 {0, 0.02, 0.05, 0.1, 0.2} 逐样本均匀抽取\n只用训练集拟合；不挑 best epoch，固定第 160 轮", size=12, color=DARK)

    # ---- Slide 16: Representation geometry stabilization ----
    cf, rf = na["layer_probes_clean_fixed"], na["layer_probes_noise_refit"]
    s = ctx.add_slide(
        "不只是 fc 权重改了：增强模型的内部表征本身抗噪",
        "扩展 E3 训练分布  ·  REPRESENTATION GEOMETRY",
        "数据：noise_aug_results.json  |  两模型干净固定探针均在同一批 1,400 张 clean_train 底图上拟合后冻结",
        "【口头讲稿】准确率上去之后，我们还追问了一步：是不是增强模型只是把最后一层 fc 权重学会了适应噪声，而内部特征还是一团乱？"
        "检验方法很干净：在两个模型各自的干净前向激活上，用完全同一批 1400 张干净图拟合线性探针，然后冻结权重去测带噪试次。看左边前两根柱子，基线模型的干净固定探针在 σ=0.1 只有 18.5%，必须重拟合才能到 46%。再看右边两根深青柱：增强模型的干净固定探针在没有任何带噪训练的情况下就达到 84.5%，而且跟它自己的重拟合探针 85.6% 几乎一样！layer3 也是 82.3% 对 81.9%。"
        "这说明在这个训练实例中，差异不只来自最后的 fc，内部表征几何本身也更稳定：同类样本在噪声下仍然聚在干净学到的线性边界内侧，与信号方向和噪声主方向解耦的解释一致。不过它不是匹配训练消融，训练配方的其他差异也可能有贡献。",
        speaker="成员 3", duration_sec=60, kind="必讲",
    )
    cats_g = ["干净固定探针", "重拟合探针 (CV)"]
    base_bars = [cf["base"]["pool"][4], rf["base"]["pool"][4]]
    aug_bars = [cf["aug"]["pool"][4], rf["aug"]["pool"][4]]
    add_text(s, 0.6, 1.22, 7.5, 0.34, "σ=0.1 时 pool 特征线性探针准确率：干净固定 vs 重拟合", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.62, 7.4, 5.15, cats_g,
                  [("基线模型", base_bars, SLATE),
                   ("噪声增强模型", aug_bars, TEAL)],
                  y_min=0, y_max=1.05, y_num_fmt="0%", label_fmt="0.0%", label_size=12, legend_size=11.5)

    add_card(s, 8.25, 1.28, 4.53, 2.7, title="对比 layer3 与 pool（σ=0.1）", accent=TEAL, fill=BG_LIGHT)
    add_table(s, 8.42, 1.85, 4.2, 1.95,
              ["探针", "干净固定", "重拟合"],
              [["基线 pool", fpct(cf["base"]["pool"][4], 1), fpct(rf["base"]["pool"][4], 1)],
               ["增强 pool", fpct(cf["aug"]["pool"][4], 1), fpct(rf["aug"]["pool"][4], 1)],
               ["增强 layer3", fpct(cf["aug"]["layer3"][4], 1), fpct(rf["aug"]["layer3"][4], 1)]],
              col_widths=[1.3, 1.2, 1.1], font_size=11, header_size=10.5, row_height=0.48)

    add_card(s, 8.25, 4.2, 4.53, 2.6, title="机制含义", accent=TEAL, fill=TEAL_BG)
    add_bullets(s, 8.42, 4.75, 4.2, 1.95, [
        f"增强模型 pool 干净固定与重拟合仅差 {abs(100 * (cf['aug']['pool'][4] - rf['aug']['pool'][4])):.2f} pp",
        "类条件均值方向与噪声方差主轴解耦，类簇不再跨干净边界",
    ], size=12.3, space_after_pt=7)

    # ---- Slide 17: External robustness M10-A/B and limitations (member 3 end) ----
    rp = rob["rob_pool_gaussian"]["pool"]["0.1"]
    up = rob["uniform_noise"]["pool"]["0.1"]
    mp = rob["main_gaussian_reference"]["pool"]["0.1"]
    s = ctx.add_slide(
        "外部效度：结论对新底图与非高斯噪声稳健，同时看清边界",
        "扩展 E3 稳健性  ·  ROBUSTNESS",
        "数据：robustness_results.json  |  pool 特征，σ=0.1；差值为重拟合 LR − 网络（配对百分点）",
        "【口头讲稿】怕结论只在特定 1500 张底图或高斯噪声下成立，我们又换了两个条件做外部效度检查：一是换一批全新的 1500 张底图池，二是把像素噪声从正态换成同样标准差的均匀分布噪声。结果三个条件几乎一模一样：重拟合相对网络都提升约 25 到 26 个百分点，置信区间高度重叠。"
        "当然我们项目的边界也很清楚：主要解码结论都是针对线性读出家族的；像素噪声本身是分布外人工扰动；卷积层只抽样了 512 个空间单元；内部掩码是在没做 dropout 训练的模型上测试时注入的。这些局限我们在最后一页也会收拢。",
        speaker="成员 3", duration_sec=45, kind="可伸缩页",
    )
    rows_rb = []
    for lab, d in [("高斯 · 主底图池", mp), ("高斯 · 独立新底图池", rp), ("均匀噪声 · 主底图池", up)]:
        ci_v = d.get("refit_minus_net_ci95", d.get("refit_minus_net"))
        assert len(ci_v) == 3
        rows_rb.append([lab, fpct(d["net"], 1), fpct(d["clean_fixed"], 1), fpct(d["noise_refit"], 1), fci([ci_v[1], ci_v[2]], 2)])
    add_table(s, 0.55, 1.32, 7.7, 2.85,
              ["评估条件 (pool, σ=0.1)", "网络", "干净固定", "重拟合", "重拟合−网络 95% CI (pp)"],
              rows_rb, col_widths=[1.8, 0.8, 1.0, 0.9, 1.7], font_size=11.5, header_size=10.5,
              highlight_rows={1: TEAL_BG}, row_height=0.6)
    add_card(s, 0.55, 4.45, 7.7, 2.35, title="稳健性结论", accent=TEAL, fill=BG_LIGHT)
    ms_rb = [mp["refit_minus_net"][0], rp["refit_minus_net_ci95"][0], up["refit_minus_net_ci95"][0]]
    add_text(s, 0.75, 5.0, 7.3, 1.65,
             f"三种条件下重拟合−网络的配对均值提升稳定在 {100*min(ms_rb):.2f}～{100*max(ms_rb):.2f} pp 之间：换一批底图或把高斯噪声换成均匀分布，都不改变“读出失配 + 表征退化并存”的核心判断。",
             size=13.5, color=DARK)

    add_card(s, 8.5, 1.28, 4.28, 5.52, title="本部分结论的边界", accent=PERSIMMON, fill=PERSIMMON_BG)
    add_bullets(s, 8.68, 1.86, 3.95, 4.85, [
        "“可恢复多少”针对线性 LogReg 读出家族，不排除非线性读出能恢复更多",
        "独立像素噪声破坏自然图像空间相关性，不等同于生态视觉噪声",
        "噪声增强缺少同流程、同初始化的干净对照；只测一种超参与第 160 轮终点",
        "基线模型无原生 Dropout，内部掩码均为测试时单层注入",
    ], size=12.5, space_after_pt=9)

    # ---- Slide 18: RQ4 SC/NC and spatial structure (member 4 begins) ----
    scn = nz["sc_nc"]
    s = ctx.add_slide(
        "RQ4 噪声相关：调谐越相似，试次涨落越同向，且不只是因为距离近",
        "RQ4 噪声相关  ·  SC & NC",
        "数据：noise_results.json  |  σ=0.1；NC 仅在同底图两单元试次 SD>1e-8 的有效底图上相关再平均",
        "【口头讲稿】下面进入噪声相关，由我来接力。先定义清楚：信号相关 SC 是 10 个类均值向量的相关，反映调谐像不像；噪声相关 NC 必须先减掉同一底图的试次均值，再算试次涨落之间的相关，不能直接把刺激共变混进去。"
        "结果：平均绝对 NC 和 SC–NC 相关都沿深度增强，到 pool 层 SC 与 NC 的相关达到 0.80。左下小表看空间结构：layer3 同一空间位置的单元平均绝对 NC 最高 0.184，距离越远衰减越快。但关键是，用线性回归把切比雪夫空间距离控制掉之后，layer3 的 SC–NC 偏相关还有 0.513，基本没掉。说明调谐相似单元共享噪声不纯粹是物理位置近，还跟它们共享通道权重和下游汇聚结构有关。",
        speaker="成员 4", duration_sec=55, kind="必讲",
    )
    add_text(s, 0.6, 1.22, 5.3, 0.34, "SC 与带符号 NC 的相关 corr(SC, NC)", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.6, 5.25, 5.2, ["layer2", "layer3", "pool"],
                  [("corr(SC, NC)（全部有效对）", [scn["layer2"]["corr_sc_nc_all_valid"], scn["layer3"]["corr_sc_nc_all_valid"], scn["pool"]["corr_sc_nc_all_valid"]], TEAL)],
                  y_min=0, y_max=1.0, y_num_fmt="0.0", label_fmt="0.000", label_size=11, legend=False, overlap=0)

    rows_sp = []
    bin_labs_clean = ["同一位置 d=0", "距离 d=1", "距离 d=2–3", "距离 d≥4"]
    assert len(scn["layer3"]["spatial_bins"]) == len(bin_labs_clean)
    for bi, binfo in enumerate(scn["layer3"]["spatial_bins"]):
        rows_sp.append([bin_labs_clean[bi], fnum(binfo["mean_abs_nc"], 3)])
    add_table(s, 6.15, 1.65, 3.25, 3.2,
              ["layer3 距离分组", "平均绝对 NC"],
              rows_sp, col_widths=[1.5, 1.3], font_size=11.5, header_size=11, row_height=0.62)

    add_metric_box(s, 9.65, 1.65, 3.13, 1.7, fnum(scn["layer3"]["partial_corr_sc_nc_given_dhw"], 3),
                   "layer3 控制空间距离后\ncorr(SC, NC) 偏相关", accent=TEAL, bg=TEAL_BG,
                   sub_text=f"未控制时为 {fnum(scn['layer3']['corr_sc_nc_all_valid'], 3)}")
    add_card(s, 6.15, 5.05, 6.63, 1.75, title="空间局部耦合 vs 功能调谐耦合", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 6.32, 5.55, 6.3, 1.2, "空间距离越近 NC 越强；但固定距离组内 corr(SC, NC) 仍全部为正，说明功能调谐与共享权重共同塑造噪声结构。",
             size=12.5, color=DARK)

    # ---- Slide 19: Shuffle sign switch ----
    sh = nz["shuffle_cv"]["layers"]
    s = ctx.add_slide(
        "核心发现：trial-shuffle 去相关的效应随群体规模 N 变号",
        "RQ4 噪声相关  ·  TRIAL SHUFFLE",
        "数据：noise_results.json  |  ΔA = 打乱−原始 CV LogReg acc；3 折 GroupKFold；区间先跨 6 抽样×2 打乱再按底图配对",
        "【口头讲稿】把噪声相关打乱掉之后，解码会更好还是更差？神经科学里答案不固定。我们的 trial-shuffle 保持每个单元在该底图上的均值、方差完全不变，只独立打乱试次顺序、抹掉跨单元同步涨落；而且原始和打乱数据各自训练测试解码器，保证比的是编码分布本身。"
        "结果是一条漂亮的转换曲线。在 pool 层，小群体 N=4、8 时，打乱反而显著降低正确率 1.1 和 1.8 个百分点，置信区间都在 0 以下；从 N=16 开始转正，到 N=64 时打乱让正确率提高 5.15 个百分点，区间在 4.3 到 6.0。layer3 也是同方向但弱一些。"
        "这就是课件第 66、67 页两种状态在同一个网络里出现，并且随群体规模 N 发生转换。同时注意灰色参照：真正决定高低的主力仍是噪声总方差，5 个点是在高噪基础上的边际改善。",
        speaker="成员 4", duration_sec=65, kind="必讲",
    )
    Ns = [str(x) for x in sh["pool"]["N"]]
    d_pool = [100.0 * x for x in sh["pool"]["delta_shuf_minus_orig"]]
    d_l3 = [100.0 * x for x in sh["layer3"]["delta_shuf_minus_orig"]]
    zeros = [0.0 for _ in Ns]
    add_text(s, 0.6, 1.22, 7.6, 0.34, "打乱 − 原始 CV 10 类准确率差值（单位：百分点）", size=13, bold=True, color=DARK)
    add_line_chart(s, 0.55, 1.6, 7.55, 5.2, Ns,
                   [("pool（GAP 特征）", d_pool, TEAL, False),
                    ("layer3", d_l3, SLATE, True),
                    ("零差异参照 (Δ=0)", zeros, GRAY, True, False)],
                   y_min=-3, y_max=7, y_num_fmt="0", legend_size=11)

    p64_ci = sh["pool"]["delta_ci95"][4]
    p8_ci = sh["pool"]["delta_ci95"][1]
    add_metric_box(s, 8.35, 1.28, 4.43, 1.85,
                   fspp(sh["pool"]["delta_shuf_minus_orig"][1]) + " pp",
                   "pool N=8 去相关差值（显著 < 0）",
                   accent=PERSIMMON, bg=PERSIMMON_BG,
                   sub_text=f"95% CI [{100*p8_ci[0]:.2f}, {100*p8_ci[1]:.2f}] pp")
    add_metric_box(s, 8.35, 3.32, 4.43, 1.85,
                   fspp(sh["pool"]["delta_shuf_minus_orig"][4]) + " pp",
                   "pool N=64 去相关差值（显著 > 0）",
                   accent=TEAL, bg=TEAL_BG,
                   sub_text=f"95% CI [{100*p64_ci[0]:.2f}, {100*p64_ci[1]:.2f}] pp")
    add_card(s, 8.35, 5.35, 4.43, 1.45, title="读图提醒", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.5, 5.78, 4.15, 0.95, "改变的是试次协方差，不改变任何单神经元的均值与方差。", size=12, color=DARK)

    # ---- Slide 20: Native oval geometry for Bad/Good noise ----
    s = ctx.add_slide(
        "几何解释：噪声椭圆相对判别边界的朝向决定好坏",
        "RQ4 噪声相关  ·  NOISE GEOMETRY",
        "图示参照：课件 L4 p66 “Bad noise” 与 p67 “Good noise” 原图核对重绘（全部为 PowerPoint 原生可编辑椭圆与连线）",
        "【口头讲稿】为什么打乱去相关有时帮倒忙、有时帮大忙？用线性判别式一眼就能看明白：对一个线性读出 w，logit margin 的噪声方差是 w 转置乘噪声协方差再乘 w。打乱只把协方差矩阵的非对角项清零，所以打乱后方差怎么变，取决于 w 和噪声协方差的耦合方向。"
        "把这句话画成二维椭圆（这一页全是原生椭圆和线条，可以直接拖动改角度）：右边是课件的 Bad noise，两个类中心横向排开，判别边界是竖线，噪声椭圆长轴横着沿两类连线方向拉长——坏噪声把点往判别边界对面推；打乱成圆以后，跨边界的重叠减少，准确率上升，对应我们的 N=64。"
        "左边是 Good noise，噪声椭圆竖着拉长、和判别边界平行，虽然两个坐标相关很强，但主要是在边界旁边滑动、不容易跨过去；一旦打乱变圆，横向扩散反而变大、跨边界重叠增加，准确率下降，对应我们的 N=4 和 N=8。",
        speaker="成员 4", duration_sec=65, kind="必讲",
    )

    import math as _math
    # Exact marginal-variance-preserving decorrelation geometry for Gaussian contours:
    # Original ellipse semi-axes a, b rotated by +/-45 deg have marginal variance (a^2+b^2)/2 along x and y;
    # decorrelation (trial-shuffle) gives axis-aligned circle of radius r = sqrt((a^2+b^2)/2), same marginal variance.
    a_h, b_h = 0.725, 0.25
    r_shuf = _math.sqrt((a_h ** 2 + b_h ** 2) / 2.0)
    off = 0.38  # mean offsets along screen (dx=+off, dy=-off): boundary normal distance = sqrt(2)*off = 0.5374 in

    def draw_panel(x0, title_txt, bad_noise, accent, note_txt):
        add_card(s, x0, 1.24, 5.98, 4.65, title=title_txt, accent=accent, fill=BG_LIGHT)
        add_text(s, x0 + 0.18, 1.74, 5.6, 0.3,
                 "柿色 = 类 s₁ 位置与轮廓    深青 = 类 s₂ 位置与轮廓    黑线 = 判别边界",
                 size=10.5, color=GRAY, align=PP_ALIGN.CENTER)
        for tag_idx, tag in enumerate(["Original（原始相关）", "Shuffle（试次打乱后）"]):
            cx = x0 + 1.5 + tag_idx * 2.88
            cy = 3.4
            add_rect(s, cx - 1.25, cy - 1.0, 2.5, 2.0, fill=WHITE)
            # Discriminant boundary line through center along screen direction (+1, +1) (perpendicular to s1->s2)
            add_line(s, cx - 0.86, cy - 0.86, cx + 0.86, cy + 0.86, color=DARK, width_pt=1.8)
            # Class mean centers at (cx-off, cy+off) and (cx+off, cy-off)
            m1 = (cx - off, cy + off)
            m2 = (cx + off, cy - off)
            for mcx, mcy, mcol in [(m1[0], m1[1], PERSIMMON), (m2[0], m2[1], TEAL)]:
                if tag_idx == 0:
                    # w=2*a_h=1.45, h=2*b_h=0.50 rotated along normal (315 deg, up-right) or tangent (45 deg, down-right)
                    rot = 315.0 if bad_noise else 45.0
                    add_oval(s, mcx - a_h, mcy - b_h, 2.0 * a_h, 2.0 * b_h,
                             fill=None, line=mcol, line_pt=2.0, rotation=rot)
                else:
                    # Axis-aligned circle preserving marginal variance r_shuf = sqrt((a^2+b^2)/2)
                    add_oval(s, mcx - r_shuf, mcy - r_shuf, 2.0 * r_shuf, 2.0 * r_shuf,
                             fill=None, line=mcol, line_pt=1.8, rotation=0.0)
                add_oval(s, mcx - 0.065, mcy - 0.065, 0.13, 0.13, fill=mcol)
            add_text(s, cx - 1.22, cy + 1.06, 2.44, 0.34, tag, size=11.5, bold=True, color=accent, align=PP_ALIGN.CENTER)
        add_arrow(s, x0 + 2.79, 3.4, x0 + 3.11, 3.4, color=GRAY, width_pt=2.0)
        add_text(s, x0 + 0.25, 4.98, 5.5, 0.82, note_txt, size=12.5, bold=True, color=accent,
                 align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    draw_panel(0.55, "Good noise（L4 p67）→ 对应本网络小 N", False, SLATE,
               "打乱后跨边界重叠增加 → ΔA < 0\n对应 pool N=4,8（显著下降）")
    draw_panel(6.8, "Bad noise（L4 p66）→ 对应本网络大 N", True, TEAL,
               "打乱后跨边界重叠减少 → ΔA > 0\n对应 pool N=32,64（显著提升）")

    add_card(s, 0.55, 6.02, 12.23, 0.88, accent=TEAL, fill=TEAL_BG)
    add_text(s, 0.75, 6.1, 11.8, 0.72,
             "ΔVar(margin) = − wᵀ(Σ−D)w ｜ 图示保持各轴边缘方差不变（r=√((a²+b²)/2)），仅去相关：w 沿 s₁→s₂ 方向",
             size=14, bold=True, color=TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ---- Slide 21: Correlation sweep E1 ----
    cs = D["cs"]
    cp = cs["layers"]["pool"]
    s = ctx.add_slide(
        "受控插值：二阶协方差几何足以解释大群体的解码损失",
        "扩展 E1 相关强度  ·  COVARIANCE SWEEP",
        "数据：corr_sweep_results.json  |  Σ(ρ)=(1−ρ)D+ρΣ_real；模拟与真实共享折划分与单元抽样；C=0.1，3 折",
        "【口头讲稿】为了把相关强度当成旋钮拧一拧，我们在每个底图自己的试次均值上加模拟高斯噪声，噪声协方差在纯对角 D 和真实经验协方差 Σ_real 之间按比例 ρ 插值。所有 ρ 共用同一批底层随机数，避免蒙特卡洛抽样差异。"
        "图里 5 条青色系线从浅到深对应 ρ 从 0 到 1：可以看到在 pool 大群体上，随着相关比重增加，解码曲线平滑下移。最有说服力的是锚点：真实经验协方差模拟（ρ=1）几乎精确压在真实数据锚点上，layer3 在 N=64 时模拟 41.0% 对真实 41.1%，pool 模拟 47.5% 对真实 46.2%。这说明决定线性解码损失的二阶协方差几何已经解释了绝大部分效应，高阶非高斯细节对线性探针影响很小。",
        speaker="成员 4", duration_sec=45, kind="可伸缩页",
    )
    Ns_cs = [str(x) for x in cp["N"]]
    add_line_chart(s, 0.55, 1.32, 8.0, 5.45, Ns_cs,
                   [("模拟 ρ=0（纯独立）", cp["rho_cv_acc"]["0"]["mean"], TEAL_SOFT, True),
                    ("模拟 ρ=0.5", cp["rho_cv_acc"]["0.5"]["mean"], TEAL_MID, False),
                    ("模拟 ρ=1（完整经验协方差）", cp["rho_cv_acc"]["1"]["mean"], TEAL, True),
                    ("真实数据锚点", cp["real_anchor"]["mean"], PERSIMMON, True),
                    ("真实 trial-shuffle 锚点", cp["shuf_anchor"]["mean"], SLATE, True)],
                   y_min=0.2, y_max=0.6, y_num_fmt="0%", legend_size=10.5)

    add_card(s, 8.8, 1.32, 3.98, 5.42, title="两个关键吻合（pool, N=64）", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 8.96, 1.95, 3.68, 4.6, [
        [("真实 vs ρ=1：", {"bold": True}), (f"{fpct(cp['real_anchor']['mean'][4], 1)} vs {fpct(cp['rho_cv_acc']['1']['mean'][4], 1)}，差 {100*abs(cp['rho_cv_acc']['1']['mean'][4]-cp['real_anchor']['mean'][4]):.2f} pp", {})],
        [("去相关锚点最高：", {"bold": True}), (f"真实打乱锚点 {fpct(cp['shuf_anchor']['mean'][4], 1)} 高于真实锚点", {})],
        [("ρ=0 模拟 / 打乱锚点：", {"bold": True}), (f"{fpct(cp['rho_cv_acc']['0']['mean'][4], 1)} / {fpct(cp['shuf_anchor']['mean'][4], 1)}", {})],
    ], size=12.5, space_after_pt=11)

    # ---- Slide 22: Internal masks vs pixel noise ----
    ino = D["ino"]
    s = ctx.add_slide(
        "变异性来源决定相关结构：掩码失活 ≠ 外部共享像素噪声",
        "扩展 E1 变异性来源  ·  INTERNAL MASKS",
        "数据：internal_noise_results.json  |  layer3 注入逆缩放掩码（p=0.3，预设网格中与像素噪声 CV² 最接近的匹配组）",
        "【口头讲稿】那像素噪声产生的强跨通道相关，换个内部随机失活也能得到吗？我们在 layer3 输出端注入两种 dropout 式掩码：逐元素独立随机置零，或者整个通道共享一个掩码，都保持期望激活不变，并且确保掩码真的传到了 pool 和 logits。"
        "结果非常清晰：逐元素独立掩码几乎不产生跨单元 NC（0.005），因为它让每个单元各乘各的独立随机数，属于私有噪声，去相关收益也接近 0。通道共享掩码让同一通道的位置共享同一个随机数，所以在 layer3 内部 NC 达到 0.047，去相关收益也是显著正的（N=64 时 +1.25 个百分点）；但一旦经过 GAP 空间平均，跨不同通道的掩码又互相独立，到了 pool 层 NC 掉到 0.004，去相关收益也归零。"
        "反过来外部像素噪声因为被不同通道的感受野共同读取，相关性一路传到 pool（0.214）并保持 +5.18 的去相关收益。这就把‘噪声来源如何塑造相关几何’讲通了。",
        speaker="成员 4", duration_sec=55, kind="必讲",
    )
    ncc = ino["nc_compare"]
    shc = ino["shuffle_cv_compare"]["layers"]
    rows_in = []
    for tag, lab, pstr in [("pixel", "输入像素噪声 σ=0.1", "—"), ("elem", "内部逐元素掩码", "p=0.3"), ("channel", "内部通道共享掩码", "p=0.3")]:
        rows_in.append([
            lab, fnum(ncc["layer3"][tag]["mean_abs_nc"], 4),
            fnum(ncc["pool"][tag]["mean_abs_nc"], 4),
            f"{fspp(shc['layer3'][tag]['delta_acc'][3])} / {fspp(shc['pool'][tag]['delta_acc'][3])}",
        ])
    add_table(s, 0.55, 1.3, 12.23, 2.55,
              ["变异性来源", "layer3 平均绝对 NC", "pool 平均绝对 NC", "N=64 shuffle Δ：layer3 / pool (pp)"],
              rows_in, col_widths=[1.6, 1.1, 1.1, 1.5], font_size=12, header_size=11.5,
              highlight_rows={0: TEAL_BG, 2: BG_ALT}, row_height=0.6)

    add_card(s, 0.55, 4.08, 3.92, 2.72, title="① 逐元素掩码", accent=SLATE, fill=BG_LIGHT)
    add_bullets(s, 0.72, 4.6, 3.6, 2.1, [
        "跨单元掩码独立 → 几乎无跨通道 NC",
        "主要是单元私有噪声",
        f"shuffle Δ ≈ 0（layer3 {fspp(shc['layer3']['elem']['delta_acc'][3])} pp）",
    ], size=12.2, space_after_pt=7)
    add_card(s, 4.71, 4.08, 3.92, 2.72, title="② 通道共享掩码", accent=PERSIMMON, fill=PERSIMMON_BG)
    add_bullets(s, 4.88, 4.6, 3.6, 2.1, [
        "同通道共享掩码 → layer3 内强 NC",
        "GAP 后跨通道独立 → pool NC 消失",
        f"Δ 在 layer3 显著（{fspp(shc['layer3']['channel']['delta_acc'][3])} pp），pool ≈0",
    ], size=12.2, space_after_pt=7)
    add_card(s, 8.87, 4.08, 3.92, 2.72, title="③ 外部像素噪声", accent=TEAL, fill=TEAL_BG)
    add_bullets(s, 9.04, 4.6, 3.6, 2.1, [
        "共享感受野像素跨通道耦合噪声",
        "相关结构穿过非线性与 GAP 保留到 pool",
        f"pool 去相关收益最大（{fspp(shc['pool']['pixel']['delta_acc'][3])} pp）",
    ], size=12.2, space_after_pt=7)
