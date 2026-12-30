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
    matched = D["matched"]
    rob = D["rob"]
    nz = D["noise"]

    # ---- Slide 13: Template decoders and Poisson -f term ----
    s = ctx.add_slide(
        "模板解码  ｜  低噪声时接近网络，高噪声时正确率下降",
        "RQ3 群体解码  ·  TEMPLATE MLE",
        "数据：decoding_results.json  |  模板 f_i(s) 只在 clean_train（与带噪底图零重叠）估计",
        "【口头讲稿】除了判别式的 LogReg，我们也试了课件 L4 第 43–45 页基于调谐模板的最大似然解码。在 σ=0.01 低噪时，完整泊松 MLE 达到 91.45%，跟网络 logits 的 91.15% 基本持平——说明低噪下单试次模板匹配已经足够强。"
        "到了 σ=0.1 外推噪声，所有基于干净模板的解码器一起掉到 20% 左右。这一页也顺带把泊松公式里的 −f 项讲清楚：课件第 45 页末行只写了 Σ r_i ln f_i，省略了随候选类别变化的 −Σ f_i 项；我们两种都算了。低噪下含 −f 的完整形式更好（91.5% 对 90.2%）；高噪下两种模板正确率都下降，仍高于十分类随机水平。",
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
             f"低噪泊松 MLE 与网络正确率接近\n高噪固定泊松/高斯跌至 {fpct(min(pool_a['0.1']['acc'][k] for k in ('poisson_mle_full', 'poisson_no_f_term', 'gauss_clean_mle')), 1)}–{fpct(max(pool_a['0.1']['acc'][k] for k in ('poisson_mle_full', 'poisson_no_f_term', 'gauss_clean_mle')), 1)}\n重拟合高斯另列：{fpct(pool_a['0.1']['acc']['gauss_refit_cv_mle'], 1)}",
             size=12, color=DARK)

    # ---- Slide 14: Mutual information ----
    sw = info["small_word"]["layers"]["pool"]["class"]
    perm = info["permutation"]
    s = ctx.add_slide(
        "互信息  ｜  四个单元的响应中也能检测到类别信息",
        "RQ3 信息论  ·  MUTUAL INFORMATION",
        f"数据来自 info_results.json  |  未截断 Miller–Madow 估计  |  {perm['n_tests']} 项汇总检验统一做 Bonferroni 校正",
        "【口头讲稿】互信息衡量单元响应能提供多少类别信息。左图给出每层活跃单元的中位数。零值比例至少为 20% 时，我们把零单独分箱，并保留偏差校正后的负估计。"
        "右表把每个单元的响应按中位数分成高低两种状态。每个规模固定 30 组单元，每次置换后都重新计算这 30 组的平均互信息。"
        f"每张底图的 30 个试次共用一个类别标签，整组交换标签 {perm['n_perm']} 次。"
        f"以 pool 的四单元组合为例，均值为 {fnum(sw['mean'][3], 4)} bit，块置换均值为 {fnum(sw['null_mean'][3], 4)} bit。"
        f"单侧经验 p 为 {fnum(sw['p_empirical'][3], 3)}，多重比较校正后为 {fnum(sw['p_bonferroni'][3], 3)}。"
        "这项检验针对抽样组合的均值，不能据此断定每个单元都显著，也没有检验层间差异。",
        speaker="成员 3", duration_sec=55, kind="必讲",
    )
    layers_m = ["layer3", "pool"]
    mi_c = [info["per_unit"]["clean"][l]["mi_median"] for l in layers_m]
    mi_n = [info["per_unit"]["noisy_s01"][l]["mi_median"] for l in layers_m]
    add_text(s, 0.6, 1.22, 5.2, 0.34, "各层单元的类别互信息中位数（bit）", size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.62, 5.2, 5.15, ["layer3", "pool"],
                  [("干净前向", mi_c, TEAL), ("σ=0.1 带噪试次", mi_n, PERSIMMON)],
                  y_min=0, y_max=0.62, y_num_fmt="0.0", label_fmt="0.000", label_size=10)

    rows_mi = []
    for i, N in enumerate(sw["N"]):
        rows_mi.append([str(N), fnum(sw["mean"][i], 4), fnum(sw["null_mean"][i], 4),
                        fnum(sw["p_empirical"][i], 3), fnum(sw["p_bonferroni"][i], 3)])
    add_text(s, 6.1, 1.22, 6.6, 0.34, "pool 层二值响应组合的类别互信息（σ=0.1）", size=13, bold=True, color=DARK)
    add_table(s, 6.1, 1.65, 6.68, 2.95,
              ["单元数", "实测均值 (bit)", "置换均值 (bit)", "经验 p", "校正 p"],
              rows_mi, col_widths=[0.9, 1.5, 1.5, 1.0, 1.0], font_size=12, header_size=11.5,
              highlight_rows={3: TEAL_BG}, row_height=0.58)

    add_card(s, 6.1, 4.85, 6.68, 1.95, title="如何保留同一张图内的试次相关性？", accent=TEAL, fill=BG_LIGHT)
    add_bullets(s, 6.28, 5.35, 6.35, 1.4, [
        f"同一底图的 30 个试次一起交换类别标签，共置换 {perm['n_perm']} 次。",
        f"每次都对同样的 {info['small_word']['n_draws']} 组单元取平均，再与实测均值比较。",
    ], size=12.3, space_after_pt=6)

    # ---- Slide 15: paired training, same images and noise in both arms ----
    by_sigma = matched["by_sigma"]
    primary = by_sigma["0.1"]
    gain = primary["gain"]
    full = matched["full_clean_test"]
    s = ctx.add_slide(
        f"三次配对训练  ｜  σ=0.1 时增强组平均高出 {fnum(gain['mean']*100, 2)} 个百分点",
        "扩展 E3 训练分布  ·  MATCHED TRAINING",
        "数据来自 matched_seed_summary.json  |  每档共用 1,500 张底图，带噪时每图重复 30 次  |  pp 表示百分点",
        "【口头讲稿】我们换了三个训练种子。每次都把同一套初始权重复制给两个模型，"
        "两组共同使用每一批裁剪和翻转后的图像。增强组在标准化前按样本抽取噪声强度，干净组不加噪。两组都在第 160 轮结束。"
        f"六个模型接收相同的测试输入。σ=0.1 时，干净组的平均正确率为 {fpct(primary['clean'], 2)}，增强组为 {fpct(primary['aug'], 2)}。"
        f"每次先算增强组减干净组的差值，三个差值介于 {fspp(gain['min'])} 和 {fspp(gain['max'])} 个百分点之间，样本标准差为 {100*gain['sd']:.2f} 个百分点。"
        f"曲线的零噪声点用同一批 1,500 张底图。另看全部一万张干净测试图，平均差值为 {fspp(full['gain']['mean'])} 个百分点。"
        "底图配对区间见报告。种子间的标准差描述重复训练的波动，只有三个观测值。",
        speaker="成员 3", duration_sec=65, kind="必讲",
    )
    add_text(s, 0.6, 1.22, 7.6, 0.34, "三个训练种子的平均十分类正确率（按测试噪声 σ 档位排列）", size=13, bold=True, color=DARK)
    add_line_chart(s, 0.55, 1.6, 7.55, 5.2, list(by_sigma),
                   [("干净训练组", [d["clean"] for d in by_sigma.values()], SLATE, False),
                    ("噪声增强组", [d["aug"] for d in by_sigma.values()], TEAL, False)],
                   y_min=0, y_max=1.0, y_num_fmt="0%", legend_size=11.5)
    add_metric_box(s, 8.35, 1.28, 4.43, 1.85,
                   f"{fpct(primary['clean'], 2)} → {fpct(primary['aug'], 2)}",
                   "σ=0.1 平均正确率（干净组 → 增强组）",
                   accent=TEAL, bg=TEAL_BG,
                   sub_text=f"差值范围 {100*gain['min']:.2f} 至 {100*gain['max']:.2f} pp  |  标准差 {100*gain['sd']:.2f} pp")
    add_metric_box(s, 8.35, 3.3, 4.43, 1.6,
                   f"{fpct(full['clean'], 2)} → {fpct(full['aug'], 2)}",
                   f"全部干净图平均差值 {fspp(full['gain']['mean'])} pp", accent=SLATE, bg=BG_LIGHT)
    add_card(s, 8.35, 5.08, 4.43, 1.72, title="每个种子训练一对模型", accent=TEAL, fill=BG_LIGHT)
    add_text(s, 8.52, 5.56, 4.1, 1.1,
             "每对共享初始权重、批次、裁剪与翻转\n只改变训练时是否加噪，均训练 160 轮",
             size=12, color=DARK)

    # ---- Slide 16: paired comparison of fixed and refitted probes ----
    fixed = matched["fixed_probes"]
    probes = matched["probe_comparison"]
    layers = ("layer3", "pool")
    groups = [(k, arm) for k in layers for arm in ("clean", "aug")]
    pool = probes["pool"]["cv"]
    p_sign = pool["sign_test"]["p_two_sided"]
    s = ctx.add_slide(
        "噪声增强后，固定探针与重拟合探针的正确率更接近",
        "扩展 E3 训练分布  ·  LINEAR PROBES",
        "数据来自 matched_seed_summary.json  |  σ=0.1  |  1,500 张测试底图，每图 30 次  |  图表为三个种子的均值",
        "【口头讲稿】这里冻结六个网络，考察干净图像上学到的线性读出能否直接用于带噪图像。"
        "图中每对柱子比较两种读出。固定探针在干净图像上训练，带噪重拟合探针按底图做三折交叉验证。"
        f"以 pool 为例，重拟合减固定的平均差值在干净训练组为 {fspp(pool['clean_gap']['mean'])} 个百分点，"
        f"在增强训练组为 {fspp(pool['aug_gap']['mean'])} 个百分点。"
        "右表先在每次配对中计算两种探针的绝对差距，再用干净组减增强组。"
        "让两种探针共用相同的训练底图、样本数和正则化强度后，仍能看到差距缩小。"
        f"三个训练种子的方向都一致，双侧符号检验 p={p_sign:.2f}。目前不能断言读出等效或跨种子差异显著。",
        speaker="成员 3", duration_sec=60, kind="必讲",
    )
    add_text(s, 0.6, 1.22, 7.5, 0.34, "带噪测试图像上的十分类正确率（按网络训练方式分组）",
             size=13, bold=True, color=DARK)
    add_bar_chart(s, 0.55, 1.62, 7.4, 5.15, ["layer3 干净组", "layer3 增强组", "pool 干净组", "pool 增强组"],
                  [("干净固定探针", [fixed[k][a] for k, a in groups], SLATE),
                   ("带噪重拟合探针（三折）", [probes[k]["cv"][a] for k, a in groups], TEAL)],
                  y_min=0, y_max=1.0, y_num_fmt="0%", label_fmt="0.0%", label_size=11, legend_size=11.5)
    add_card(s, 8.25, 1.28, 4.53, 2.7, title="绝对差距缩小量（百分点）", accent=TEAL, fill=BG_LIGHT)
    add_table(s, 8.42, 1.85, 4.2, 1.48, ["层", "三折重拟合", "相同训练底图"],
              [[k, fspp(probes[k]["cv"]["absolute_reduction"]["mean"]),
                fspp(probes[k]["same_images"]["absolute_reduction"]["mean"])] for k in layers],
              col_widths=[1, 1.4, 1.6], font_size=11, header_size=10.5, row_height=0.48)
    add_text(s, 8.42, 3.42, 4.15, 0.4, "每次配对取干净组绝对差距减增强组绝对差距", size=10, color=DARK)
    add_card(s, 8.25, 4.2, 4.53, 2.6, title="如何解释差距缩小", accent=TEAL, fill=TEAL_BG)
    add_bullets(s, 8.42, 4.75, 4.2, 1.95, [
        "两种探针共用训练底图、样本数和正则化强度后，差距仍缩小。",
        f"三个种子方向一致，双侧符号检验 p={p_sign:.2f}。尚不能确认两种探针等效。",
    ], size=12.3, space_after_pt=7)

    # ---- Slide 17: External robustness M10-A/B and limitations (member 3 end) ----
    rp = rob["rob_pool_gaussian"]["pool"]["0.1"]
    up = rob["uniform_noise"]["pool"]["0.1"]
    mp = rob["main_gaussian_reference"]["pool"]["0.1"]
    s = ctx.add_slide(
        "稳健性  ｜  更换底图或噪声分布后，重拟合优势仍在",
        "扩展 E3 稳健性  ·  ROBUSTNESS",
        "数据：robustness_results.json  |  pool 特征，σ=0.1；差值为重拟合 LR − 网络（配对百分点）",
        "【口头讲稿】我们更换底图池，另一次保持主底图池并改用等标准差的均匀噪声。三个条件下，重拟合探针比网络高约 25 到 26 个百分点。表内区间是各条件内的配对区间。"
        "主池高斯组按底图做 bootstrap，扩展组使用配对 t 区间。各条件下的差值方向一致，尚未检验效应是否等大。",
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
             f"在三种条件下，重拟合探针比网络高 {100*min(ms_rb):.2f} 至 {100*max(ms_rb):.2f} 个百分点。区间对应各条件内的比较，尚未检验条件之间是否等效。",
             size=13.5, color=DARK)

    add_card(s, 8.5, 1.28, 4.28, 5.52, title="本部分结论的边界", accent=PERSIMMON, fill=PERSIMMON_BG)
    add_bullets(s, 8.68, 1.86, 3.95, 4.85, [
        "结果描述本次线性解码表现，其他解码器可能读取更多类别信息",
        "独立像素噪声破坏自然图像空间相关性，不等同于生态视觉噪声",
        "配对训练只用了三个随机种子、一种训练噪声分布和同一套数据划分",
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

    # ---- Slide 19: same shuffled test trials, frozen vs refitted readout ----
    sh = nz["shuffle_cv"]["layers"]
    pool = sh["pool"]
    last = pool["N"].index(64)
    s = ctx.add_slide(
        "试次打乱  ｜  固定读出与重训读出的结果有何不同？",
        "RQ4 噪声相关  ·  TRIAL SHUFFLE",
        f"σ=0.1  |  按底图三折交叉验证  |  C={nz['shuffle_cv']['C']:.1f}，抽样 {nz['shuffle_cv']['n_unit_draws']} 次  |  95% 区间按底图配对计算，差值单位为百分点",
        "【口头讲稿】每张底图内逐单元打乱试次顺序，保留各单元的响应分布。先在原始训练折拟合分类器，固定标准化参数、权重和截距，只打乱测试试次。再在打乱的训练折上重训，仍使用同一份打乱测试数据。"
        f"取 pool 全部 64 个通道，原始正确率为 {fpct(pool['orig_mean'][last], 2)}，固定读出时降到 {fpct(pool['fixed_shuf_mean'][last], 2)}，重训后达到 {fpct(pool['shuf_mean'][last], 2)}。"
        "五个规模下，固定组都低于原始组。重训组在 4 和 8 个单元时仍低于原始组，从 16 个单元起超过原始组。layer3 取 64 个单元时也看到两个方向。区间反映底图差异，未计入更换子集的额外变异。",
        speaker="成员 4", duration_sec=65, kind="必讲",
    )
    add_text(s, 0.6, 1.22, 7.6, 0.34, "pool 十分类正确率随单元数 N 的变化", size=13, bold=True, color=DARK)
    add_line_chart(s, 0.55, 1.6, 7.55, 5.2, pool["N"],
                   [("原始", pool["orig_mean"], SLATE, True),
                    ("打乱后固定读出", pool["fixed_shuf_mean"], PERSIMMON, False),
                    ("打乱后重训读出", pool["shuf_mean"], TEAL, False)],
                   y_min=0.20, y_max=0.55, y_num_fmt="0%", legend_size=11)
    add_metric_box(s, 8.35, 1.28, 4.43, 1.85,
                   fspp(pool["delta_fixed_minus_orig"][last]) + " pp",
                   "N=64  固定组减原始组",
                   accent=PERSIMMON, bg=PERSIMMON_BG,
                   sub_text=f"95% CI {fci(pool['delta_fixed_ci95'][last])} pp")
    add_metric_box(s, 8.35, 3.32, 4.43, 1.85,
                   fspp(pool["delta_shuf_minus_orig"][last]) + " pp",
                   "N=64  重训组减原始组",
                   accent=TEAL, bg=TEAL_BG,
                   sub_text=f"95% CI {fci(pool['delta_ci95'][last])} pp")
    add_card(s, 8.35, 5.35, 4.43, 1.45, title="同一批打乱测试数据（N=64）", accent=SLATE, fill=BG_LIGHT)
    add_text(s, 8.5, 5.78, 4.15, 0.95,
             f"重训组减固定组  {fspp(pool['delta_refit_minus_fixed'][last])} pp\n95% CI {fci(pool['delta_refit_minus_fixed_ci95'][last])} pp",
             size=12, color=DARK)

    # ---- Slide 20: Native oval geometry for Bad/Good noise ----
    s = ctx.add_slide(
        "几何假设  ｜  固定读出时，噪声方向如何影响分数方差",
        "RQ4 噪声相关  ·  NOISE GEOMETRY",
        "图示参照：课件 L4 p66 “Bad noise” 与 p67 “Good noise” 原图核对重绘（全部为 PowerPoint 原生可编辑椭圆与连线）",
        "【口头讲稿】这里固定二分类权重，假设两类的噪声为高斯分布。打乱前后分数方差的期望变化由非对角协方差在该权重方向上的投影决定。"
        "右图中，椭圆沿判别边界的法向拉长，去相关后该方向方差变小。左图中，长轴与判别边界平行，去相关后法向方差变大。"
        "这里展示的是固定判别方向上的方差变化。上一页即使固定解码器，十分类正确率还取决于多条边界，不能据其变化推断投影符号。",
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

    draw_panel(0.55, "Good noise（L4 p67）｜ 长轴平行于边界", False, SLATE,
               "打乱后判别方向方差增大\n示意情形中，两类重叠增加")
    draw_panel(6.8, "Bad noise（L4 p66）｜ 长轴垂直于边界", True, TEAL,
               "打乱后判别方向方差减小\n示意情形中，两类重叠减少")

    add_card(s, 0.55, 6.02, 12.23, 0.88, accent=TEAL, fill=TEAL_BG)
    add_text(s, 0.75, 6.1, 11.8, 0.72,
             "固定 w 时，分数方差的期望变化为 −wᵀ(Σ−D)w  ｜  固定读出的十分类正确率差也无法直接验证投影符号",
             size=14, bold=True, color=TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ---- Slide 21: Correlation sweep E1 ----
    cs = D["cs"]
    cp = cs["layers"]["pool"]
    s = ctx.add_slide(
        "受控插值  ｜  协方差模拟与真实解码表现的比较",
        "扩展 E1 相关强度  ·  COVARIANCE SWEEP",
        "数据：corr_sweep_results.json  |  Σ(ρ)=(1−ρ)D+ρΣ_real；模拟与真实共享折划分与单元抽样；C=0.1，3 折",
        "【口头讲稿】为了把相关强度当成旋钮拧一拧，我们在每个底图自己的试次均值上加模拟高斯噪声，噪声协方差在纯对角 D 和真实经验协方差 Σ_real 之间按比例 ρ 插值。所有 ρ 共用同一批底层随机数，避免蒙特卡洛抽样差异。"
        f"图中列出三个模拟条件和两个真实数据参照。pool 取 64 个通道时，完整扫描中 ρ=0.75 的正确率为 {fpct(cp['rho_cv_acc']['0.75']['mean'][4], 2)}，ρ=1 时回升至 {fpct(cp['rho_cv_acc']['1']['mean'][4], 2)}。模拟接近实测，但尚不能排除其他分布特征的影响。",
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

    add_card(s, 8.8, 1.32, 3.98, 5.42, title="模拟与实测（pool, N=64）", accent=TEAL, fill=BG_LIGHT)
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
        f"layer3 掩码 p=0.3  |  按底图三折交叉验证  |  C={ino['shuffle_cv_compare']['C']:.1f}，抽样 {ino['shuffle_cv_compare']['n_draws']} 次  |  原始组和打乱组分别训练",
        "【口头讲稿】那像素噪声产生的强跨通道相关，换个内部随机失活也能得到吗？我们在 layer3 输出端注入两种 dropout 式掩码：逐元素独立随机置零，或者整个通道共享一个掩码，都保持期望激活不变，并且确保掩码真的传到了 pool 和 logits。"
        "结果非常清晰：逐元素独立掩码几乎不产生跨单元 NC（0.005），因为它让每个单元各乘各的独立随机数，属于私有噪声，去相关收益也接近 0。通道共享掩码让同一通道的位置共享同一个随机数，所以在 layer3 内部 NC 达到 0.047，去相关收益也是显著正的（N=64 时 +1.25 个百分点）；但一旦经过 GAP 空间平均，跨不同通道的掩码又互相独立，到了 pool 层 NC 掉到 0.004，去相关收益也归零。"
        f"在 pool 的全部 64 个通道上，像素噪声组重训后的差值为 {fspp(ino['shuffle_cv_compare']['layers']['pool']['pixel']['delta_acc'][3])} 个百分点。"
        "第 19 页比较读出方式，这里比较噪声来源。两次分析使用不同的正则化参数、抽样次数和打乱种子，结果应在各自的实验内比较。",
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
