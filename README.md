# L4 课程项目：用神经科学编解码方法分析人工神经网络

> Project Idea（课件 L4 末页原文）：*Apply some of the analyses you learned today to an artificial neural network,
> and examine the encoding/decoding/information of its artificial neurons.*

我们在预训练的 CIFAR-10 ResNet-20 中记录隐藏单元的连续激活值，作为神经响应的模拟指标。
每次给同一张原图加入独立的高斯噪声，记录一次响应，再用课件 L4 的方法逐层分析编码、解码和类别信息。

## 目录结构

```
ann-neural-coding/
├── src/
│   ├── extract_activations.py   # 第一步：前向 hook 提取各层激活（clean + noisy trials）
│   ├── analyze_basics.py        # 调谐曲线、稀疏度、Fano factor 与跨噪声档的 CV²
│   ├── analyze_sdt.py           # SDT：ROC / d′ / neurometric vs psychometric
│   ├── analyze_info.py          # 互信息：单单元 + 群体（直接法 + Miller-Madow）
│   ├── analyze_noise.py         # 噪声结构：SC/NC + shuffle 对照 + I vs N
│   ├── analyze_decoding.py      # 群体解码：WTA / Center-of-Mass / MLE 模板匹配
│   └── analyze_corr_sweep.py    # 噪声相关强度 c 扫描 vs 群体信息
├── data/                        # CIFAR-10（torchvision 自动下载，gitignore）
├── activations/                 # clean.npz / noisy*.npz / meta.json / *_results.json
└── figures/                     # 产出图 fig1-fig15
```

## 运行（纯 CPU）

```bash
# 依赖：Python 3 + torch(cpu) + torchvision + numpy + matplotlib + scikit-learn（开发机：Python 3.13 / torch 2.14.1）
python src/extract_activations.py    # ~30 秒（首次含 CIFAR-10 下载 170MB）
# 生成其余七档噪声数据，供图 4B 和后续分析使用
python src/extract_activations.py --tag s001 --sigma 0.01
python src/extract_activations.py --tag s002 --sigma 0.02
python src/extract_activations.py --tag s003 --sigma 0.03
python src/extract_activations.py --tag s005 --sigma 0.05
python src/extract_activations.py --tag s02 --sigma 0.2
python src/extract_activations.py --tag s03 --sigma 0.3
python src/extract_activations.py --tag s04 --sigma 0.4
python src/analyze_basics.py
python src/analyze_sdt.py
python src/analyze_info.py
python src/analyze_noise.py
python src/analyze_decoding.py
python src/analyze_corr_sweep.py
```

默认参数：clean 200 张/类（2000 张），noisy 100 张/类 × 20 trials，输入噪声 σ=0.1（[0,1] 像素空间），
每层随机抽 512 个 (channel, position) 单元 + 64 维 pooled 特征全保留。

## 课件 → 项目的对应

| 课件内容 | 项目实现 |
|---|---|
| Tuning curve ⟨r\|s⟩=f(s)（Basics） | Fig 1：逐单元类别调谐曲线 |
| 响应变异性（方差与均值、Fano factor） | Fig 3 的虚线标出方差与均值相等的位置，Fig 4 比较 FF 与相对变异性 CV² |
| SDT / ROC / d′（Encoding，Britten 1992） | 下周：逐单元 d′ → neurometric vs 网络 psychometric |
| WTA / MLE template matching 解码（Decoding） | 第 3 周：群体解码 vs 层深 |
| Spike train information 直接法（HW: SpikeTrainInfo） | 第 3 周：ActivationInfo 逐层互信息 |
| Signal/Noise correlation、shuffle 对照、I vs N | 第 4 周：dropout 与输入噪声两种变异性来源 |

## 基本响应特性（干净图像测稀疏度，σ=0.1 时测响应波动）

| 层 | 稀疏度 S 中位数 | Fano factor 中位数 [Q1, Q3] | CV² 中位数 |
|---|---|---|---|
| stem (relu) | 0.013 | 0.023 [0.01, 0.05] | 0.120 |
| layer1 | 0.022 | 0.230 [0.14, 0.32] | 0.481 |
| layer2 | 0.057 | 0.194 [0.15, 0.27] | 1.741 |
| layer3 | **0.473** | 0.256 [0.18, 0.34] | 1.708 |
| pooled | **0.492** | 0.062 [0.05, 0.08] | 0.254 |

模型在 2000 张干净子集上准确率 **92.4%**（与官方 ~92% 一致，验证流水线）。

**发现 1（调谐）**：稀疏度随深度单调上升（0.013 → 0.49）。浅层单元对多数类别都有响应
（边缘/纹理类的宽带调谐），深层单元呈现尖锐的单类峰（Fig 1 中 layer3/pool 的例子 S≈0.7）——
对应课件"调谐曲线"与 V1→IT 选择性增强的叙事。

**发现 2（变异性）**　在 8 档输入噪声下，pooled 的相对波动均低于 layer3，但各层的波动并未随深度逐层下降。
将同一批激活值乘以 8，方差与均值之比（FF）也会增至 8 倍。因此，FF 小于 1 不能证明人工单元比生物神经元更稳定。

[图 4B](figures/fig4_fano_by_layer.png) 用变异系数的平方（CV²）衡量相对波动。对每张图和每个单元，
用 20 次响应的样本方差除以均值的平方，跳过均值为零的组合，先跨图片、再跨单元取中位数。
额外排除均值不超过该单元同档跨图均值 1% 的组合后，pooled 与 layer3 的相对次序不变。
各档统计见 [results.json](activations/results.json) 的 `variability_by_sigma`。

## 第 2 周结果：SDT / neurometric vs psychometric（复刻 Britten 1992）

数据：σ ∈ {0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4}（每档 100 图/类 × 20 trials，图像子集与噪声种子跨档一致）。
示例轴：**cat vs dog**；"最佳单元" = layer3 中偏好 cat/dog 的 108 个单元里 AUC@σ=0.02 最高者（unit #121，AUC=0.894）。

| σ | 网络整体 acc | 网络 cat-vs-dog | 最佳单元 | 群体 layer3(512u) | 群体 pooled(64d) |
|---|---|---|---|---|---|
| 0.01 | 0.907 | 0.915 | 0.847 | 0.920 | 0.914 |
| 0.02 | 0.870 | 0.900 | 0.813 | 0.908 | 0.900 |
| 0.03 | 0.802 | 0.862 | 0.761 | 0.897 | 0.890 |
| 0.05 | 0.587 | 0.754 | 0.642 | 0.844 | 0.827 |
| 0.10 | 0.197 | 0.528 | 0.500 | 0.661 | 0.601 |
| 0.20 | 0.120 | 0.499 | 0.500 | 0.586 | 0.577 |

关键图与结论：

- **Fig 5**（[fig5_roc_by_noise.png](figures/fig5_roc_by_noise.png)）：单元 #121 的 ROC 随 σ 逐步退化到对角线。
  注意 σ≥0.3 时 ROC **低于对角线**——该单元在重噪声下发生"反调谐"（dog 响应反而更高），重噪声/
  clamp 饱和伪影都有可能，值得在讨论里交代。
- **Fig 6**（[fig6_neurometric_psychometric.png](figures/fig6_neurometric_psychometric.png)）：
  - 耐噪阈值 σ\* 是正确率降至 75% 时的噪声强度，**阈值越高，耐噪能力越强**。
    在猫狗二分类中，单元 #121 的阈值约为 0.0314，低于网络的 0.0506。
  - 按噪声强度分别拟合的群体线性读出阈值更高，pooled 约为 0.0634，layer3 约为 0.0713。
    群体读出与网络使用的测试图片范围不同，这些数值仅作描述性比较。
  - 另作参照，网络的十分类准确率从无噪声时的 92.45% 降至 σ=0.1 时的 19.7%，不参与上述二分类阈值计算。
- **Fig 7**（[单元与网络的阈值散点图](figures/fig7_thresholds_scatter.png)）按每个 layer3 单元
  最偏好和最不偏好的两个类别分别比较。在 489 个可测单元中，**418 个（85.5%）比网络更早降至 75%**，
  其余 71 个阈值高于网络。另有 23 个单元在最低噪声下已低于 75%，未计入比较。

复现：`python src/extract_activations.py --tag sXXX --sigma <σ>`（0.01/0.02/0.03/0.05/0.2/0.3/0.4 已跑），
`python src/analyze_sdt.py`。统计见 `activations/sdt_results.json`。

## 第 3 周结果：互信息（直接法的"激活版"）

实现：HW 的 SpikeTrainInfo 直接法迁移——把"时间上的 spike 词"换成"**激活词**"：单单元 = 激活按分位数
离散成 4 档；群体 = 每单元按中位数二值化、拼成 m-bit 词。I = H(word) − ⟨H(word|class)⟩，Miller-Madow
有限样本校正，label-shuffle 对照 ≈ 0 bits（估计器有效）。

- **Fig 8**（[fig8_perunit_mi.png](figures/fig8_perunit_mi.png)）：单单元类别信息沿层深暴涨——
  中位数 relu/layer1/layer2 ≈ 0.03 bits，layer3 = 0.25，pool = 0.52；最佳单元 0.57–0.68 bits
  （浅层 ≤0.19）。与第 1 周稀疏度结果互为印证。
- **Fig 9**（[fig9_population_mi_by_layer.png](figures/fig9_population_mi_by_layer.png)）：
  群体 I(类别;N 个单元) 随 N 增长，pool > layer3 > 其余；N=10 时 pool≈2.3 bits。
  浅层单元在 N 增大后加速增长（分布式宽调谐码），深层单元单个就携带大量信息。

## 第 4 周结果：噪声结构对群体信息的限制

- **Fig 10**（[fig10_signal_vs_noise_corr.png](figures/fig10_signal_vs_noise_corr.png)，σ=0.1）：
  SC–NC 关系随层深增强：layer2 无关联（r=0.05，输入噪声在单元间近似独立）→ layer3 r=0.49 →
  pool r=0.80、mean|NC|=0.212。**调谐相似的单元共享噪声**，且在网络自己的读出特征里噪声相关
  最强——与皮层中"信号相关预测噪声相关"的规律一致。
- **Fig 11**（[fig11_information_vs_population.png](figures/fig11_information_vs_population.png)）：
  I vs N，原始 trial vs trial-shuffle（逐单元、图内打乱，断开跨单元噪声相关、保留刺激条件化）：
  - layer3：shuffle 仅带来 ~6% 提升（N=16：2.48→2.64 bits）——单元间噪声相关弱；
  - **pool：shuffle 带来 ~33%–48% 提升（N=12：1.00→1.33；N=16：1.72→2.55 bits）——
    网络读出特征的相关是信息限制性的（"bad noise"）**，复现了课件最后一张图（c>0 曲线饱和、
    shuffle 解除饱和）与 Pan et al. 2024 的结论。
  - σ=0.01 参考线远高于 σ=0.1：信息损失的主因仍是噪声本身（信号退化），相关是二阶因素。
- **方法学警示**：N≥12 时 binary 词空间（2^16）相对样本数（2 万）已稀疏，Miller-Madow 校正
  偏大、曲线上翘，N=16 的绝对值仅供参考；**N≤12 的原始 vs shuffle 差距是可靠结论**。

复现：`python src/analyze_info.py`、`python src/analyze_noise.py`。统计见
`activations/info_results.json`、`activations/noise_results.json`。

## 第 5 周结果：群体解码（WTA / Center-of-Mass / MLE 模板匹配）

课件 Decoding 模块（p39-47）的迁移。模板 f_i(s) = clean pass 的类均值；三种读出作用于 noisy trials：
WTA（取激活最大单元的偏好类）、Center-of-Mass（`ŝ ∝ Σ r_i·onehot(pref_i)`，p44）、
MLE 模板匹配（`argmax_s Σ r_i log f_i(s)`，p45-46）。基准 = 网络自带 logits。

| σ | 网络 logits | pool MLE | pool COM | layer3 MLE | layer3 COM |
|---|---|---|---|---|---|
| 0.01 | 0.907 | 0.902 | 0.873 | 0.899 | 0.881 |
| 0.05 | 0.587 | 0.580 | 0.627 | 0.595 | 0.600 |
| 0.10 | 0.197 | 0.199 | 0.259 | 0.222 | 0.233 |

- **Fig 12–13**（[fig12](figures/fig12_decoding_accuracy_pool.png)、[fig13](figures/fig13_decoding_accuracy_layer3.png)）：
  这里评估的是十分类，Fig 6 的耐噪阈值针对猫狗二分类。σ=0.01 时，MLE（约 90%）接近网络（90.7%），
  COM 略低（约 87–88%），WTA 约为 73%。σ=0.1 时，网络准确率降至 19.7%，pool 的 COM（25.9%）高于 MLE（19.9%）。
- **Fig 14**（[fig14](figures/fig14_decoding_by_layer.png)）：MLE 解码准确率按层对比（σ=0.01 vs 0.1）。

复现：`python src/analyze_decoding.py`。统计见 `activations/decode_results.json`。

## 第 6 周结果：噪声相关强度 c 扫描（复现课件 Fig 68 思路）

课件 p66-68 的 ANN 版。方法为**高斯矩匹配近似**：信号 = noisy σ=0.1 pass 的类均值协方差
S_sig（与 real 曲线同基准）；噪声 = `diag(σ_i²) + c·S_sig`，即共享噪声**沿信号流形**（bad noise，
p64-65）；`I(N,c) = ½ log det(S_sig+Cov_noise)/det(Cov_noise)`；real 曲线用经验 trial 协方差。
（注：这是连续高斯近似，不受 log2(10) 上限约束，与 Fig 8/9/11 的离散 word bits 不同。）

- **Fig 15**（[fig15](figures/fig15_info_vs_N_corr.png)）：信息 vs 群体规模 N，c ∈ {-0.005, 0, 0.01, 0.1, 0.3, 0.8} + real。
  - layer3（N=512）：c=-0.005 时 11.15 bits → c=0.8 时 3.15 bits，曲线随 c 单调下降；
    **real = 4.06 bits，落在 c ≈ 0.5–0.6**。
  - pool（N=64）：c=0 时 7.24 → c=0.8 时 2.64；**real = 3.03，落在 c ≈ 0.7**。
  - 结论：真实 ANN 的噪声相关相当于**沿信号流形的强 bad noise（c≈0.5–0.8）**，远超课本弱相关
    模型（c≤0.1）。c=0.01 时信息几乎不受影响（layer3 N=512：10.72→10.08 bits，−6%）；c=0.1 时
    中大型群体已下降 15–30%（layer3 N=512：10.72→7.43；pool N=64：7.24→5.55），仍明显好于真实曲线。

复现：`python src/analyze_corr_sweep.py`。统计见 `activations/corr_sweep_results.json`。

## 全项目图表总览（15 张，对应课件章节）

| 图 | 内容 | 课件对应 |
|---|---|---|
| Fig 1 | 逐单元类别调谐曲线（浅层宽带 → 深层尖峰） | Tuning curve |
| Fig 2 | 稀疏度随层深 0.013→0.49 | Tuning / V1→IT 选择性 |
| Fig 3–4 | 方差与均值、FF 的层间分布、CV² 随输入噪声的变化 | 响应变异性 |
| Fig 5 | 单单元 ROC 随输入噪声退化（重噪声下反调谐） | SDT/ROC（Britten 4B） |
| Fig 6 | 猫狗二分类的耐噪阈值从低到高依次为单元 #121、网络、pooled 群体、layer3 群体 | Britten 4C |
| Fig 7 | 在各自的类别对上，418/489 个单元的耐噪阈值低于网络 | 阈值散点 |
| Fig 8–9 | 逐单元/群体 MI 沿层深 | Spike train information（Reinagel & Reid） |
| Fig 10 | SC–NC 关系随层深增强 | Signal vs Noise Correlation |
| Fig 11 | 噪声相关限制群体信息（shuffle 解除） | Noise Structure Affects Neural Coding + I vs N |
| Fig 12–13 | 群体解码准确率随噪声（WTA/COM/MLE vs 网络） | Decoding（WTA/MLE，p39-47） |
| Fig 14 | MLE 解码准确率按层 | Decoding |
| Fig 15 | 噪声相关强度 c 扫描 vs 群体信息（real 落在 c≈0.5–0.8） | Noise Structure + I vs N（p66-68） |

## 剩余可选项（报告加分项，非必需）

1. 编码模型（encoding 半边，p33-36）：反向相关估线性感受野 + GLM，需重提前向取图像 patch。
2. Fisher 信息 + Cramér-Rao 下界（p48-49）。
3. 生物对照：Stringer 2019 公开数据做维度/相关结构对比图。
4. MC dropout 作为第二种变异性来源与输入噪声对比（引 Pan 2024）。

## 需要在报告里引用的先例

- Pan, Coen-Cagli & Schwartz, *Neural Computation* 2024（dropout 变异性 + CIFAR-10；本文用输入噪声
  并扩展到全套 L4 工具箱）
- Alain & Bengio 2016（线性 probe，解码基线）
- Shwartz-Ziv & Tishby 2017 / Saxe et al. 2018（逐层 MI 的先例与争议）
- Stringer et al., *Nature* 2019（生物对照讨论素材，可选）
