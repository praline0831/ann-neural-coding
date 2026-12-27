# L4 课程项目：用神经科学编解码方法分析人工神经网络

> Project Idea（课件 L4 末页原文）：*Apply some of the analyses you learned today to an artificial neural network,
> and examine the encoding/decoding/information of its artificial neurons.*

我们在预训练的 CIFAR-10 ResNet-20 中记录隐藏单元的连续激活值，作为神经响应的模拟指标。
每次给同一张原图加入独立的高斯噪声，记录一次响应，再用课件 L4 的方法逐层分析编码、解码和类别信息。

[阅读课程报告](报告.md) · [查看 15 张结果图](figures/) · [查看统计结果](activations/)

## 目录结构

```
ann-neural-coding/
├── README.md
├── 报告.md
├── requirements.txt            # 已验证的 CPU 环境依赖
├── src/
│   ├── run_all.py               # 完整复现或复用已有激活
│   ├── experiment.py            # 噪声档与文件名
│   ├── extract_activations.py   # 第一步：前向 hook 提取各层激活（clean + noisy trials）
│   ├── analyze_basics.py        # 调谐曲线、稀疏度、Fano factor 与跨噪声档的 CV²
│   ├── analyze_sdt.py           # SDT：ROC / d′ / neurometric vs psychometric
│   ├── analyze_info.py          # 单元与群体互信息、图片标签置换基线
│   ├── analyze_noise.py         # 信号与噪声相关、配对打乱对照、按图交叉验证
│   ├── analyze_decoding.py      # 群体解码：WTA / Center-of-Mass / MLE 模板匹配
│   └── analyze_corr_sweep.py    # 高斯模型的噪声协方差扫描与经验对照
├── data/                        # 本地数据集和模型缓存
├── activations/                 # 激活文件、meta.json、6 份统计结果
└── figures/                     # 产出图 fig1-fig15
```

## 在 CPU 上复现

在项目根目录执行以下命令。已验证的环境为 Windows x64、Python 3.11.16 和 PyTorch 2.14.1 CPU 版。若本机还没有 `NS` 环境，先执行 `conda create -n NS python=3.11 pip`。

```bash
conda activate NS
python -m pip install -r requirements.txt
python src/run_all.py
```

完整运行会重新提取激活、校验输入并依次运行六组分析。首次运行需联网下载 CIFAR-10、模型源码和预训练权重。CIFAR-10 保存在 `data/`，Torch Hub 默认使用项目的 `data/torch/`，也可通过环境变量 `TORCH_HOME` 指定缓存位置。已有完整缓存时可离线运行。所用模型来自 [chenyaofo/pytorch-cifar-models 的固定版本](https://github.com/chenyaofo/pytorch-cifar-models/tree/786c16252c0fc58ee9adac063f8337cc4a7a497a)。

本机已有数据与模型缓存时，完整运行约 205 秒，只重跑分析约 79 秒。9 个激活文件共约 937 MB。耗时随硬件和线程配置而变。

### 复用已有数据

| 目的 | 在根目录执行的命令 | 写入内容 |
|---|---|---|
| 完整重跑 | `python src/run_all.py` | 更新 9 个 NPZ 文件、实验元数据、6 份统计结果和 15 张图 |
| 只提取激活 | `python src/extract_activations.py --all` | 更新 9 个 NPZ 文件和 `activations/meta.json` |
| 只重跑分析 | `python src/run_all.py --analysis-only` | 校验本地元数据和 NPZ，更新统计结果和图 |
| 单独补跑 σ=0.01 | `python src/extract_activations.py --tag s001 --sigma 0.01` | 更新 `noisy_s001.npz` 及对应记录，需已有默认档 |

原始数据缓存和激活文件按 `.gitignore` 保留在本地。新克隆的仓库可以直接查看报告、图片和统计文件。要重新分析，请先完整运行，或准备好同一次实验的 9 个 NPZ 文件和 `meta.json`。只重跑分析时，脚本会先核对噪声档、图片编号、类别标签、试验编号和数组形状。

### 输入与输出

- 干净图每类 200 张，合计 2,000 次呈现。加噪图每类 100 张，每张图在每档噪声下重复 20 次，8 档共 160,000 次呈现。输入像素范围为 [0, 1]。
- [experiment.py](src/experiment.py) 统一维护 8 档噪声强度和文件名。默认 σ=0.1 对应 `noisy.npz`，其余文件按标签命名。重复运行同一标签会更新对应记录。
- 四个卷积阶段各固定抽取 512 个通道与空间位置的组合，保留全部 64 个池化特征。图片抽样的基础种子为 0，单元抽样种子为 1234。各噪声档复用相同图片与噪声随机数，按 σ 缩放扰动。
- 每个 NPZ 的一行对应一次呈现。`image_idx` 标识原图，`trial_idx` 标识重复试验，`labels` 是类别编号。`relu`、`layer1`、`layer2`、`layer3`、`pool` 保存响应，`logits` 保存网络的十类别输出分数。
- [meta.json](activations/meta.json) 保存类别顺序、归一化参数、模型版本、单元索引和各档试验配置。各分析结果见 [activations](activations/) 中的 `results.json` 和五个 `*_results.json`，图见 [figures](figures/)。


## 课件 → 项目的对应

| 课件内容 | 项目实现 |
|---|---|
| Tuning curve ⟨r\|s⟩=f(s)（Basics） | Fig 1：逐单元类别调谐曲线 |
| 响应变异性（方差与均值、Fano factor） | Fig 3 的虚线标出方差与均值相等的位置，Fig 4 比较 FF 与相对变异性 CV² |
| SDT / ROC / d′（Encoding，Britten 1992） | Fig 5–7 的留出图片二分类表现与耐噪阈值 |
| WTA / MLE template matching 解码（Decoding） | Fig 12–14 的十分类解码与层间比较 |
| Spike train information 直接法（HW: SpikeTrainInfo） | Fig 8–9 的单元和群体互信息及标签置换对照 |
| Signal/Noise correlation、shuffle 对照、I vs N | Fig 10–11 的输入噪声相关、图内打乱与留出图片解码 |
| Noise structure affects neural coding | Fig 15 的高斯模型与经验噪声协方差对照 |

## 基本响应特性（干净图像测稀疏度，σ=0.1 时测响应波动）

| 层 | 稀疏度 S 中位数 | Fano factor 中位数 [Q1, Q3] | CV² 中位数 |
|---|---|---|---|
| stem (relu) | 0.013 | 0.023 [0.01, 0.05] | 0.120 |
| layer1 | 0.022 | 0.230 [0.14, 0.32] | 0.481 |
| layer2 | 0.057 | 0.194 [0.15, 0.27] | 1.741 |
| layer3 | **0.473** | 0.256 [0.18, 0.34] | 1.708 |
| pooled | **0.492** | 0.062 [0.05, 0.08] | 0.254 |

模型在 2,000 张干净图片中正确分类 1,849 张，准确率为 **92.45%**。

**发现 1（调谐）**　[图 1](figures/fig1_tuning_examples.png) 每层展示三个稀疏度最高的抽样单元。
[图 2](figures/fig2_sparseness.png) 给出活跃单元的分布，稀疏度中位数从 stem 的 0.013 增至 pool 的 0.492。

**发现 2（变异性）**　在 8 档输入噪声下，pooled 的相对波动均低于 layer3，但各层的波动并未随深度逐层下降。
将同一批激活值乘以 8，方差与均值之比（FF）也会增至 8 倍。因此，FF 小于 1 不能证明人工单元比生物神经元更稳定。

[图 4B](figures/fig4_fano_by_layer.png) 用变异系数的平方（CV²）衡量相对波动。对每张图和每个单元，
用 20 次响应的样本方差除以均值的平方，跳过均值为零的组合，先跨图片、再跨单元取中位数。
额外排除均值不超过该单元同档跨图均值 1% 的组合后，pooled 与 layer3 的相对次序不变。
各档统计见 [results.json](activations/results.json) 的 `variability_by_sigma`。

## 第 2 周结果　单元、群体与网络的二分类表现

**图 5–7 和图 12–14 共用按原图编号划分的数据。** 原始文件中，干净图与加噪原图重合 224 张。拟合单元偏好和解码模板时排除重合图片，保留 1,776 张独立干净图。加噪图按类别分层随机等分（种子 42），每类 50 张训练、50 张测试。同图的 20 次试验和 8 档噪声始终属于同一组。其他图按各自的实验设计使用原始数据。

- [图 5](figures/fig5_roc_by_noise.png) 以猫为阳性类，偏好狗的单元将激活值取反后评分。按 σ=0.02 的训练集 AUC（ROC 曲线下的面积）从 107 个偏好猫或狗的 layer3 单元中选出 **#411**，该单元偏好狗。训练集 AUC 为 0.950，测试集为 0.939。
- [图 6](figures/fig6_neurometric_psychometric.png) 在每档噪声的训练图上拟合判据和群体线性权重，网络保持原有输出层。四种方法在相同的 100 张猫狗测试图上比较，每档 2,000 次试验。

| σ | 网络 | 单元 #411 | layer3 群体（512 个单元） | pooled 群体（64 维） |
|---:|---:|---:|---:|---:|
| 0.01 | 89.20% | 91.10% | 90.70% | 88.95% |
| 0.02 | 89.70% | 85.20% | 90.15% | 89.70% |
| 0.03 | 86.50% | 82.25% | 90.05% | 89.80% |
| 0.05 | 74.50% | 76.10% | 86.20% | 82.00% |
| 0.10 | 52.90% | 56.95% | 63.50% | 60.45% |
| 0.20 | 50.15% | 50.10% | 56.40% | 55.15% |
| 0.30 | 50.75% | 49.30% | 54.40% | 52.90% |
| 0.40 | 51.25% | 48.60% | 52.25% | 50.05% |

耐噪阈值 σ\* 表示正确率首次降至 75% 时的噪声强度，越高表示越耐噪。这次划分下，网络（0.0489）和 #411（0.0520）接近。按噪声档拟合的两种群体读出阈值更高，pooled 为 0.0626，layer3 为 0.0704。

[图 7](figures/fig7_thresholds_scatter.png) 按各单元在独立干净图上最偏好和最不偏好的两个类别比较。**474 个可测单元中，413 个（87.1%）的阈值低于网络**，61 个高于网络。另有 38 个单元在最低噪声档已低于 75%。这里的类别对随单元改变，例如 #411 对应狗和汽车。

运行 `python src/analyze_sdt.py` 可复现。分组信息、训练判据、测试正确率与阈值见 [sdt_results.json](activations/sdt_results.json) 的 `split`、`train_criteria`、`unit_curve`、`pair_thresholds` 和 `threshold_counts`。

## 第 3 周结果　单元与群体的类别互信息

互信息（MI）表示知道响应后，图片类别的不确定性平均减少多少，单位为 bit。直接法根据离散响应的频数估计总熵和各类别的条件熵，再取两者之差。Miller–Madow 校正可减小熵估计的偏差，群体互信息仍可能偏高。

- [图 8](figures/fig8_perunit_mi.png) 将每个单元在干净图片上的激活按四分位数分档。单元互信息的中位数在前三层约为 0.03 bit，在 layer3 和 pool 分别为 0.253 和 0.522 bit。随机打乱类别标签后，中位数接近零。
- [图 9](figures/fig9_population_mi_by_layer.png) 在 σ=0.01 下将每个单元的响应按中位数二值化，N 个单元组成一个响应词。将 1,000 张原图的类别标签随机置换 50 次，同图的 20 次试验始终共用一个标签。置换后的平均估计值作为基线。

每个 N 抽取 20 组单元。以 N=8 为例，单位均为 bit。差值按未舍入的数值计算。

| 指标 | relu | layer1 | layer2 | layer3 | pool |
|---|---:|---:|---:|---:|---:|
| 真实标签估计值 | 0.971 | 0.647 | 0.779 | 1.573 | 1.937 |
| 置换标签基线 | 0.807 | 0.512 | 0.612 | 0.641 | 0.544 |
| 估计值减基线 | 0.164 | 0.136 | 0.167 | 0.932 | 1.393 |

深层群体的估计值超出基线更多。差值保留正负号，仍可能有偏差。图 9 和图 11 只在 N≤8 时比较该差值，较大群体的直接法结果仅用于检查估计偏差。

## 第 4 周结果　噪声相关与图内打乱对照

- [图 10](figures/fig10_signal_vs_noise_corr.png) 在 σ=0.1 下比较单元对的信号相关（类别调谐曲线的相关）和噪声相关（同图重复试验中响应波动的相关）。两种相关系数之间的相关从 layer2 的 0.05 增至 layer3 的 0.49 和 pool 的 0.80。
- [图 11](figures/fig11_information_vs_population.png) 对同一组单元做配对比较。在每张原图内，各单元独立打乱 20 次试验的顺序，保留单个单元的响应分布。每种条件都用相同的 50 组置换标签单独计算基线。

在 σ=0.1、N=8 时，扣除各自基线后，打乱前后的配对差（打乱后减打乱前）为 layer3 **+0.001 ± 0.008 bit**、pool **+0.024 ± 0.015 bit**。± 表示 20 次单元抽样间的标准差。N=16 时，pool 的估计值从 1.671 升至 2.534 bit，随机标签基线也从 1.229 升至 2.270 bit，无法据此量化真实信息增幅。

作为补充，按原图做五折交叉验证，只用训练图拟合二值化阈值和伯努利朴素贝叶斯分类器。N=16 时，pool 的十分类准确率从 31.49% 升至 34.67%，平均提高 **3.19 个百分点**。该结果仅描述这一解码器在留出图片上的表现。

运行 `python src/analyze_info.py` 和 `python src/analyze_noise.py` 可复现图 8–11。统计见 [info_results.json](activations/info_results.json) 与 [noise_results.json](activations/noise_results.json)。后者的 `heldout_s01` 按比例存储准确率和变化量，乘以 100 可分别得到百分数和百分点。

## 第 5 周结果　群体十分类解码

[图 12（pool）](figures/fig12_decoding_accuracy_pool.png) 和 [图 13（layer3）](figures/fig13_decoding_accuracy_layer3.png) 比较三种读出。WTA 取激活最强单元的偏好类别，COM 按偏好类别加总激活值，MLE 模板匹配取分数 `Σᵢ rᵢ log(fᵢ(s) + 0.001)` 最大的类别。fᵢ(s) 是单元 i 在类别 s 上的平均响应。

用 1,776 张独立干净图确定活跃单元、偏好和模板，八档噪声共用一套模板。各读出与网络都在相同的 500 张留出图片上评估，每档 10,000 次试验。下表列出其中三档。

| σ | 网络 | pool WTA | pool COM | pool MLE | layer3 WTA | layer3 COM | layer3 MLE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 91.10% | 73.92% | 87.08% | 90.99% | 71.04% | 87.66% | 90.53% |
| 0.05 | 58.05% | 47.11% | 64.69% | 56.93% | 47.30% | 60.15% | 58.62% |
| 0.10 | 20.00% | 16.43% | 27.26% | 20.34% | 21.10% | 24.19% | 22.76% |

σ=0.01 时，layer3 和 pool 的模板匹配准确率接近网络。σ=0.10 时，pool 的 COM 比网络高 7.26 个百分点。[图 14](figures/fig14_decoding_by_layer.png) 展示这两档噪声下五层的模板匹配准确率。这里的十分类正确率与图 6 的猫狗二分类阈值分开报告。

运行 `python src/analyze_decoding.py` 可复现。完整结果见 [decode_results.json](activations/decode_results.json)。

## 第 6 周结果　高斯模型中的共享噪声与群体信息量

[图 15](figures/fig15_info_vs_N_corr.png) 使用 σ=0.1 的全部 1,000 张图片。S 是十个类别平均响应的样本协方差矩阵，E 是在每张图内用 20 次试验估计、再跨图平均的噪声协方差矩阵，D 只保留 E 的对角线。每层随机排列单元 10 次，各条件共用相同的单元组合。

对噪声协方差 C，计算 `G = ½ log₂[det(S + C) / det(C)]`，单位为 bit。这是连续高斯模型中的信号与响应互信息，可以超过十个离散类别的熵上限 3.322 bit，不能直接与图 8、9、11 的类别互信息比较。

| 层 | N | c=0（D） | c=0.1 | c=0.8 | 经验协方差 E |
|---|---:|---:|---:|---:|---:|
| layer3 | 64 | 4.337 | 3.859 | 2.391 | 3.021 |
| layer3 | 512 | 12.964 | 9.576 | 4.303 | 5.740 |
| pool | 64 | 9.008 | 7.176 | 3.575 | 4.450 |

- **固定各单元方差时**，比较 E 和 D 可以考察单元间协方差的影响。N=64 时，两层使用 E 得到的指标均低于使用 D 的结果。N=1 时两者相同。
- **模拟噪声时**，使用 `C(c) = D + cS`。系数 c 同时改变各单元的方差和单元间协方差。曲线位置无法直接给出真实网络的噪声相关系数。两层共 14 个噪声矩阵均通过正定性检查，包括 c=−0.005 的条件。

运行 `python src/analyze_corr_sweep.py` 可复现。见 [corr_sweep_results.json](activations/corr_sweep_results.json) 的 `corr`（模拟曲线）、`real`（代入 E 的曲线）和 `min_noise_eigenvalue`（噪声矩阵最小特征值）。pool 只有 64 个单元，更大群体规模的结果记为 `null`。

## 全项目图表总览（15 张，对应课件章节）

| 图 | 内容 | 课件对应 |
|---|---|---|
| Fig 1 | 逐单元类别调谐曲线（浅层宽带 → 深层尖峰） | Tuning curve |
| Fig 2 | 稀疏度随层深 0.013→0.49 | Tuning / V1→IT 选择性 |
| Fig 3–4 | 方差与均值、FF 的层间分布、CV² 随输入噪声的变化 | 响应变异性 |
| Fig 5 | 单元 #411 在留出猫狗图片上的 ROC 随输入噪声变化 | SDT/ROC（Britten 4B） |
| Fig 6 | 猫狗二分类中，网络和 #411 的阈值接近，两种群体读出阈值更高 | Britten 4C |
| Fig 7 | 在各自的类别对上，413/474 个可测单元的耐噪阈值低于网络 | 阈值散点 |
| Fig 8–9 | 单元及群体互信息与随机标签基线 | Spike train information（Reinagel & Reid） |
| Fig 10 | SC–NC 关系随层深增强 | Signal vs Noise Correlation |
| Fig 11 | 图内打乱前后互信息估计与留出图片准确率的配对比较 | Noise Structure Affects Neural Coding + I vs N |
| Fig 12–13 | 群体解码准确率随噪声（WTA/COM/MLE vs 网络） | Decoding（WTA/MLE，p39-47） |
| Fig 14 | MLE 解码准确率按层 | Decoding |
| Fig 15 | 高斯模型中模拟与经验噪声协方差对信息量的影响 | Noise Structure + I vs N（p66-68） |

## 可进一步研究的问题

1. 编码模型（encoding 半边，p33-36）：反向相关估线性感受野 + GLM，需重提前向取图像 patch。
2. Fisher 信息 + Cramér-Rao 下界（p48-49）。
3. 生物对照：Stringer 2019 公开数据做维度/相关结构对比图。
4. MC dropout 作为第二种变异性来源与输入噪声对比（引 Pan 2024）。

实验局限性、与前人工作的关系和参考文献见[课程报告](报告.md)第 5–7 节。
