# 把人工神经网络看作神经群体：ResNet-20 在像素噪声下的编码、判别、信息与非相关结构分析

| 项目 | 内容 |
| --- | --- |
| 课程 | 《系统和计算神经科学导论》 |
| 项目类型 | L4 Project（占总评 30%，见课程课件 L1 第 15 页；Project Presentation 安排在第 15–17 讲，见 L1 第 10 页） |
| 选题依据 | 课件 L4 第 70 页 Project Idea：“Apply some of the analyses you learned today to an artificial neural network, and examine the encoding/decoding/information of its artificial neurons.” |
| 小组成员 | （成员 1 姓名）、（成员 2 姓名）、（成员 3 姓名）、（成员 4 姓名） |
| 实验对象 | CIFAR-10 上预训练的 ResNet-20（开源权重 `chenyaofo/pytorch-cifar-models`），激活值视为神经群体发放率 |
| 结果数据与图索引 | 全部正文数字与表格由 `src/build_report.py` 从 `activations/*_results.json` 与 `meta.json` 自动生成；结果图位于 `figures/fig01_*`–`fig20_*` 与 `figures/figA1_*` |

---

## 摘要

本项目将深度卷积神经网络 ResNet-20 的内部单元激活类比为神经群体的试次发放率，围绕课程 L4 的四大分析模块——**编码基础（调谐、稀疏度、变异性）**、**信号检测论（ROC、$d'$、判据与心理测量/神经测量阈值）**、**群体解码与信息论（线性探针、模板解码、互信息）**、**噪声相关（SC/NC 与 trial-shuffle）**——系统考察人工神经元与生物神经元在噪声条件下的异同，并进一步回答四个延伸问题：噪声相关的几何方向何时有益、何时限制解码？内部随机失活（dropout 型掩码）与外部输入像素噪声产生的相关结构是否等价？连续刺激变量（图像旋转角）的群体解码能否达到 Fisher 信息给出的 Cramér–Rao 下界？网络在噪声下的崩溃源于表征本身不可读，还是源于训练分布过窄导致的读出失配？

核心发现如下：

1. **选择性、沉默与变异性是三个不同维度**。深层类别均值稀疏度显著高于浅层（`layer3` 中位 $S={{get:basics.clean_sparseness.layer3.s_class_median|num:3}}$），但单图 ReLU 精确零激活比例在卷积层高达约三分之一；尺度无关的试次变异 $\mathrm{CV}^2$ 在单空间位置深层单元上远大于空间汇聚后的 `pool` 特征。
2. **与 Britten 等（1992）MT 区“单神经元阈值≈行为阈值”的模式相反，本网络的行为抗噪能力显著超过单个固定神经元**。在猫 vs 狗任务上，网络 margin 的 75% 阈值 $\sigma^*$ 明显高于高选择性代表单神经元，且全层配对类别比较中绝大多数单元的 $\sigma^*$ 低于同一类别对上的网络阈值。同时，网络默认 `fc` 判据在噪声增大时发生严重漂移（判猫比例大幅上升），只有将感受性与判据分离后，阈值比较才有意义。
3. **带噪条件下的性能下降同时包含“读出失配”和“真实表征信息退化”两部分**。在干净集上固定的线性分类器在 $\sigma=0.1$ 时退化到接近网络默认行为（pool 干净固定探针为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_clean_fixed|pct:1}}）；允许在带噪数据上重拟合权重后，线性探针能找回 {{get:dec.by_layer.pool.per_sigma.0.1.diff_vs_net_ci95.lr_noise_refit_cv.0|spp:2}} 个百分点的 10 类正确率（相对网络配对差值均值），但仍远不能恢复到干净水平。同理，完整泊松与高斯最大似然解码在分布内（低噪）追平网络 `logits`，在外推噪声下则与网络一同失效。
4. **噪声相关对群体编码的作用取决于相关方向与判别方向的几何关系，并随群体规模发生符号转换**。在 `pool` 层，小群体（$N=4,8$）打乱试次去相关反而显著降低解码正确率（对应课件 L4 第 67 页 “Good noise” 情形），而大群体（$N=32,64$）去相关显著提高正确率（对应第 66 页 “Bad noise” 情形）。受控相关强度插值模拟进一步表明，经验二阶协方差结构能复现真实数据相对打乱数据的主要差距。
5. **噪声来源决定相关结构，而非仅决定总方差**。独立逐元素随机掩码几乎不产生跨单元噪声相关；通道共享掩码在注入层内部产生相关结构并在该层提升去相关收益，但经空间平均到 `pool` 后跨通道相关消失。注入外部像素噪声则通过共享感受野把跨通道涨落耦合起来，使去相关收益一直延续到 `pool`。
6. **同架构经噪声增强训练后可以实现很强的抗噪表现**。从零开始用混合噪声分布训练的 ResNet-20 干净测试准确率仅比预训练基线低 {{get:computed.clean_full_drop_pp|num:2}} 个百分点，却在 $\sigma=0.1$ 把 10 类正确率从 {{get:na.per_sigma.0.1.acc10_base|pct:1}} 提升到 {{get:na.per_sigma.0.1.acc10_aug|pct:1}}，说明 ResNet-20 架构本身具备实现强抗噪的能力。增强模型内部特征的“干净训练固定线性探针”在噪声下同样保持高水平且与重拟合探针几乎持平，表明该训练实例的差异不只体现在最后一层权重。由于两个模型的完整训练流程并不完全匹配，观察到的提升不能全部单独归因于噪声增强。

---

## 0. 核心结果速览

| 研究问题 / 分析模块 | 关键指标与对比口径 | 数值结果（含 95% 区间） | 主要结论 |
| --- | --- | --- | --- |
| RQ1 编码基础 | `layer3` 类别均值稀疏度 $S$ 中位数 / 单图零激活比例 | $S={{get:basics.clean_sparseness.layer3.s_class_median\|num:3}}$，零激活比例 {{get:basics.clean_sparseness.layer3.zero_fraction_clean_mean\|pct:1}} | 类均值集中度高与单图频繁静默并存，二者不可混同 |
| RQ1 试次变异 | $\sigma=0.1$ 时 `layer3` 单点单元 vs `pool`（GAP）的 $\mathrm{CV}^2$ 中位 | {{get:basics.cv2_by_sigma.single.layer3.median.4\|num:3}} vs {{get:basics.cv2_by_sigma.single.pool.median.4\|num:3}} | 空间汇聚与通道整合大幅压低单试次相对涨落 |
| RQ2 神经 vs 心理阈值 | 猫狗任务 $\sigma^*$（越大越耐噪）：网络 margin（半 A 学阈值）vs 代表单神经元 #{{get:sdt.best_unit_selected_on_halfA.unit_index\|int}} | 网络 {{get:sdt.thresholds.net_margin_learnA_pc.sigma_star\|num:4}} [{{get:sdt.thresholds.net_margin_learnA_pc.ci95.0\|num:4}}, {{get:sdt.thresholds.net_margin_learnA_pc.ci95.1\|num:4}}]；单神经元 {{get:sdt.thresholds.unit_rep_learnA_pc.sigma_star\|num:4}} | 网络抗噪优于单个固定单元；典型中位单元在最小噪声档已低于 75% |
| RQ2 判据漂移 | 网络默认 `fc` 判猫比例随 $\sigma$ 变化 | $\sigma=0.01$ 时 {{get:sdt.network_default_frac_predict_cat.0\|pct:1}} $\to$ $\sigma=0.1$ 时 {{get:sdt.network_default_frac_predict_cat.4\|pct:1}} | 固定默认判据的“准确率”混淆了判据漂移与感受性变化 |
| RQ3 线性读出 | $\sigma=0.1$ 时 `pool` 网络 / 干净固定 LR / 重拟合 LR（CV） | {{get:dec.by_layer.pool.per_sigma.0.1.acc.net_logits\|pct:1}} / {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_clean_fixed\|pct:1}} / {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv\|pct:1}} | 重拟合找回显著读出失配，但剩余损失反映真实信息退化 |
| RQ3 模板 MLE | $\sigma=0.01$ 时 `pool` 完整泊松 MLE vs 网络 `logits` | {{get:dec.by_layer.pool.per_sigma.0.01.acc.poisson_mle_full\|pct:2}} vs {{get:dec.by_layer.pool.per_sigma.0.01.acc.net_logits\|pct:2}} | 分布内单试次泊松模板即可支撑近网络水平的分类 |
| RQ4 噪声相关 | `pool` 打乱−原始准确率差值：$N=8$ vs $N=64$ | $N=8$：{{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.1\|spp:2}} 个百分点（95% CI {{get:noise.shuffle_cv.layers.pool.delta_ci95.1\|ppci:2}}）；$N=64$：{{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.4\|spp:2}} 个百分点（95% CI {{get:noise.shuffle_cv.layers.pool.delta_ci95.4\|ppci:2}}） | 同一网络兼具 “Good noise” 与 “Bad noise” 状态，随 $N$ 转换 |
| 变异性来源 | $N=64$ 时 `layer3` 去相关收益：像素噪声 / 逐元素掩码 / 通道掩码 | {{get:ino.shuffle_cv_compare.layers.layer3.pixel.delta_acc.3\|spp:2}} / {{get:ino.shuffle_cv_compare.layers.layer3.elem.delta_acc.3\|spp:2}} / {{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_acc.3\|spp:2}}（单位：百分点） | 去相关收益精确追踪解码特征层上的跨单元共享相关 |
| 连续旋转调谐 | $\sigma=0.05$ `pool` 留出 $R^2$ 中位 / CRB 等效 RMSE / 实测 MLE RMSE 中位 | $R^2={{get:rot.pilot_gate_sigma_005.pool.median_heldout_R2\|num:3}}$；CRB {{get:rot.results_by_sigma.0.05.pool.median_rmse_crb_equiv_deg\|num:2}}°，实测 MLE {{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_deg\|num:2}}° | 存在强连续调谐；CRB 与实测差距可由相关、模型失配与多峰跳变定量解释 |
| 噪声增强训练 | 干净测试准确率代价 vs $\sigma=0.1$ 正确率收益 | 干净下降 {{get:computed.clean_full_drop_pp\|num:2}} 个百分点；$\sigma=0.1$ 提升 {{get:na.per_sigma.0.1.diff_aug_minus_base_ci95\|ppci:2}} 个百分点 | 同架构具备强抗噪能力；具体增益仍可能包含训练配方差异的贡献 |

---

## 1. 研究问题、分析模块与课件对应

本项目的总体设计严格对齐课件 L4 第 70 页给出的项目建议：把 L4 学到的编码、解码与信息分析方法应用到人工神经网络上，考察人工神经元的表征特性。围绕这一主线，全文组织为四个核心研究问题（RQ1–RQ4）和四个机制与边界扩展分析：

| 模块 | 科学问题 | 主要方法 | 对应课件 L4 位置 |
| --- | --- | --- | --- |
| RQ1 编码基础 | 不同深度的人工单元调谐轮廓、类均值稀疏度、单图静默比例与试次涨落如何变化？ | 类别调谐曲线、Treves–Rolls 类均值稀疏度 $S$、零激活比例、尺度不变 $\mathrm{CV}^2$、跨底图方差/试次方差比 | p6–9（Poisson 模型、Fano factor、发放率平滑、调谐曲线） |
| RQ2 信号检测论 | 单个深层单元与整体网络行为的感受性（AUC、$d'$）和神经测量/心理测量阈值谁更高？判据漂移起什么作用？ | ROC 曲线与 AUC、等方差高斯 $d'$、75% 阈值 $\sigma^*$、半 A 学判据半 B 测试、判据漂移统计 | p12–22（SDT、判据 criterium、ROC、$d'$），p23–31（Britten MT 2AFC 与神经/心理测量阈值对比） |
| RQ3 解码与信息 | 从群体中读出类别信息时，多少损失来自读出权重失配，多少来自表征本身？互信息相对零假设有多少？ | 10 类线性探针（干净固定 vs 噪声重拟合 CV）、WTA、偏好投票、泊松/高斯 MLE、未截断 Miller–Madow 互信息与置换零假设、小词空间分析 | p43–47（WTA、COM、MLE、其他估计准则），p53–62（信息熵、互信息、词序列信息与零假设背景） |
| RQ4 噪声相关 | 噪声相关强度与空间结构如何？去掉跨单元试次共变（trial-shuffle）后群体线性解码变好还是变差？ | 信号相关 SC、噪声相关 NC、控制空间距离的偏相关、trial-shuffle 双分布交叉验证解码 | p65（SC/NC 定义），p66–68（Bad/Good noise 几何与相关强度 $c$ 对信息随 $N$ 变化的影响） |
| 扩展 E1：相关强度与来源 | 相关从 0 连续插值到经验协方差时解码如何变化？内部掩码与外部像素噪声的相关结构是否相同？ | $\Sigma(\rho)=(1-\rho)D+\rho\Sigma_{\mathrm{real}}$ 矩匹配模拟、逐元素/通道共享随机掩码、等迹协方差激活噪声注入探针 | p65–68 延伸；与 Pan et al. (2024)、Preble et al. (2026) 对话 |
| 扩展 E2：连续旋转与 CRB | 人工单元是否有连续变量（旋转角）调谐？高斯 MLE 与圆重心 COM 谁更准？实测误差与 CRB 差多少、为什么？ | 傅里叶级数调谐拟合、奇偶试次分半验证、圆环 MLE、圆重心 COM、Fisher 信息 $I_F(\theta)$ 与 CRB、独立高斯模拟基准 | p39–40（方向调谐与群体向量示意），p44（COM），p48–49（Fisher 信息与 Cramér–Rao 下界） |
| 扩展 E3：训练分布与泛化 | 噪声下崩溃是架构极限还是训练分布问题？核心结论对底图抽样与噪声概率分布形状是否稳健？ | 从零噪声增强训练 ResNet-20 对照、增强模型内部干净固定/重拟合探针、独立新底图池、均匀分布像素噪声 | L4 解码与噪声相关结论的外部效度检验；训练集外泛化边界 |

---

## 2. 生物概念与 ANN 对应：类比、假设失真及处理

把 CNN 激活直接当作“神经元发放率”是一种操作性类比。若不加辨析，生物实验中的隐含假设会在人工网络上失效。下表先给出本项目采用的精确定义与对应关系，并列出每一处主要失真及代码层面的处理规则。

| 生物神经科学概念 | 本项目中的 ANN 对应与数学定义 | 类比失真点 | 本项目的处理与口径 |
| --- | --- | --- | --- |
| 刺激 $s$ 与条件分布 $p(\mathbf r \mid s)$ | CIFAR-10 类别标签 $c\in\{0,\dots,9\}$（分类任务）或单张底图身份 $j$（刺激身份分析）或旋转角 $\theta\in[0,360)^\circ$（连续任务） | 生物实验常控制单一物理参数（如光栅方向、相干度），自然图像类别内部差异极大 | 同时区分三种自变量口径：`I(class; r)` 类别标签信息、`I(image_id; r)` 具体底图刺激身份信息、`r` 对连续角 $\theta$ 的响应曲线，不混用 |
| 一次试验（trial）与试次发放率 $r_i$ | 同一底图加一次独立像素噪声前向传播得到一次 trial；某单元的标量激活值作为该次试次的“发放率” | ANN 激活是连续实数且经 ReLU/BN，不是离散泊松脉冲计数；非线性缩放改变方差单位 | 避免把泊松 $F=\mathrm{Var}/\mathbb{E}[r]$ 当作无量纲常数直接比较，主要报告尺度无关的 $\mathrm{CV}^2=\mathrm{Var}/\mathbb{E}[r]^2$，Fano 仅作概念对照 |
| 神经元 | 卷积层 `relu`（stem 后）、`layer1`、`layer2`、`layer3` 输出特征图中随机抽取的 **512 个单空间位置单元**（固定坐标 $u=(c,h,w)$，由通道号和空间位置共同确定）；`pool` 层取 `fc` 输入的全部 **64 个通道** | 一个卷积通道在不同空间位置的感受野对应图像不同区域；而生物记录常按细胞分离单个感受野 | 单空间位置单元固定 $(c,h,w)$ 坐标追踪，保证跨 $\sigma$ 是**同一个空间感受野单元**；另计算各层通道空间平均 `gap_*`（`pool` 即 `gap_layer3`）与单点对比 |
| 调谐曲线（tuning curve） | 类别调谐：10 个类别的平均激活 $\mu_u(c)$；连续调谐：固定底图在角度 $\theta$ 下的平均激活 $\mu_u(\theta)$ 的傅里叶拟合 | 自然图像“类别”不是一维有序物理连续量，10 类横轴排列顺序不影响稀疏度但影响折线图视觉 | 稀疏度只用类均值集合计算；连续角度分析改用有序物理量旋转角 $\theta$，横轴是真实的环形连续坐标 |
| 心理物理阈值与神经测量阈值 $\sigma^*$ | 固定任务（猫 vs 狗）正确率达到 75% 时对应的输入像素噪声标准差 $\sigma$。$\sigma^*$ **越大越耐噪** | 若分类判据（criterion）随噪声自由漂移，正确率变化不代表感受性（discriminability）变化 | 分离 AUC/$d'$（判据无关）与 75% 正确率阈值 $\sigma^*$；固定判据与半 A 学阈值两种口径同时报告；底图划分半 A/半 B 避免赢家诅咒 |
| 心理测量曲线（psychometric curve）与神经测量曲线（neurometric curve） | 心理/行为参照曲线：网络 `logits`（`logit_cat - logit_dog` margin 或默认 `argmax`）判猫狗正确率随 $\sigma$ 变化；神经测量曲线：固定单神经元激活按阈值判决的正确率曲线 | 神经网络 `argmax` 是多类读出，不等同于只做猫狗两选的心理受试者 | 同时给出默认 `fc` argmax（固定判据）和 `logit_cat - logit_dog` margin（半 A 学阈值）两条网络参照曲线，明确标出各自判据规则 |
| 群体读出（decoding）与偏好刺激 $\theta_{\text{pref}}$ | 10 类线性 LogReg 探针、WTA（最大激活单元的偏好类别）、中心化偏好投票、泊松/高斯 MLE | 离散类别标签没有几何“圆心”，朴素 COM 对离散标签无自然定义；泊松 MLE 漏掉 $-\sum f_i$ 项会引入偏好偏差 | COM 类方法只用“基线扣减后的偏好投票”并写明离散标签无欧氏质心；连续角度任务使用圆环重心公式与环形误差 wrap；泊松 MLE 同时报告含与不含 $-f$ 项结果 |
| 信号相关 SC 与噪声相关 NC | 固定底图 $j$ 上跨试次均值构成调谐向量求 SC；同一底图 $j$ 内试次涨落跨单元相关系数再对成对有效底图取平均得到 NC | 用全数据集直接相关系数会把“刺激引起的共变”混入噪声相关 | SC 基于类均值向量相关，NC 先在每张底图内减去该底图跨试次均值再去相关，并按底图成对有效条件归一化 |
| Fisher 信息与 Cramér–Rao 下界（CRB） | 对角同方差高斯似然下 $I_F(\theta)=\sum_{u\in\text{act}} [\mu_u'(\theta)]^2/v_u$，$\mathrm{CRB}(\theta)=1/I_F(\theta)$ | 真实 ANN 激活噪声非高斯、跨单元相关、曲线拟合有误差；CRB 只约束局部无偏估计方差，不约束跳错峰的大偏差 | 用“独立高斯模拟 MLE 基准”检验 Fisher/CRB 实现自洽性，用“trial-shuffle 去相关基准”分离跨单元相关贡献，并报告绝对误差中位数与 $\lvert e\rvert>60^\circ$ 离群比例 |

---

## 3. 实验平台、底图互斥划分与统计推断协议

### 3.1 网络、权重与单元抽样

- **网络与权重**：采用 `chenyaofo/pytorch-cifar-models` 仓库固定提交 `{{get:cfg.MODEL_REVISION|raw}}` 的 CIFAR-10 预训练 ResNet-20。为保证严格可复现，加载完全离线（本地 torch hub 缓存），并在建模时核对权重文件 SHA-256 为 `{{get:meta.weight_sha256|raw}}`。该模型在正常 CIFAR-10 测试集全量 10,000 张上的干净 10 类准确率为 **{{get:na.clean_accuracy.full_cifar10_test_baseline|pct:2}}**，在本项目的干净抽取子集（2,000 张）上的准确率为 **{{get:basics.clean_accuracy_subset|pct:2}}**。
- **特征层与抽样单元**：`relu` 为初始卷积块后的激活（形状 `[16, 32, 32]`），`layer1`、`layer2`、`layer3` 为三个残差阶段输出（形状分别为 `[16, 32, 32]`、`[32, 16, 16]`、`[64, 8, 8]`）。在每个卷积层的全部 $C\times H\times W$ 个展平位置上，以固定随机种子 `unit_seed={{get:cfg.UNIT_SEED|int}}` **无放回随机抽取 {{get:cfg.N_UNITS_PER_LAYER|int}} 个 `(通道, 空间位置)` 单元**；`pool` 取全连接层 `fc` 输入的全部 {{get:cfg.N_POOL_UNITS|int}} 个通道（即 `layer3` 的全局平均池化 GAP）。活跃单元定义为干净前向下平均激活 $>10^{-4}$ 的单元，所有噪声档跟踪同一活跃单元集合。
- **内部随机掩码的传播**：所有前向记录 hook 在返回记录值的同时返回（必要时经过掩码缩放的）输出张量，确保注入的层内掩码**真实传播到下游残差块、GAP、`pool` 与 `logits`**，而不是只修改被记录的局部数组。

### 3.2 底图互斥划分（防止底图泄漏）

CIFAR-10 测试集每类 1,000 张，共 10,000 张。本项目按分层随机种子 `split_seed={{get:cfg.SPLIT_SEED|int}}` 将每类测试图划分为互不重叠的若干主池，并由代码断言各主池两两交集为空：

| 主池 | 每类数量 | 总张数 | 内部子划分与用途 |
| --- | --- | --- | --- |
| `clean`（干净池） | {{get:cfg.N_CLEAN_PER_CLASS|int}} | {{get:computed.clean_total_images|int}} | 细分为 `clean_train`（{{get:computed.clean_halfA_count|int}} 张，140 张/类）用于拟合干净固定线性读出、类别均值模板和干净固定阈值，与 `clean_val`（{{get:computed.clean_val_count|int}} 张，60 张/类）互不重叠 |
| `noisy`（主带噪评估池） | {{get:cfg.N_NOISY_PER_CLASS|int}} | {{get:computed.noisy_total_images|int}} | 每张底图在 8 个噪声档下各做 {{get:cfg.TRIALS_NOISY|int}} 次独立噪声试次；细分为半 A（{{get:computed.noisy_halfA_count|int}} 张，75 张/类，用于选代表单元、学阈值与重拟合权重）与半 B（{{get:computed.noisy_halfB_count|int}} 张，75 张/类，完全留出用于最终曲线、AUC、阈值与区间估计） |
| `rob`（独立稳健性池） | 150 | 1,500 | 全新未使用底图，仅在 4 个指定噪声档 $\{0.01,0.05,0.1,0.2\}$ 下测试（每档 20 次试次），检验结论是否依赖特定底图抽样 |
| `rot`（连续旋转池） | 2 | 20 | 全新未使用底图，每张旋转 36 个角度（$0^\circ$ 到 $350^\circ$，步长 $10^\circ$），每角度 30 次试次；奇数序号试次用于测试解码，偶数序号试次用于拟合调谐曲线 |

由程序直接从 `meta.json` 计算并核实的四个主池两两最大交集张数为 **{{get:computed.split_max_pairwise_overlap_images|int}} 张**（严格互斥）。各划分的 SHA-256 哈希记录于 `activations/meta.json` 的 `split_hashes` 字段。

### 3.3 像素噪声模型与跨噪声档配对设计

对值域在 $[0,1]$ 的原始图像张量 $\mathbf x$：

- **高斯像素噪声（主实验）**：$\mathbf x' = \mathrm{clip}(\mathbf x + \sigma \mathbf Z, 0, 1)$，其中 $\mathbf Z_{i,j,c} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal N(0,1)$。噪声主档位为 $\sigma\in\{0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4\}$（相对 $[0,1]$ 像素范围的标准差）。注意截断到 $[0,1]$ 使极端像素处的实际方差略小于 $\sigma^2$，这是图像物理取值约束的结果。
- **跨档配对**：噪声张量 $\mathbf Z$ 由只依赖 `(noise_seed, trial_index)` 的 CPU 随机数生成器按规范排序的底图顺序生成，再按批次位置索引。因此在**同一底图、同一 trial 序号下，所有 $\sigma$ 档位共享完全相同的 $\mathbf Z$**（噪声只按 $\sigma$ 线性缩放），消除了跨档比较时“换了一批随机噪声实现”带来的方差，实现严格的配对比较；噪声也与前向批大小和批内排列顺序无关。
- **均匀像素噪声（稳健性对照）**：$\mathbf x' = \mathrm{clip}(\mathbf x + \sqrt{3}\,\sigma \mathbf U, 0, 1)$，其中 $\mathbf U \sim U(-1,1)$，使截断前均匀噪声标准差同样等于 $\sigma$。因为标准差 $\sqrt{3}\sigma$ 与方差 $3\sigma^2$ 的换算使均匀噪声与 $\sigma$ 的高斯噪声在截断前具有**相同标准差**，二者可直接在相同 $\sigma$ 下对比。
- 所有加噪图像在送入网络前按 CIFAR-10 通道均值与标准差做标准化（精确预处理常数记录于 `activations/meta.json` 的 `mean` 与 `std` 字段）。

### 3.4 统计推断与防过拟合纪律

1. **判据学习与评估分离**：半 A 学出的阈值或分类器权重，只在从未参与学习的半 B 底图上测试正确率、AUC、ROC 与阈值区间。代表单神经元 #{{get:sdt.best_unit_selected_on_halfA.unit_index|int}} 仅按**半 A** 在 $\sigma=0.02$ 的 ROC AUC 从偏好猫或狗的候选单元中选出，#{{get:sdt.median_perf_unit_selected_on_halfA.unit_index|int}} 仅按半 A 总体正确率最接近中位数选出，均不利用半 B 表现。
2. **按底图分组的交叉验证（GroupKFold）**：所有重拟合探针与 trial-shuffle 解码评估按底图 `GroupKFold` 划分（10 类主探针与 shuffle 分析为 **3 折**，受控相关强度插值模拟为 **{{get:cfg.CORR_CV_FOLDS|int}} 折**）。`StandardScaler` 均值与方差、LogReg 权重、高斯均值/方差模板都**只在训练折内部估计**，杜绝测试折信息泄漏。
3. **试次相关下的有效拟合样本量**：同一底图的多次噪声试次高度相关。为避免 LogReg 把同一图像的重复试次当成大量独立样本导致过拟合，主 10 类重拟合 LogReg 在训练折中每张底图只取前 **4 个**试次拟合（高斯重拟合估计均值/方差取前 **10 个**试次），而在**留出测试折的全部试次**上评估单试次正确率。
4. **正则化系数事先固定**：干净固定 LogReg 使用 `C={{get:cfg.LR_C_CLEAN|num:1}}`（`StandardScaler` 后 `lbfgs`，`max_iter` 上限内自动重试；全部主实验最终 `ConvergenceWarning` 数为 **{{get:dec.n_nonconverged_fits_total|int}}**）；带噪重拟合 LogReg 使用 `C={{get:cfg.LR_C_NOISY|num:1}}`（事先指定，未在测试集调参）；trial-shuffle 交叉验证固定使用 `C={{get:noise.shuffle_cv.C|num:1}}`。全部重拟合 LogReg 拟合的非收敛警告总数在各自 JSON 中记录，均为 0。
5. **置信区间的独立单元是“底图”而不是“试次”**：同一底图的 30 个试次共享底图内容，不能当作 $1500\times30$ 个独立样本计算标准误。准确率差值的 95% 区间采用两种按底图配对的方法并在文中标明：
   - **底图级配对 bootstrap（1,000 次重抽样）**：每次有放回抽取底图、保留每张图全部试次，计算各方法在该底图上的平均正确率差值（用于 RQ3 主探针表）；
   - **底图级配对 $t$ 区间**（用于 shuffle、内部噪声与 M10-D 配对差值）：对每张底图的“打乱−原始”（或“增强−基线”）平均正确率差值序列做配对 $t$ 区间（$n$ 为底图数）。在 shuffle 分析中，每张底图的差值先在 6 次随机单元子集抽样和 2 次独立 shuffle 重复上取平均，因此该区间刻画的是**对底图抽样的泛化不确定性**，不含单元子集抽样本身的变异（单元子集方差通过 6 次平均压小但不宣称已估计）。
   - **阈值 $\sigma^*$ 的 95% 区间**：对半 B 留出底图按类别分层分为 10 个不重叠组，做无放回删除一组的 **10 组 jackknife**，在对数噪声轴 $\log_{10}\sigma$ 上插值求 $\sigma^*$ 后映射回线性 $\sigma$ 尺度，用 $t_{9}$ 分位数构造区间。若某条曲线在最小噪声档 $\sigma=0.01$ 已低于 75%，则明确标记“最小噪声档已低于 75%”，**不做外推插值**。
6. **插值规则**：固定曲线求 $\sigma^*$ 时，在 $\log_{10}\sigma$ 轴上对跨越 75% 正确率目标线的相邻档位做线性插值，要求两端点严格跨过目标线，不在阈值平台区做外推。

### 3.5 计算环境与实测运行耗时

全部激活提取、噪声增强训练与高斯协方差前向在共享 GPU 服务器（`{{get:meta.gpu_name|raw}}`）上完成；数值分析与交叉验证在 CPU 上以**强制单线程 BLAS**（`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`）运行。采用单线程 BLAS 配合基于 `spawn` 的独立进程池（只向 worker 传递 `.npy` 磁盘路径与 `mmap_mode='r'` 共享内存映射，不传递大数组 pickle、不继承父进程 BLAS 锁）避免了共享服务器上多线程 BLAS 自旋等待和 `fork` 锁继承死锁，同时保证数值归约顺序确定。

| 环境或阶段 | 实测值与说明 |
| --- | --- |
| Python / PyTorch / TorchVision | Python {{get:meta.python_version|raw}}，PyTorch {{get:meta.torch_version|raw}}，torchvision `0.23.0+cu128` |
| NumPy / scikit-learn / SciPy / Matplotlib | NumPy {{get:meta.numpy_version|raw}}，scikit-learn {{get:meta.sklearn_version|raw}}，SciPy `1.13.1`，Matplotlib `3.9.4` |
| 噪声增强训练耗时 | 160 个 epoch 在 RTX 5090 上实测用时 {{get:traindone.total_seconds|num:1}} 秒（最终 epoch `train_loss={{get:train_last.train_loss|num:3}}`、`train_acc={{get:train_last.train_acc|pct:1}}`，5,000 张内部验证图干净正确率 {{get:train_last.val_clean_acc|pct:2}}、$\sigma=0.1$ 正确率 {{get:train_last.val_s01_acc|pct:2}}） |
| 正式一键分析全流程耗时 | `python src/run_all.py --skip-extract --skip-train`（串行执行全部 10 个分析脚本 + 生成全部 Markdown 表）实测总用时 **{{get:runall.total_seconds|num:1}} 秒**（单脚本最慢的是 8 个噪声档 × 5 层交叉验证探针，约 134 秒），所有分析结果与图在相同单线程 BLAS 条件下由同一套最终代码生成 |

---

## 4. RQ1 编码基础：调谐轮廓、稀疏度、静默与试次变异

### 4.1 两个核心指标：类别均值稀疏度 vs 单图零激活比例

对单元 $u$，记其在第 $c$ 类干净图像上的平均激活为 $\bar r_u(c)$（$c=1,\dots,10$）。本项目把**类别均值稀疏度（lifetime sparseness of class means）**定义为 Treves–Rolls 型参与率指标：

$$S_u = 1 - \frac{\left(\sum_{c=1}^{10} \bar r_u(c)\right)^2}{10 \sum_{c=1}^{10} \bar r_u(c)^2}.$$

$S_u \in [0,1]$：当 10 个类别的平均激活完全相等时 $S_u=0$（类均值轮廓完全平坦）；当只有单一类别有非零均值响应时 $S_u=1$。它衡量的是**类均值轮廓在类别维度上的集中程度**，而不是单张图片上的发放状态。

与之相对，**单图精确零激活比例** $\mathrm{ZeroFrac}_u = \frac{1}{N_{\text{clean}}}\sum_{j} \mathbf 1[r_u(\mathbf x_j)=0]$ 衡量 ReLU 非线性在**单张自然图像前向**中把该单元压到 0 的频率。二者反映完全不同的机制：一个单元可以在大多数单图上因 ReLU 截断而静默，但在少数强烈驱动它的图像上产生很高激活，从而使类均值轮廓依然具有非零集中度。

![Fig 1. 各层分位数与最大稀疏度参考单元的类别调谐曲线](figures/fig01_tuning_typical.png)

![Fig 2. 类别均值稀疏度分布与单图零激活比例](figures/fig02_sparseness_and_zeros.png)

{{table:basics_sparseness_cv}}

从表和图可以直接读出三个层次分明的结论：

1. **类别均值稀疏度沿深度显著上升**：中位数从 `relu`（stem）的 {{get:basics.clean_sparseness.relu.s_class_median|num:4}}、`layer1` 的 {{get:basics.clean_sparseness.layer1.s_class_median|num:4}}、`layer2` 的 {{get:basics.clean_sparseness.layer2.s_class_median|num:4}}，跃升到 `layer3` 的 **{{get:basics.clean_sparseness.layer3.s_class_median|num:3}}**（四分位区间 {{get:basics.clean_sparseness.layer3.s_class_q1|num:3}}–{{get:basics.clean_sparseness.layer3.s_class_q3|num:3}}）与 `pool` 的 {{get:basics.clean_sparseness.pool.s_class_median|num:3}}。图 1 刻意选取靠近 $S$ 的 25%、50%、75% 分位数的“典型单元”（并附 1 个最大 $S$ 参考列），避免了只挑最极端尖峰单元造成的“浅层也很尖”的视觉误导——浅层中位单元 $S$（`relu` {{get:basics.clean_sparseness.relu.s_class_median|num:3}}、`layer1` {{get:basics.clean_sparseness.layer1.s_class_median|num:3}}）的类均值曲线确实很平坦，而 `layer3` 和 `pool` 的典型单元表现出鲜明的偏好类别与多峰结构。
2. **单图零激活比例与 $S$ 不呈单调对应**：单图精确零激活比例在 `relu` 为 {{get:basics.clean_sparseness.relu.zero_fraction_clean_mean|pct:1}}、`layer1` 为 {{get:basics.clean_sparseness.layer1.zero_fraction_clean_mean|pct:1}}、`layer2` 升至 {{get:basics.clean_sparseness.layer2.zero_fraction_clean_mean|pct:1}}、`layer3` 为 {{get:basics.clean_sparseness.layer3.zero_fraction_clean_mean|pct:1}}，而在 `pool` 降到 **{{get:basics.clean_sparseness.pool.zero_fraction_clean_mean|pct:1}}**。原因很清楚：`pool` 是对 `layer3` 在 $8\times8=64$ 个空间位置上做平均，即使每个位置上很多单元为 0，64 个位置的非负激活平均后几乎不再为精确 0。因此，“深层更稀疏”若指单图 ReLU 零发放，在 `pool` 层并不成立；稀疏度随深度上升主要体现在**类均值调谐轮廓的集中化**上。

### 4.2 尺度无关的试次变异：为什么用 $\mathrm{CV}^2$ 而不是直接用 Fano factor

课件 L4 第 7 页用泊松过程（Fano factor $F=\mathrm{Var}/\mathrm{mean}=1$）作为参照讨论真实神经元方差随均值的变化。对 CNN 连续激活而言，$F$ 的数值依赖于激活的标量单位（若把某层所有激活乘以常数 $a$，均值不变地放大 $a$ 倍而方差放大 $a^2$ 倍，$F$ 随之放大 $a$ 倍）。因此跨层比较变异性时，本项目主用**尺度无关的相对变异平方**：

$$\mathrm{CV}^2_u(\sigma) = \frac{\frac{1}{N}\sum_{j=1}^{N} \mathrm{Var}_{t=1,\dots,T}\big(r_{u,j,t}(\sigma)\big)}{\left[\frac{1}{N}\sum_{j=1}^{N} \left(\frac{1}{T}\sum_{t=1}^{T} r_{u,j,t}(\sigma)\right)\right]^2},$$

其中分子是先对每张底图求跨试次方差（无偏估计 `ddof=1`）再对底图取平均，分母是“该底图的试次均值”再对底图平均后平方，不随激活整体缩放改变。

同时报告一个跨底图方差与试次方差的比值指标：$R_{\mathrm{SN}}(\sigma) = \mathrm{median}_{u}\Big[\mathrm{Var}_{j}\big(\mu_{u,j}(\sigma)\big) / \overline{v}_u(\sigma)\Big]$，其中分子 $\mathrm{Var}_j(\mu_{u,j})$ 是**试次平均激活在不同底图之间的方差**（同时包含类别间信号差异、同类不同底图个体差异以及残留的试次噪声方差 $\overline{v}/T$），分母是单试次内方差均值。它衡量“换一张底图引起的平均激活变化”相对于“同一底图换一批噪声试次引起的波动”有多大。

![Fig 3. 各层单空间位置与 GAP 特征的 CV² 随噪声水平变化](figures/fig03_cv2_vs_sigma.png)

![Fig 4. 跨底图均值方差与试次噪声方差之比](figures/fig04_signal_noise_variance_ratio.png)

{{table:basics_gap_cv}}

主要结果：

- **单空间位置单元的试次相对涨落在中间深层最大**：在 $\sigma=0.1$ 时，五个层单点单元的 $\mathrm{CV}^2$ 中位数分别为 `relu` {{get:basics.cv2_by_sigma.single.relu.median.4|num:3}}、`layer1` {{get:basics.cv2_by_sigma.single.layer1.median.4|num:3}}、`layer2` **{{get:basics.cv2_by_sigma.single.layer2.median.4|num:3}}**、`layer3` **{{get:basics.cv2_by_sigma.single.layer3.median.4|num:3}}**、`pool` {{get:basics.cv2_by_sigma.single.pool.median.4|num:3}}。`layer2` 与 `layer3` 典型单元的 $\mathrm{CV}^2$ 中位数均超过 1，意味着其跨试次方差已大于平均激活的平方（即试次标准差超过平均激活本身），说明在 $\sigma=0.1$ 的外部像素扰动下，单个深层空间位置单元的响应涨落非常剧烈。
- **空间平均（GAP / `pool`）显著压低相对涨落**：`pool`（即 `gap_layer3`，64 通道空间均值）在 $\sigma=0.1$ 的 $\mathrm{CV}^2$ 中位数只有单点 `layer3` 的 **{{get:computed.pool_cv2_at_01_over_layer3_single_cv2|num:3}}** 倍（{{get:basics.cv2_by_sigma.single.pool.median.4|num:3}} 对 {{get:basics.cv2_by_sigma.single.layer3.median.4|num:3}}）。更浅层的 GAP 因为空间尺寸更大（$32\times32=1024$ 或 $16\times16=256$ 个位置做平均），$\mathrm{CV}^2$ 中位数在 $\sigma=0.1$ 时仅为 `gap_relu` {{get:basics.cv2_by_sigma.gap.gap_relu.median.4|num:4}}、`gap_layer1` {{get:basics.cv2_by_sigma.gap.gap_layer1.median.4|num:4}}、`gap_layer2` {{get:basics.cv2_by_sigma.gap.gap_layer2.median.4|num:4}}。空间汇聚本身就是网络内建的第一道“降噪池化”机制。
- **跨底图方差/试次方差比随噪声升高单调下滑**：以 `layer3` 单点为例，该比值中位从 $\sigma=0.01$ 的 {{get:basics.signal_to_noise_variance_ratio.single.layer3.0|num:2}} 下降到 $\sigma=0.05$ 的 {{get:basics.signal_to_noise_variance_ratio.single.layer3.3|num:2}}、$\sigma=0.1$ 的 **{{get:basics.signal_to_noise_variance_ratio.single.layer3.4|num:3}}**、$\sigma=0.2$ 的 {{get:basics.signal_to_noise_variance_ratio.single.layer3.5|num:3}}（在 $\sigma=0.1$ 已小于 1，意味着单试次噪声方差已超过跨底图平均响应的变化方差）。与之相比 `pool` 在 $\sigma=0.1$ 仍保持 {{get:basics.signal_to_noise_variance_ratio.single.pool.4|num:3}}。这为后文“单神经元在噪声下快速失效、而网络通过空间与通道汇聚仍能维持一段时间”提供了直接的物理基础。

---

## 5. RQ2 信号检测论：单神经元与网络行为的神经测量 / 心理测量比较

### 5.1 分析框架：感受性、判据与阈值分离

信号检测论（SDT，课件 L4 第 12–22 页）把一次二选一判断分解为两个独立成分：

- **感受性（sensitivity / discriminability）**：两类试次在决策变量分布上的分离程度，用与判据位置无关的 **ROC 曲线下面积 AUC** 衡量（随机取一个 cat 试次得分高于随机取一个 dog 试次得分的概率）。在等方差二项高斯模型下，$d'=\sqrt{2}\,\Phi^{-1}(\mathrm{AUC})$（课件 L4 第 22 页定义 $d'$ 为均值差除以标准差；$\Phi^{-1}$ 为标准正态分位数函数）。AUC 本身不做高斯假设，因此本文以 AUC 为主指标、$d'$ 换算值为辅助参照。
- **判据（criterion）**：把连续得分判为 cat 的阈值 $t$，或网络默认的全连接层 `argmax`（等价于在特定 margin 上取固定偏置 0 并与其他 8 类竞争）。判据变化会改变命中率与虚报率，但不应改变真实感受性（ROC 曲线位置）。

本项目在猫（类别索引 `{{get:cfg.PAIR_CAT_DOG.0|int}}`）vs 狗（类别索引 `{{get:cfg.PAIR_CAT_DOG.1|int}}`）2AFC 任务上评估四类读出：

1. **网络默认 `fc` argmax**：比较 `logit_cat` 与 `logit_dog` 谁大（固定判据）；
2. **网络 logit margin**：得分 $m=\mathrm{logit}_{\text{cat}}-\mathrm{logit}_{\text{dog}}$，阈值 $t$ 在半 A 带噪数据上按最大化平衡正确率（Youden's $J$）选出，应用到半 B；
3. **单神经元激活**：`layer3` 单元激活按半 A 学得的阈值判决（dog 偏好的单元分数乘以 $-1$ 使高分统一朝向 cat）；
4. **2AFC 线性 LogReg 读出**（输入特征取 `pool` 或 `layer3` 全部活跃单元，只用半 B 中真实标签为 cat 或 dog 的试次训练或测试）：分为“干净 `clean_train` 训练后权重与判据完全固定”与“半 A 带噪数据重拟合权重并在半 A 学阈值”两种。

阈值 $\sigma^*$ 定义为半 B 正确率曲线下降到 **75%** 时对应的噪声标准差 $\sigma$（2AFC 随机猜测水平为 50%，75% 对应 50% 随机线与 100% 满分之间的 halfway 点，是心理物理学常用阈值判据）。**注意方向：$\sigma^*$ 越大，说明能承受越大的噪声才跌到 75%，因此越大越抗噪。**

半 A/半 B 划分下，半 B 共 {{get:computed.noisy_halfB_count|int}} 张底图（每类 75 张），其中真实标签为猫或狗的各 75 张、共 150 张底图进入猫狗 2AFC 评估（每张 30 个试次，两类完全均衡）；半 A 的对应结构相同（猫狗各 75 张）。全部 512 个 `layer3` 单元中，干净类均值偏好类别为 cat 或 dog 的候选单元共有 **{{get:sdt.n_catdog_preferring_layer3_units|int}} 个**。为避免“在测试集挑出最强单元再报告它”的赢家诅咒（winner's curse），代表单元 **#{{get:sdt.best_unit_selected_on_halfA.unit_index|int}}**（偏好类别：{{get:sdt.best_unit_selected_on_halfA.pref_class|raw}}）只在半 A 的 $\sigma=0.02$ 档按 AUC 最高选出（半 A AUC = {{get:sdt.best_unit_selected_on_halfA.auc_on_halfA_at_sigma002|num:3}}），随后在完全未参与挑选的半 B 上评估；中位表现固定代表单元 **#{{get:sdt.median_perf_unit_selected_on_halfA.unit_index|int}}**（偏好类别：{{get:sdt.median_perf_unit_selected_on_halfA.pref_class|raw}}）按半 A 在 $\sigma=0.02$ 总体正确率最接近跨单元中位数选出（半 A 该正确率为 {{get:sdt.median_perf_unit_selected_on_halfA.halfA_overall_pc_at_sigma002|pct:2}}），同样在半 B 独立评估。

### 5.2 ROC、AUC 与 $d'$：感受性随噪声的衰减

![Fig 5. 半 A 选出代表单元的半 B ROC 曲线与各读出 AUC 随噪声变化](figures/fig05_roc_auc_sdt.png)

{{table:sdt_aucs}}

主要观察：

- **判据无关的 AUC 随 $\sigma$ 单调平滑下降，排除了“阈值没调好”的解释**。网络 logit margin 的半 B AUC 在 $\sigma=0.01$、$0.05$、$0.1$ 分别为 **{{get:sdt.auc_curves.net_margin.0|num:3}}**、**{{get:sdt.auc_curves.net_margin.3|num:3}}**、**{{get:sdt.auc_curves.net_margin.4|num:3}}**；重拟合 layer3 线性读出对应 AUC 也很接近网络 margin（$\sigma=0.05$ 时 {{get:sdt.auc_curves.lr_refit_layer3.3|num:3}}）。这说明低中噪声下网络内部保留了相当好的猫狗线性可分性，行为正确率的高低很大程度上取决于判据是否放在正确的位置。
- **代表高 AUC 单元与典型单元的差距很大**：代表单元 #{{get:sdt.best_unit_selected_on_halfA.unit_index|int}} 的半 B AUC 在 $\sigma=0.01$ 为 {{get:sdt.auc_curves.unit_rep.0|num:3}}（高于一半以上普通单元，$d'$ 达约 2 以上），但到 $\sigma=0.1$ 也回落到 {{get:sdt.auc_curves.unit_rep.4|num:3}}（接近随机水平 0.5）。而偏好猫或狗的 127 个单元的**中位 AUC**（见 `auc_curves.unit_pop_median` 数据源与图 5B 灰虚线：$\sigma=0.01$ 时为 {{get:sdt.auc_curves.unit_pop_median.0|num:3}}）显著低于网络 margin（{{get:sdt.auc_curves.net_margin.0|num:3}}）。说明网络的高感受性来自**大量单元判决的加权整合**，而不是某一个“超级神经元”独自完成。

### 5.3 心理测量 vs 神经测量阈值与判据漂移

![Fig 6. 猫狗任务留出半 B 正确率曲线：噪声适配判据（A）与干净固定判据（B）](figures/fig06_neurometric_psychometric.png)

{{table:sdt_sigma_thresholds}}

{{table:sdt_pc_table}}

关于图 6 和阈值表，必须强调四条精确事实（全部直接由半 B 曲线数组与阈值计算得出）：

1. **默认 `argmax` 判据发生剧烈漂移，不能把 `net_default_pc` 的暴跌全当成“分辨力丧失”**。图 6B 黑线（网络默认 fc 判据）在 $\sigma=0.01$ 时正确率为 {{get:sdt.thresholds.net_default_pc.pc_curve.0|pct:1}}，到 $\sigma=0.05$ 降到 {{get:sdt.thresholds.net_default_pc.pc_curve.3|pct:1}}、$\sigma=0.1$ 降到 {{get:sdt.thresholds.net_default_pc.pc_curve.4|pct:1}}，对应 $\sigma^*={{get:sdt.thresholds.net_default_pc.sigma_star|num:4}}$（95% CI {{get:sdt.thresholds.net_default_pc.ci95|ci:4}}）。但与此同时，类均衡判猫比例（真猫试次被判为猫的比例与真狗试次被误判为猫的比例各占 50% 的平均）从 $\sigma=0.01$ 的 **{{get:sdt.network_default_frac_predict_cat.0|pct:1}}** 一路攀升到 $\sigma=0.05$ 的 {{get:sdt.network_default_frac_predict_cat.3|pct:1}}、$\sigma=0.1$ 的 **{{get:sdt.network_default_frac_predict_cat.4|pct:1}}**、$\sigma=0.2$ 的 {{get:sdt.network_default_frac_predict_cat.5|pct:1}}。在真值猫狗各半的样本上无偏判据对应约 50% 的判猫比例；升至 {{get:sdt.network_default_frac_predict_cat.4|pct:1}} 说明噪声使判别分数分布相对固定判猫门槛整体偏向猫一侧，大量 dog 试次被误判为 cat。在 SDT 语言里，这是判据偏移与感受性下降的叠加，而非纯粹 $d'$ 降到 0（对比之下，同一 $\sigma=0.05$ 网络 margin AUC 仍高达 {{get:sdt.auc_curves.net_margin.3|num:3}}，半 A 学阈值后的正确率仍有 {{get:sdt.thresholds.net_margin_learnA_pc.pc_curve.3|pct:1}}）。
2. **在半 A 重新学判据后，网络 margin 的 $\sigma^*$ 提升到 {{get:sdt.thresholds.net_margin_learnA_pc.sigma_star|num:4}}**（95% CI {{get:sdt.thresholds.net_margin_learnA_pc.ci95|ci:4}}）。噪声重拟合 pool 线性读出（权重与阈值都在半 A 学）的 $\sigma^*$ 最高，为 **{{get:sdt.thresholds.lr_refit_pool_pc.sigma_star|num:4}}**（95% CI {{get:sdt.thresholds.lr_refit_pool_pc.ci95|ci:4}}），但其阈值曲线在噪声档间存在一定非单调波动（见 `pc_curve` 原始数组），因此区间较宽，解读时应以留出测试的曲线整体趋势和 AUC 共同参照。干净固定 LogReg 在 pool 和 layer3 上的 $\sigma^*$ 分别为 {{get:sdt.thresholds.lr_clean_pool_pc.sigma_star|num:4}} 和 {{get:sdt.thresholds.lr_clean_layer3_pc.sigma_star|num:4}}，重拟合 layer3 的 $\sigma^*$ 为 {{get:sdt.thresholds.lr_refit_layer3_pc.sigma_star|num:4}}（CI {{get:sdt.thresholds.lr_refit_layer3_pc.ci95|ci:4}} 与干净固定重叠），说明 **layer3 重拟合对 2AFC 阈值的改善不如 pool 重拟合稳定，不能一概而论说“重拟合必然大幅提升”**。
3. **单神经元的曲线与阈值严格同源**：表中代表单元 #{{get:sdt.best_unit_selected_on_halfA.unit_index|int}} 在两种判据口径下阈值一致且都低于网络——半 A 学阈值口径 $\sigma^*={{get:sdt.thresholds.unit_rep_learnA_pc.sigma_star|num:4}}$（95% CI {{get:sdt.thresholds.unit_rep_learnA_pc.ci95|ci:4}}），干净固定阈值口径 $\sigma^*={{get:sdt.thresholds.unit_rep_cleanfix_pc.sigma_star|num:4}}$（95% CI {{get:sdt.thresholds.unit_rep_cleanfix_pc.ci95|ci:4}}），约为网络 margin（半 A 学阈值）$\sigma^*$ 的六成。
4. **典型（中位表现）固定单神经元在最小噪声档就低于 75%，不能给出可插值的 $\sigma^*$**。图 6A 中红色菱形实线是固定单元 #{{get:sdt.median_perf_unit_selected_on_halfA.unit_index|int}} 自身的半 B 曲线（$\sigma=0.01$ 时正确率为 {{get:sdt.thresholds.unit_medfixed_learnA_pc.pc_curve.0|pct:2}}），蓝灰虚线是 127 个猫狗偏好固定单元平均后的期望曲线（$\sigma=0.01$ 时为 {{get:sdt.thresholds.unit_pop_mean_learnA_pc.pc_curve.0|pct:2}}）——两条曲线都**从 $\sigma=0.01$ 起就低于 75% 阈值线**。表中对它们如实报告“最小噪声档已低于 75%”（不外推）。这也提醒一个重要的统计陷阱：若对每张图先跨单元取“当图中位单元的正确率”再对图求平均，会得到 $\sigma=0.01$ 时高达 {{get:sdt.thresholds.unit_pop_median_learnA_pc.pc_curve.0|pct:1}} 的数值，但那是**随图片更换身份的虚拟统计量**（在图 A 上高分的 64 个单元和在图 B 上高分的 64 个单元不是同一批），并不是任何一个固定神经元或固定解码器的真实曲线。本项目在阈值估计中只采用**固定单元自身曲线**或**跨单元平均曲线**，保证曲线与阈值严格同源。

![Fig 7. 全层逐单元阈值散点与比值分布：同一判据规则下单元与网络对比](figures/fig07_threshold_scatter_ratio.png)

### 5.4 全层逐单元配对类别任务比较：公平控制任务难度后的结论

单独比较猫狗 2AFC 有一个潜在争议：很多 `layer3` 单元的偏好类别根本不是猫或狗（512 个单元中只有 127 个偏好猫或狗），让它们硬做猫狗区分相当于让“只对汽车/卡车敏感”的单元做不擅长的任务。为此，本项目做了第二层**逐单元配对类别对（pair-matched）比较**：对每个干净偏好类别 $p\ne n$（其中 $p$ 为该单元类均值最高的类别，$n$ 为类均值最低的类别）的单元，在**该单元自己的“$p$ vs $n$ 判别任务”**上测量单单元 $\sigma^*$；同时让**网络在同一个 $(p,n)$ 类别对上**用 `logit_p - logit_n` margin（按同一判据学习规则）测量对应的网络 $\sigma^*$，再逐单元计算比值 $\sigma^*_{\text{unit}} / \sigma^*_{\text{net}}$。

{{table:sdt_allunits_threshold}}

因为每个单元对应的任务类别对 $(p,n)$ 不同，网络在不同类别对上的 $\sigma^*$ 也不同（表中的“网络 σ* 中位”是这 488/483 个配对类别对网络 σ* 的中位数，不是猫狗单一类别的网络 σ*），**逐单元先算比值再取中位数**是最公平的汇总口径。结果非常稳健：

- **半 A 学判据规则（两边都允许按当前噪声在半 A 重新学阈值）**：512 个单元中有 {{get:sdt.all_units_thresholds.halfA_learned.n_measurable_both|int}} 个单元与对应网络曲线都满足阈值可测条件；其中 **{{get:sdt.all_units_thresholds.halfA_learned.frac_unit_sigma_less_than_net|pct:1}}** 的单元 $\sigma^*$ 低于网络，单元/网络比值中位数为 **{{get:sdt.all_units_thresholds.halfA_learned.median_unit_over_net_ratio|num:3}}**（IQR {{get:sdt.all_units_thresholds.halfA_learned.q1_ratio|num:3}}–{{get:sdt.all_units_thresholds.halfA_learned.q3_ratio|num:3}}），等价地网络/单元比值中位为 **{{get:sdt.all_units_thresholds.halfA_learned.median_net_over_unit_ratio|num:2}}**（网络能承受约 2.2 倍于单神经元的噪声强度）。
- **干净固定判据规则（阈值在干净集学好后两边都不随噪声调整）**：双可测单元 {{get:sdt.all_units_thresholds.clean_fixed.n_measurable_both|int}} 个中，**{{get:sdt.all_units_thresholds.clean_fixed.frac_unit_sigma_less_than_net|pct:1}}** 的单元 $\sigma^*$ 低于网络，比值中位 **{{get:sdt.all_units_thresholds.clean_fixed.median_unit_over_net_ratio|num:3}}**（网络/单元中位比值 {{get:sdt.all_units_thresholds.clean_fixed.median_net_over_unit_ratio|num:2}}）。少数比值大于 1 的单元（图 7 下排散点中位于对角线上方的点）客观存在，所以干净固定口径下我们如实写“{{get:sdt.all_units_thresholds.clean_fixed.frac_unit_sigma_less_than_net|pct:1}}”而不写“全部”。

### 5.5 与 Britten et al. (1992) MT 经典结论的对照

课件 L4 第 23–31 页展示了 Britten、Shadlen、Newsome 与 Movshon（*J. Neurosci.*, 1992）的经典实验：猕猴 MT 区在随机点运动相干度任务中的**神经测量阈值与心理物理阈值散布接近对角线**，第 31 页标题直接概括为 “Single Neuron’s Performance Matches Behaviour”。其通常的解释是：当任务刺激接近感觉阈值时，行为表现主要受限于单个或少数局部感觉神经元的信噪比与试次噪声相关，下游读出无法从单神经元之外“凭空”获得多得多的独立信息。

本项目在 ResNet-20 上得到的方向**恰好相反**（干净固定与半 A 学阈值两种口径下，网络/单元 $\sigma^*$ 比值中位数分别为 {{get:sdt.all_units_thresholds.clean_fixed.median_net_over_unit_ratio|num:2}} 和 {{get:sdt.all_units_thresholds.halfA_learned.median_net_over_unit_ratio|num:2}}）。这一差异有清晰的结构与任务根源，恰好说明“ANN 类比生物”在哪些条件下成立、在哪些条件下失效：

- **读出架构不同**：MT 的心理物理行为本身被认为接近“小池神经元读出”（受限于局部池大小、相关噪声与固定生理通路），而本项目的“行为参照”是一个在全 64 维 `pool` 特征上用全部训练集监督学习得到的 `fc` 分类器，它直接对所有特征通道做**最优加权线性组合与超平面求和**，立刻享受了跨通道空间汇聚与多特征冗余；单神经元则只保留一个标量投影。
- **噪声类型与生态性不同**：Britten 实验中的 coherence 是**控制感觉刺激内部信噪比的物理参数**（信号与噪声点共享视觉运动加工通道，符合 MT 神经元的调谐特性）；而加在图像像素上的高斯噪声对预训练基线而言是**训练时从未见过的分布外（OOD）外部扰动**（第 10 节给出同架构噪声训练后的对照）。不同单元的类均值偏好方向在这种外部扰动下受到部分共同平移，但各自权重向量可以将未受扰动的特征方向解耦出来。
- **结论边界**：这一结果不能被过度解读为“人工网络比生物大脑更高级”，而应精确表述为：**在一个监督训练、具有强汇聚读出结构的判别网络中，面对非生态像素噪声时，群体加性读出相对单神经元具有显著冗余优势；若要让网络表现接近单神经元阈值（Britten 模式），需要读出通路受限、或噪声结构沿读出判别方向高度相关**——第 7、8 节的噪声相关实验恰好展示了相关结构如何把群体冗余“抵消”掉一部分。

---

## 6. RQ3 群体解码与互信息：读出失配、模板模型与信息保留

### 6.1 三层读出对照设计：固定网络 `logits`、干净固定探针与噪声重拟合探针

要判断“带噪后行为准确率暴跌”究竟是因为**内部表征里的类别信息本身被破坏**，还是因为**原网络的固定 `fc` 读出权重不再适配带噪激活分布**，最经典的对照思路是训练一个外部解码器从内部层激活直接读出刺激，并比较**权重是否允许在带噪数据上重学**。本项目对每一噪声档 $\sigma$ 和五个特征层（`relu`、`layer1`、`layer2`、`layer3`、`pool`）并行评估以下方法：

1. **网络固定 `logits`**：原预训练网络 `logits.argmax()` 的 10 类单试次正确率（参照基准，权重从不改变）；
2. **干净训练固定 LogReg 探针（clean-fixed）**：只用 `clean_train`（1,400 张干净底图、每类 140 张）拟合 `StandardScaler + LogisticRegression(C={{get:cfg.LR_C_CLEAN|num:1}})`，之后在带噪底图上完全固定权重和截距进行预测；
3. **噪声重拟合 LogReg 探针（noise-refit CV）**：在每个噪声档内部，对主带噪评估池（1,500 张底图 × 30 试次）做 **3 折 `GroupKFold`**（按底图分折），在训练折带噪数据上重新学习 `StandardScaler` 与 `LogisticRegression(C={{get:cfg.LR_C_NOISY|num:1}})`，在留出折底图的全部 30 个试次上测试；报告的是跨 3 折拼合后的留出预测正确率（不重拟合权重在测试折上直接评估）。

先给一个干净条件下的基准事实：在干净前向的 2,000 张图像上，单层线性 LogReg 探针（在 `clean_train` 1,400 张上拟合、在全部 2,000 张上计算，含拟合内样本，故记为**样本内拟合准确率而非交叉验证泛化率**）的正确率为 `relu` {{get:dec.by_layer.relu.clean_pass_lr_probe_acc|pct:1}}、`layer1` {{get:dec.by_layer.layer1.clean_pass_lr_probe_acc|pct:1}}、`layer2` {{get:dec.by_layer.layer2.clean_pass_lr_probe_acc|pct:1}}、`layer3` **{{get:dec.by_layer.layer3.clean_pass_lr_probe_acc|pct:1}}**、`pool` {{get:dec.by_layer.pool.clean_pass_lr_probe_acc|pct:1}}。可以看到 `layer3` 的线性可分性（拟合准确率 {{get:dec.by_layer.layer3.clean_pass_lr_probe_acc|pct:1}}）甚至略高于 `pool` 的对应探针（{{get:dec.by_layer.pool.clean_pass_lr_probe_acc|pct:1}}）和全测试集干净行为（{{get:na.clean_accuracy.full_cifar10_test_baseline|pct:1}}），说明类别判别信息在深层特征里以很强的线性形式存在。但要注意 `fc` 读的是 `pool`（GAP 后的 64 维）而不是未经空间平均的 `layer3` 全部 4,096 个空间位置单元，因此浅层单点单元（`relu`/`layer1`）样本内探针低于网络 `fc` 并不意味着网络主路径没有经过这些层，而是单点像素位置丢掉了空间汇聚信息。

![Fig 8. pool 与 layer3 的干净固定与噪声重拟合线性探针正确率曲线](figures/fig08_probe_curves_pool_layer3.png)

![Fig 9. 五层特征 × 8 档噪声的线性探针正确率热图](figures/fig09_probe_heatmaps.png)

{{table:dec_probe_key_sigma}}

### 6.2 “信息损失”与“读出失配”的定量分解

以 $\sigma=0.1$ 的 `pool` 特征为例做精确的定量分解（全部数值直接来自 `decoding_results.json`，区间为对网络差值的配对底图 bootstrap 95% CI）：

- **网络默认行为**：正确率从低噪 $\sigma=0.01$ 的 {{get:dec.by_layer.pool.per_sigma.0.01.acc.net_logits|pct:2}} 跌至 $\sigma=0.05$ 的 {{get:dec.by_layer.pool.per_sigma.0.05.acc.net_logits|pct:2}}、$\sigma=0.1$ 的 **{{get:dec.by_layer.pool.per_sigma.0.1.acc.net_logits|pct:2}}**（随机猜测水平为 10%）。
- **干净固定线性探针在 $\sigma=0.1$ 与网络行为几乎重合**：`pool` 干净固定 LogReg 为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_clean_fixed|pct:2}}（与网络的配对差值置信区间包含 0 附近，`diff_vs_net_ci95` 见 `decoding_results.json`），`layer3` 干净固定探针为 {{get:dec.by_layer.layer3.per_sigma.0.1.acc.lr_clean_fixed|pct:2}}。也就是说，**在 $\sigma=0.1$ 这种强噪声下，网络默认 `fc` 的表现并不“冤枉”——即使允许一个外部线性分类器在干净数据上充分优化边界，固定权重后也只能做到 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_clean_fixed|pct:1}}（pool）到 {{get:dec.by_layer.layer3.per_sigma.0.1.acc.lr_clean_fixed|pct:1}}（layer3）**。这说明高噪下激活分布本身相对于干净类簇发生了剧烈偏移（类条件均值/方差结构改变、激活沿固定超平面法向出现系统性偏置）。
- **噪声重拟合探针能找回显著的一部分，但只能找回一部分**：在 $\sigma=0.1$，`pool` 重拟合探针达到 **{{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:2}}**，相对网络的配对优势为 **{{get:dec.by_layer.pool.per_sigma.0.1.diff_vs_net_ci95.lr_noise_refit_cv|ppci:2}} 个百分点**；`layer3` 重拟合探针达到 {{get:dec.by_layer.layer3.per_sigma.0.1.acc.lr_noise_refit_cv|pct:2}}（相对网络 {{get:dec.by_layer.layer3.per_sigma.0.1.diff_vs_net_ci95.lr_noise_refit_cv|ppci:2}} 个百分点）。在 $\sigma=0.05$ 时找回幅度更大：`pool` 从 {{get:dec.by_layer.pool.per_sigma.0.05.acc.net_logits|pct:2}} 提升到 {{get:dec.by_layer.pool.per_sigma.0.05.acc.lr_noise_refit_cv|pct:2}}（相对网络 {{get:dec.by_layer.pool.per_sigma.0.05.diff_vs_net_ci95.lr_noise_refit_cv|ppci:2}} 个百分点）。
- **不能把重拟合恢复等同于“表征完全无损”**：在 $\sigma=0.1$ 即使权重完全在带噪数据上重新学习，最佳线性探针也只恢复到 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:1}}（`pool`）或 {{get:dec.by_layer.layer3.per_sigma.0.1.acc.lr_noise_refit_cv|pct:1}}（`layer3`），远低于同一重拟合协议在最低噪声档 $\sigma=0.01$ 下的 {{get:dec.by_layer.pool.per_sigma.0.01.acc.lr_noise_refit_cv|pct:1}}（`pool`）。因此最准确的结论是**双成分并存**：
  - **成分一（读出失配 / readout mismatch）**：固定线性权重无法跟踪带噪激活分布的平移/旋转，在 $\sigma=0.1$ 的 `pool` 上仅重拟合线性边界就能多解出 {{get:dec.by_layer.pool.per_sigma.0.1.diff_vs_net_ci95.lr_noise_refit_cv.0|spp:2}} 个百分点（相对于从约两成恢复到低噪九成水平仍存在明显剩余差距）；
  - **成分二（表征层信息退化 / representational degradation）**：相对于低噪 $\sigma=0.01$ 同协议表现的 {{get:computed.dec_pool_refit_001_minus_01_pp|num:2}} 个百分点剩余差距无法被重拟合线性探针弥补，反映类条件分布在噪声下发生了真实的重叠与畸变（非线性混杂或有效信噪比下降），而不仅仅是 `fc` 最后一层“不知道往哪儿切”。
- **热图（图 9）显示的层间差异**：重拟合线性解码的优势在中间层和 `pool` 都清晰可见，`relu` 与 `layer1` 在 $\sigma=0.1$ 的重拟合表现明显更低（见 `decoding_results.json` 全层数组与图 9 热图：干净固定面板在噪声增大时整片转暗，重拟合面板整体显著抬升，其中 `pool` 与 `layer3` 保持最高的恢复绝对水平），与 RQ1 中浅层单点单元对高频像素扰动敏感、空间汇聚与深层非线性整合增强抗噪的表现一致。

### 6.3 模板解码器对照：WTA、偏好投票、泊松 MLE 与高斯 MLE

线性判别探针之外，课程 L4 第 43–46 页介绍了基于调谐模板 $f_i(s)$ 的解码器：赢家通吃（WTA）、质心/偏好投票与最大似然估计（MLE）。在离散 10 类标签上没有连续几何坐标可求欧氏重心，本项目对 COM 思想采用**基线扣减偏好投票**：$\hat s = \arg\max_c \sum_{i} \max\big(r_i - \bar f_i,\,0\big)\,\mathbf 1[\text{pref}_i = c]$（其中 $\bar f_i$ 为单元 $i$ 在 10 类上的平均激活基线，$\text{pref}_i$ 为其最偏好类别），并明确标注它不等同于连续变量的圆重心 COM。

泊松 MLE 方面，课件 L4 第 45 页推导中完整的独立泊松似然为

$$P(\mathbf r \mid s) = \prod_i \frac{e^{-f_i(s)} f_i(s)^{r_i}}{r_i!} \;\propto\; \exp\!\left[-\sum_i f_i(s) + \sum_i r_i \ln f_i(s)\right],$$

从 $P(\mathbf r \mid s)$ 到最后一行 $\arg\max_s$ 时，分母 $\prod_i r_i!$ 与候选类别 $s$ 无关可以严格去掉，但分子中的 $e^{-\sum_i f_i(s)}$（对数似然中的 **$-\sum_i f_i(s)$ 项**）随候选模板总预期发放率变化，**一般不能去掉**（课件该页末行只保留了 $\sum_i r_i\ln f_i(s)$）。为了把这一数学细节在本文实验中的实际影响查清楚，本项目**同时计算两种形式**：
- **完整泊松对数似然**：$\hat s = \arg\max_s \sum_i [r_i\ln(f_i(s)+10^{-3}) - (f_i(s)+10^{-3})]$；
- **略去 $-f$ 项形式**：$\hat s = \arg\max_s \sum_i r_i\ln(f_i(s)+10^{-3})$。

所有模板 $f_i(s)$（10 类均值）与方差 $v_i(s)$ 都只用 `clean_train`（与带噪评估底图零重叠）估计。高斯 MLE 采用对角高斯模型 $\ln p(\mathbf r\mid s) \propto -\frac12\sum_i \big[(r_i-\mu_{i,s})^2/v_{i,s} + \ln v_{i,s}\big]$，方差设下限防止零方差发散；噪声重拟合高斯 MLE 的均值与方差在每个 CV 训练折内重新估计。

![Fig 10. 多种模板解码器与重拟合线性探针在 pool 和 layer3 上的对比](figures/fig10_template_decoders.png)

{{table:dec_poisson_f_term}}

{{table:dec_templates}}

结果要点（严格按表读数）：

- **低噪声分布内，完整模板 MLE 足以媲美网络 `fc`**：在 $\sigma=0.01$ 时，`pool` 完整泊松 MLE 达 **{{get:dec.by_layer.pool.per_sigma.0.01.acc.poisson_mle_full|pct:2}}**，干净高斯 MLE 达 {{get:dec.by_layer.pool.per_sigma.0.01.acc.gauss_clean_mle|pct:2}}，`layer3` 完整泊松 MLE 达 {{get:dec.by_layer.layer3.per_sigma.0.01.acc.poisson_mle_full|pct:2}}——都追平甚至略高于网络 `logits`（{{get:dec.by_layer.pool.per_sigma.0.01.acc.net_logits|pct:2}}）。这说明在信号清晰的条件下，深层群体单试次响应中的类别信息确实丰富到可以被简单模板匹配读出，不需要复杂非线性解码器。
- **$-\sum f_i(s)$ 项的影响随噪声与分布外偏移改变，方向并不固定**：在低噪 $\sigma=0.01$ 时完整形式优于略去 $-f$ 形式（pool {{get:dec.by_layer.pool.per_sigma.0.01.acc.poisson_mle_full|pct:2}} vs {{get:dec.by_layer.pool.per_sigma.0.01.acc.poisson_no_f_term|pct:2}}；layer3 对比见上表），符合泊松概率模型的理论预期；但到了 $\sigma=0.1$ 强分布外噪声下，所有固定干净模板模型都退化到 {{get:computed.template_pool_01_min_acc|pct:1}}–{{get:computed.template_pool_01_max_acc|pct:1}} 区间（pool 各模板方法），略去 $-f$ 的形式在数值上还略高零点几个到三个百分点（如 `layer3` {{get:dec.by_layer.layer3.per_sigma.0.1.acc.poisson_no_f_term|pct:2}} 对 {{get:dec.by_layer.layer3.per_sigma.0.1.acc.poisson_mle_full|pct:2}}）。这提示高噪下加性像素扰动推高了整体激活均值，保留 $-f$ 项会系统性惩罚高发放模板类别，在分布偏移下改变了类别偏置方向——但它改变的主要是**接近随机水平时的微弱偏置**，两种泊松形式在高噪下都同样失效。
- **重拟合高斯 MLE 介于干净固定模板和重拟合 LogReg 之间**：在 $\sigma=0.1$ `pool` 上，重拟合高斯 MLE 为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.gauss_refit_cv_mle|pct:2}}，高于所有干净固定模板方法，但仍低于重拟合线性 LogReg（{{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:2}}）。这与高斯 MLE 的假设限制有关：对角高斯假设各单元独立且方差随类别独立缩放，对类间协方差结构和判别方向的利用不如判别式 LogReg 直接优化分类边界有效。

### 6.4 互信息分析：零值分箱处理、未截断偏差校正与置换零假设

互信息（课件 L4 第 56–62 页）$I(S; R) = H(R) - H(R\mid S)$ 衡量刺激变量 $S$ 与神经响应 $R$ 之间共享的不确定性减少量，理论上不受“解码器是否线性”的限制。但把连续 ANN 激活离散化后直接用最大似然插件估计熵，存在有限样本负偏差（插件熵系统性偏小，从而使 $H(R)-H(R\mid S)$ 出现正的伪信息）。本项目在 `src/stats_utils.py` 的 `mi_mm_words` 中采用以下明确规则：

1. **零值单独成箱的分位数离散化**：ReLU 激活有大量精确 0（`layer3` 单图精确零激活比例平均达 {{get:basics.clean_sparseness.layer3.zero_fraction_clean_mean|pct:1}}）。当零值比例 $\ge 0.2$ 时，箱 0 专放精确 0，剩余正值按正部分的 $1/3$、$2/3$ 分位点再分最多 3 箱（去重后边距数加 2 为实际箱数）；否则按全部分位数 $\{0.25,0.5,0.75\}$ 切 4 箱（`searchsorted(..., side="left")`）。**分箱边界只由激活值自身的边缘分布计算，函数完全不接收标签参数**，因此不会通过分箱边界泄漏标签信息。
2. **双侧 Miller–Madow（MM）熵校正且不截断到 0**：采用熵差形式 $H(R)-H(R\mid c)$，对边际熵与每一类的条件熵**同时**施加 MM 一阶校正：$H_{\mathrm{MM}} = H_{\mathrm{ML}} + \frac{K_{\text{occ}}-1}{2 N \ln 2}$（$K_{\text{occ}}$ 为该分布下实际被占据的非空箱数，$N$ 为该分布的样本数，只对 $K_{\text{occ}}>1$ 的非平凡熵加修正项），再计算 $\hat I_{\mathrm{MM}} = H_{\mathrm{MM}}(R) - \sum_{c} \frac{N_c}{N_{\mathrm{tot}}} H_{\mathrm{MM}}(R\mid c)$（单位换算为 bits）。结果**不做 `max(·,0)` 截断**，负估计若出现也如实保留在计算中，避免截断人为抬高零假设均值。
3. **零假设与数据相关性结构匹配**：置换检验不是装饰，必须保留数据自身的依赖结构才不会得到虚假偏窄的零假设分布——
   - **干净单单元 MI**：在 2,000 张干净底图（每张 1 个试次）上计算，每个活跃单元配 **15 次独立类别标签打乱**置换零假设（`mode='label'`）。
   - **带噪单单元 MI（$\sigma=0.1$）**：在 1,500 张带噪底图 × 30 试次（共 45,000 行试次响应）上计算。因为同一底图的 30 个试次高度相关，若把 45,000 行的标签逐行独立打乱，会破坏底图内聚类，给出比真实随机波动窄得多的假零假设。因此这里采用**底图块置换**：把同一底图的 30 个试次绑定在一起，整体交换底图之间的类别标签；零假设在 **120 个随机抽取的活跃单元**子样上估计（每单元 10 次置换），表中最后一列即标明为该子样的零假设均值。
   - **小词空间群体词 MI（$\sigma=0.1$）**：把 $N$ 个活跃单元各自相对其中位数的二值化状态（高于该单元全部试次中位数记 1，否则记 0）按位编码成一个 $2^N$ 状态的**二值词**（类比课件 L4 第 60 页 spike word），严格限制 $N\in\{1,2,3,4\}$（词空间最多 $2^4=16$ 种词，而样本试次数为 45,000，平均每词上千观测，MM 一阶近似非常可靠）。每个 $N$ 做 30 次无放回随机单元抽取，每次配 8 次置换；其中 `I(class; word)` 的零假设同样用**底图块标签置换**（保护同图相关性），`I(底图刺激身份; word)`（把每张底图看作 1,500 个离散刺激身份之一）的零假设用试次标签独立打乱。误差棒为 30 次随机抽取之间的标准差，灰色带为每次抽取的 8 次置换 5%–95% 分位再跨 30 次抽取平均。对于更大的群体规模，本项目用交叉验证解码准确率评估编码能力，不依赖指数词空间下的插件熵外推。

![Fig 11. 干净与 σ=0.1 带噪条件下的单神经元类别互信息箱线图对比](figures/fig11_perunit_mi_clean_vs_noisy.png)

{{table:info_perunit_table}}

![Fig 12. σ=0.1 带噪条件下小词空间互信息相对置换零假设带的分离](figures/fig12_smallword_mi_null.png)

{{table:info_smallword}}

结果解读：

- **单神经元携带的类别信息随深度上升，但远低于群体线性联合读出**：干净条件下单单元 MI 中位数从 `relu` 的 {{get:info.per_unit.clean.relu.mi_median|num:4}} bits、`layer1` 的 {{get:info.per_unit.clean.layer1.mi_median|num:4}} bits、`layer2` 的 {{get:info.per_unit.clean.layer2.mi_median|num:4}} bits 上升到 `layer3` 的 **{{get:info.per_unit.clean.layer3.mi_median|num:4}} bits** 和 `pool` 的 **{{get:info.per_unit.clean.pool.mi_median|num:4}} bits**；而 10 类均匀分布标签的最大信息上限为 $\log_2 10 \approx 3.32$ bits。干净置换标签零假设均值只有约 $10^{-4}$ bits（表内第 3 列，图 11 左上角也逐层列出），而 `layer3` 和 `pool` 分别有 {{get:info.per_unit.clean.layer3.frac_units_above_null95|pct:1}} 和 {{get:info.per_unit.clean.pool.frac_units_above_null95|pct:1}} 的活跃单元超过自身零假设分布的 95% 分位。相比之下 `relu`、`layer1`、`layer2` 三层单单元 MI 中位的平均值只有 `layer3` 的 {{get:computed.shallow_clean_mi_over_layer3_ratio|num:2}} 倍（绝对值见表第 2 列）（浅层单个空间像素位置对 10 类语义的区分能力天然有限），而 `pool` 的群体联合线性探针在干净前向上可支撑 {{get:dec.by_layer.pool.clean_pass_lr_probe_acc|pct:1}} 的拟合正确率（全测试集网络干净准确率为 {{get:na.clean_accuracy.full_cifar10_test_baseline|pct:1}}）——单神经元信息之和远不能解释线性组合的协同效果，也与后续小词 MI 的次可加性一致。
- **带噪显著压低单单元互信息**：在 $\sigma=0.1$ 像素噪声下，单单元 MI 中位数在 `layer3` 降到 {{get:info.per_unit.noisy_s01.layer3.mi_median|num:4}} bits、`pool` 降到 {{get:info.per_unit.noisy_s01.pool.mi_median|num:4}} bits。带噪零假设均值（块置换子样）在 `layer3` 与 `pool` 分别为 {{get:info.per_unit.noisy_s01.layer3.null_mean_subsample|num:4}} 和 {{get:info.per_unit.noisy_s01.pool.null_mean_subsample|num:4}} bits，略高于 0（源于 4 箱响应下少量自由度的有限样本剩余偏差，但比干净 MI 中位低两个数量级以上）。因此结论稳健：**像素噪声不仅压低了分类正确率，也大幅压缩了单个神经元对类别标签的可分辨信息**。同时客观说明：干净与带噪两套 MI 的样本数不同（2,000 个独立底图 vs 45,000 个高度相关的试次），不能将两者绝对差值直接等同于某一精确的信息损失预算，方向性结论则以各自独立的置换零假设和分类解码实验交叉支撑。
- **即使在 $\sigma=0.1$ 强噪声下，少量神经元组成的小词仍携带真实、非平凡的类别与刺激身份信息**：注意图 12 与表中的小词 MI 是在**带噪 $\sigma=0.1$ 试次**上估计的。在 $N=1\to4$ 范围内，`I(class; word)` 从 `layer3` 的约 {{get:info.small_word.layers.layer3.class.mean.0|num:3}} bits 增长到 $N=4$ 时的 {{get:info.small_word.layers.layer3.class.mean.3|num:3}} bits（`pool` 则从 {{get:info.small_word.layers.pool.class.mean.0|num:3}} bits 增长到 **{{get:info.small_word.layers.pool.class.mean.3|num:3}} bits**），全程远高于块置换零假设均值（$N=4$ 时零假设均值仅 {{get:info.small_word.layers.pool.class.null_mean.3|num:4}} bits，`layer3` 为 {{get:info.small_word.layers.layer3.class.null_mean.3|num:4}} bits，灰色 5%–95% 带紧贴底部）。这说明 $\sigma=0.1$ 下单个单元虽然判别力接近随机边缘（见 RQ2 AUC），但**群体联合分布中仍残存着可由简单词状态捕获的类别信息**——与 RQ3 中“重拟合探针在 $\sigma=0.1$ 能把 `pool` 正确率从 {{get:dec.by_layer.pool.per_sigma.0.1.acc.net_logits|pct:1}} 提升到 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:1}}”互相印证：信息没有完全消失，而是单试次信噪比降低且需要合适的跨单元读出才能提取。
- **底图刺激身份的信息高于类别标签信息，符合信息论层次关系**：`I(底图刺激身份; word)`（刺激集合为 1,500 张不同底图，标签熵上限 $\log_2 1500 \approx 10.55$ bits）在数值上明显高于 `I(class; word)`（如 `pool` 在 $N=4$ 时约 {{get:info.small_word.layers.pool.image_stim.mean.3|num:3}} bits 对 {{get:info.small_word.layers.pool.class.mean.3|num:3}} bits），且同样远高于试次标签打乱的零假设均值（{{get:info.small_word.layers.pool.image_stim.null_mean.3|num:4}} bits）。原因是知道“具体是哪一张底图”（包含类内姿态、颜色、背景等丰富信息）自然比只知道“属于 10 类中哪一类”携带更多比特；即便只有 4 个单元的二值词，其编码也是对具体视觉刺激敏感而非只抽象类别标签。由于这里 `image_stim` 的零假设采用试次独立标签打乱（打破了同底图多试次聚类，其零假设均值随 $N$ 在 $N=4$ 时上升到约 {{get:info.small_word.layers.pool.image_stim.null_mean.3|num:4}} bits），解读时应以观察曲线是否远超灰色带为准，而不必过度解读零假设的绝对零点位置。

---

## 7. RQ4 噪声相关：SC/NC 结构、trial-shuffle 与信息的几何条件

### 7.1 SC 与 NC 的精确定义（避免把刺激共变混进噪声相关）

课件 L4 第 65 页区分了两种相关：**信号相关（Signal Correlation, SC）**指不同刺激下神经元**平均响应**之间的共变（反映调谐相似性），**噪声相关（Noise Correlation, NC）**指**同一刺激重复呈现时**试次涨落之间的相关。如果在全数据集上直接对原始激活求相关系数，两类不同刺激引起的均值差异会把原本无关的单元“拉成”强正相关。

本项目在 $\sigma=0.1$ 带噪试次（1,500 张底图 × 30 试次）上严格分离二者：

- **SC**：取单元在干净集上 10 个类别的类均值向量 $\mathbf f_a = (\bar r_a(1),\dots,\bar r_a(10))$，计算两单元类均值向量的 Pearson 相关系数 $\mathrm{SC}_{ab} = \mathrm{corr}_c(\bar r_a(c), \bar r_b(c))$。它度量两个单元的**类别调谐轮廓相似度**。
- **NC（成对有效底图平均）**：对每一张底图 $j$，先在单元维度上减去该底图 30 个试次的均值 $\bar r_{u,j}$（即得到纯试次涨落 $\tilde r_{u,j,t} = r_{u,j,t} - \mu_{u,j}$）。在单元对 $(a,b)$ 上，只在**该底图 $j$ 中两单元试次标准差都大于 $10^{-8}$** 的“有效底图”条件下计算试次 Pearson 相关系数 $C^{(j)}_{ab}$，然后跨所有有效底图等权平均：

$$\mathrm{NC}_{ab} = \frac{\sum_{j=1}^{J} \mathbf 1[\text{pair }(a,b)\text{ 在底图 }j\text{ 有效}] \cdot C^{(j)}_{ab}}{\sum_{j=1}^{J} \mathbf 1[\text{pair }(a,b)\text{ 在底图 }j\text{ 有效}]}.$$

只保留有效底图比例超过 50% 的单元对进入统计（表中 `n_pairs_all_valid`）。同时，卷积层只保留跨所有底图和试次平均激活 $>10^{-4}$、且跨试次标准差中位数 $>10^{-5}$ 的活跃单元（排除恒零/死单元导致的标准化噪声）。汇报的汇总指标包括平均绝对噪声相关 `mean|NC|`（反映共涨落幅度）、`corr(SC, NC)`（SC 与带符号 NC 的相关，反映调谐相似单元是否共享涨落），以及空间距离结构。

### 7.2 噪声相关强度与感受野空间结构

![Fig 13. SC vs NC 散点、空间距离对 NC 的衰减与距离分层偏相关](figures/fig13_sc_nc_spatial.png)

{{table:noise_nc_summary}}

{{table:noise_spatial_bins}}

结果与机制解读：

- **NC 强度与 SC–NC 耦合沿网络深度显著增强**：在 `layer2`、`layer3`、`pool` 上，平均 $|NC|$ 分别为 {{get:noise.sc_nc.layer2.mean_abs_nc_all_valid|num:4}}、{{get:noise.sc_nc.layer3.mean_abs_nc_all_valid|num:4}}、**{{get:noise.sc_nc.pool.mean_abs_nc_all_valid|num:4}}**；`corr(SC, NC)` 分别为 {{get:noise.sc_nc.layer2.corr_sc_nc_all_valid|num:3}}、**{{get:noise.sc_nc.layer3.corr_sc_nc_all_valid|num:3}}**、**{{get:noise.sc_nc.pool.corr_sc_nc_all_valid|num:3}}**。到了 `pool`（GAP 汇聚层），SC 与 NC 的相关高达 {{get:noise.sc_nc.pool.corr_sc_nc_all_valid|num:2}}——调谐曲线越相似的单元，在噪声试次中的涨落也越同向。直观原因来自感受野结构：深度网络相邻/同类特征的底层感受野重叠度更高（共享输入图像像素与早期特征图），且相同的像素扰动经过相似权重的卷积核后产生方向相近的激活偏移。
- **NC 随空间距离衰减，但 SC–NC 关系不能被“距离近”完全解释**：图 13D 显示 `layer3` 同一空间位置（切比雪夫距离 $d_\infty=0$）的单元对平均 $|NC|$ 最高（{{get:noise.sc_nc.layer3.spatial_bins.0.mean_abs_nc|num:3}}），距离 $d_\infty=1$ 降到 {{get:noise.sc_nc.layer3.spatial_bins.1.mean_abs_nc|num:3}}，$d_\infty=2$–$3$ 降到 {{get:noise.sc_nc.layer3.spatial_bins.2.mean_abs_nc|num:3}}，$d_\infty\ge4$ 只剩 {{get:noise.sc_nc.layer3.spatial_bins.3.mean_abs_nc|num:3}}——像素噪声的空间局部耦合随距离迅速稀释。然而，表 `noise_nc_summary` 最后一列显示，用线性回归**控制切比雪夫空间距离 $d_\infty=\max(|\Delta h|,|\Delta w|)$ 后**，`layer3` 的 `corr(SC, NC)` 偏相关仍高达 **{{get:noise.sc_nc.layer3.partial_corr_sc_nc_given_dhw|num:3}}**（几乎未降，未控制时为 {{get:noise.sc_nc.layer3.corr_sc_nc_all_valid|num:3}}）；图 13E 在每个固定距离分组内部单独计算 `corr(SC, NC)`，组内相关依然全部为正且随调谐相似性上升（例如 $d_\infty=0$ 组内相关为 {{get:noise.sc_nc.layer3.spatial_bins.0.corr_sc_nc_within_bin|num:2}}，$d_\infty=2$–$3$ 组内仍有 {{get:noise.sc_nc.layer3.spatial_bins.2.corr_sc_nc_within_bin|num:2}}）。这说明 SC 与 NC 的耦合不仅来自空间重叠，还来自**跨空间位置共享通道权重与特征选择性的单元之间具有相似的功能调谐与下游汇聚权重**。

### 7.3 trial-shuffle 实验：去掉噪声相关后，解码到底变好还是变差？

**Trial-shuffle 的定义**：对每张底图 $j$，把每个单元 $u$ 的试次轴独立打乱顺序（置换该底图内 30 个试次的位置，不同单元用不同随机置换），即对每个 $(j,u)$ 独立采样置换 $\pi_{j,u}$，令 $\tilde r_{u,j,t} = r_{u,j,\pi_{j,u}(t)}$。这一操作**保持每个单元在该底图条件下的单变量边缘分布完全不变**（均值、方差、直方图分毫不动），只打破同一试次编号下不同单元之间的同步共涨落，也就是令 NC 归零而 SC 不变（课件 L4 第 66–67 页 Shuffle data 图的标准操作）。

**解码评估协议（关键：解码器在两个分布上各自训练与测试）**：比较“打乱后能否提升解码”时，必须让解码器学习对应分布的权重，因此本项目在原始数据上训练/测试得到 `orig` 准确率，在 trial-shuffle 后的数据上（训练集和测试集都做相同的单元内独立 trial 打乱）重新训练/测试得到 `shuf` 准确率，再计算配对差值 $\Delta A = A_{\text{shuf}} - A_{\text{orig}}$：

- 指标为 10 类单试次交叉验证 LogReg 正确率（`C={{get:noise.shuffle_cv.C|num:1}}`，`StandardScaler` 在训练折拟合），3 折 `GroupKFold` 按底图分折，原始与所有打乱版本共享完全相同的折划分（配对折）；
- 每个群体规模 $N\in\{4,8,16,32,64\}$ 随机无放回抽取 **6 个活跃单元子集**，每个子集做 **2 次独立 shuffle 重复**，先对抽样子集与 shuffle 重复取平均，再对 1,500 张底图做**底图配对 $t$ 区间**（95% CI）。

为什么不用同一个固定权重 $w$ 测打乱前后？因为固定 $w$ 测的是“原权重面对新噪声分布时的干扰”，混合了权重失配；而分别重训后比较，回答的是神经编码问题本身：**去掉试次间相关后，这套表征对新学习的线性读出是否更容易解码？**

这里有一条非常干净的线性代数判据，能把“什么时候变好、什么时候变差”讲透。对二分类或任一类别的线性判别函数 $\mathbf w^\top \mathbf r$，其单试次 logit margin 在噪声下的方差为 $\mathrm{Var}(\text{margin}) = \mathbf w^\top \Sigma_{\mathrm{noise}} \mathbf w$。Trial-shuffle 把噪声协方差矩阵 $\Sigma_{\mathrm{noise}}$ 替换为其对角部分 $\mathbf D$（保留所有对角元方差、抹去非对角协方差）。因此：

$$\mathrm{Var}_{\text{shuf}}(\text{margin}) - \mathrm{Var}_{\text{orig}}(\text{margin}) \;=\; -\,\mathbf w^\top (\Sigma_{\mathrm{noise}} - \mathbf D)\,\mathbf w = -\sum_{a\ne b} w_a w_b\,\mathrm{Cov}(r_a, r_b).$$

- 当噪声相关在判别超平面法向 $\mathbf w$ 上的投影为正（$\mathbf w^\top(\Sigma_{\mathrm{noise}}-\mathbf D)\mathbf w > 0$），打乱后判别方向的噪声方差**变小**，两类分布分离度提高，**打乱提升解码（$\Delta A > 0$）**；
- 当噪声相关在判别法向上的投影为负，打乱反而把“原本相互抵消的涨落”释放出来，沿判别方向的有效噪声**变大**，**打乱降低解码（$\Delta A < 0$）**。

这正是课件 L4 第 66–67 页两幅几何图的核心含义（亲眼核对原图后的精确对应）：

- **第 66 页 “Bad noise”（坏噪声）**：原始噪声椭圆的长轴方向与两个刺激均值 $\mathbf s_1,\mathbf s_2$ 的连线方向一致（即与判别边界垂直、跨越判别边界），椭圆在判别方向上被拉长重叠；Shuffle 后椭圆变圆，两类重叠减少——对应 **$\Delta A > 0$（打乱提升解码）**。
- **第 67 页 “Good noise”（好噪声）**：原始噪声椭圆长轴方向与判别边界平行（与两类均值连线近正交），噪声虽然在神经元坐标上看似共变，但主要沿着判别边界滑动，不把样本推过边界；Shuffle 后椭圆变圆，反而把更多质量推向判别边界另一侧——对应 **$\Delta A < 0$（打乱降低解码）**。
- 第 68 页进一步给出固定相关系数 $c$ 模型下信息随群体规模的曲线：$c=0$（图中标注 $I_{\text{shuffled}}$）为对照；正相关 $c=0.01,0.1$ 的信息低于 $I_{\text{shuffled}}$ 且随 $N$ 增大更快饱和，而负相关 $c=-0.005$ 的信息高于 $I_{\text{shuffled}}$ 并持续增长。这给出了一个重要的理论预期：**普遍的正向噪声相关在大群体上往往会压缩有效信息容量，使去相关（shuffle）收益随 $N$ 增大而显现；而信息随 $N$ 的饱和形态取决于相关强度与几何方向。**

![Fig 14. trial-shuffle 去相关对 layer3 与 pool 交叉验证解码正确率的影响](figures/fig14_shuffle_cv_decoding.png)

{{table:noise_shuffle_cv}}

本项目的实测结果非常漂亮地展示了**同一网络内部同时存在 p66 和 p67 两种状态，并随群体规模 $N$ 发生转换**：

1. **在 `pool` 层，小群体上噪声相关是“好噪声”（p67 状态）**：在 $N=4$ 和 $N=8$ 时，打乱后的交叉验证准确率反而**显著低于**原始数据：差值 $\Delta A$ 分别为 **{{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.0|spp:2}} 个百分点**（95% CI {{get:noise.shuffle_cv.layers.pool.delta_ci95.0|ppci:2}}）和 **{{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.1|spp:2}} 个百分点**（95% CI {{get:noise.shuffle_cv.layers.pool.delta_ci95.1|ppci:2}}）——置信区间整体严格小于 0！用上面的方差公式解释：在只有 4–8 个单元的随机小池上，学习到的判别超平面法向 $\mathbf w$ 与这些单元的协方差结构之间满足 $\mathbf w^\top(\Sigma_{\mathrm{noise}}-\mathbf D)\mathbf w < 0$，即噪声协方差在判别法向上的投影偏负（噪声椭圆相对判别方向呈“好噪声”几何）；把相关抹掉后，单试次 logit 在判别方向上的方差反而上升。
2. **群体规模增大后，`pool` 跨入 “Bad noise”（p66 状态），去相关收益单调放大**：从 $N=16$ 开始差值转正（{{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.2|spp:2}} 个百分点，95% CI {{get:noise.shuffle_cv.layers.pool.delta_ci95.2|ppci:2}}），到 $N=32$ 和 $N=64$ 达到 **{{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.3|spp:2}} 个百分点**（95% CI {{get:noise.shuffle_cv.layers.pool.delta_ci95.3|ppci:2}}）与 **{{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.4|spp:2}} 个百分点**（95% CI {{get:noise.shuffle_cv.layers.pool.delta_ci95.4|ppci:2}}）——在 $N=64$ 时，仅去掉试次共变而不改变任何单神经元的方差和调谐均值，就能让一个普通线性 LogReg 的 10 类准确率从 {{get:noise.shuffle_cv.layers.pool.orig_mean.4|pct:2}} 提升到 {{get:noise.shuffle_cv.layers.pool.shuf_mean.4|pct:2}}。这一“大 $N$ 正相关限制群体信息容量”的趋势与课件 p68 中 $c>0$ 曲线低于 $I_{\text{shuffled}}$ 并提前饱和的规律定性一致。
3. **`layer3` 层呈现同向但较弱的转换趋势**：`layer3` 在 $N=4,8,16$ 的 $\Delta A$ 都在 0 附近（{{get:noise.shuffle_cv.layers.layer3.delta_shuf_minus_orig.0|spp:2}}、{{get:noise.shuffle_cv.layers.layer3.delta_shuf_minus_orig.1|spp:2}}、{{get:noise.shuffle_cv.layers.layer3.delta_shuf_minus_orig.2|spp:2}} 个百分点，区间跨 0 或很窄），到 $N=32$ 和 $N=64$ 转为显著正向（{{get:noise.shuffle_cv.layers.layer3.delta_shuf_minus_orig.3|spp:2}} 个百分点 和 **{{get:noise.shuffle_cv.layers.layer3.delta_shuf_minus_orig.4|spp:2}} 个百分点**，$N=64$ 95% CI {{get:noise.shuffle_cv.layers.layer3.delta_ci95.4|ppci:2}}）。说明跨单元相关的“限制大群体解码”效应在 GAP 汇聚后的 `pool` 最突出，在保留空间位置的 `layer3` 上被空间位置带来的额外独立信息部分稀释。
4. **参照低噪曲线帮助定位“噪声结构”与“噪声总方差”的相对贡献**：图 14 上排灰色点线给出同一批单元在 $\sigma=0.01$ 低噪下的原始正确率参考（`pool` 在 $N=64$ 时达 {{get:noise.shuffle_cv.layers.pool.s001_ref_mean.4|num:2}}，而 $\sigma=0.1$ 打乱后为 {{get:noise.shuffle_cv.layers.pool.shuf_mean.4|num:2}}）。这说明：**破坏 $\sigma=0.1$ 解码的绝大部分原因仍是试次噪声的总方差太大（信噪比本身低），去相关带来的 {{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.4|pp:2}} 个百分点提升是在高噪声基底上的边际改善，而不是把高噪数据“去噪”回低噪水平**——把这两件事分清，结论才不会夸大 trial-shuffle 的作用。
5. **区间解释边界**：如第 3.4 节所述，shuffle 表的 95% CI 是跨 1,500 张底图的配对 $t$ 区间（先在 6 次单元抽样和 2 次 shuffle 重复上取平均），反映对底图样本的泛化稳定性；在小 $N$（尤其 $N=4,8$）时，换一批随机单元子集其相关几何可能不同，因此负差值应理解为“在本抽样子集协议下稳定显著的小 $N$ 负效应”，而不宣称每一个任意 4 单元组合都必然为负。

---

## 8. 扩展 E1：受控相关强度、变异性来源与激活噪声结构机制

第 7 节回答的是“真实噪声相关下打乱有没有用”，但真实数据中相关强度不能自由拧动，且只研究了外部像素噪声一种变异性来源。本节用三组受控干预把机制往前推进一步：

1. **相关强度插值模拟**：把跨单元噪声协方差在“纯独立（对角阵）”与“真实经验协方差”之间连续插值，看解码准确率随相关强度如何变化，并用真实数据锚点检验模拟的有效性；
2. **内部随机掩码对照（dropout 型扰动）**：在网络内部注入随机失活掩码替代外部输入加噪，区分“外部共享感受野耦合噪声”与“内部独立随机失活”产生的相关结构，直接对接 dropout 相关变异研究（Pan et al., 2024）；
3. **等总方差激活噪声协方差探针**：在 `fc` 输入端注入总方差严格相同、只改变协方差几何方向的噪声，检验 Preble et al. (2026) 关于“结构化激活噪声提升网络鲁棒性”的命题在我们的简化设定下是否成立。

### 8.1 受控相关强度插值模拟与经验协方差锚点

在 $\sigma=0.1$ 的 `layer3` 与 `pool` 数据上，记每底图试次均值 $\boldsymbol\mu_j = \frac{1}{T}\sum_t \mathbf r_{j,t}$（保留每张具体底图自己的响应水平，不只是 10 个类均值），以及试次残差的经验噪声协方差矩阵

$$\Sigma_{\mathrm{real}} = \frac{1}{N_{\mathrm{img}}(T-1)} \sum_{j,t} (\mathbf r_{j,t}-\boldsymbol\mu_j)(\mathbf r_{j,t}-\boldsymbol\mu_j)^\top,\qquad \mathbf D = \mathrm{diag}(\Sigma_{\mathrm{real}}).$$

模拟噪声协方差取插值族

$$\Sigma(\rho) = (1-\rho)\mathbf D + \rho\,\Sigma_{\mathrm{real}} + \lambda \mathbf I,\qquad \rho \in \{0,\;0.25,\;0.5,\;0.75,\;1\},$$

其中岭项 $\lambda = 10^{-6}\,\mathrm{mean}(\mathrm{diag}(\Sigma_{\mathrm{real}}))$（数值上仅为 $2.688\times10^{-8}$ 量级（{{get:cs.layers.pool.ridge_added_to_cov|raw}}），远小于主对角方差，只为保证 Cholesky 分解严格正定）。模拟响应为 $\tilde{\mathbf r}_{j,t} = \boldsymbol\mu_j + \mathbf L(\rho)\mathbf z_{j,t}$（$\mathbf L(\rho)$ 为 $\Sigma(\rho)$ 的 Cholesky 因子，$\mathbf z_{j,t}\sim\mathcal N(\mathbf 0,\mathbf I)$）。

**关键设计：跨 $\rho$ 共用同一个高斯基础随机矩阵 $\mathbf z_{j,t}$**（代码中 `Z_t` 只生成一次，只通过不同线性变换 $\mathbf L(\rho)$ 映射），使 $\rho=0$ 与 $\rho=1$ 之间是**同一组噪声方向被重新按协方差混合**，避免不同 $\rho$ 之间混入 Monte Carlo 抽样差异。

在模拟数据上评估 10 类交叉验证 LogReg（`C=0.1`，`GroupKFold` **3 折**按底图划分；训练折拟合时每张底图取前 4 个试次减少冗余，测试用留出底图全部 30 个试次）；每个 $N\in\{4,8,16,32,64\}$ 抽取 **4 个随机单元子集**，误差棒为跨 1,500 张底图的配对 $t$ 区间（先跨 4 个子集平均）。同时在**完全相同的折划分和单元子集**上评估两个真实数据锚点：`real`（真实经验试次原样）和 `shuf`（真实数据做 2 次独立 trial-shuffle 排列后的平均）。

![Fig 15. 受控相关强度模拟曲线与真实/打乱锚点的对比](figures/fig15_corr_strength_cv_acc.png)

{{table:corr_sweep_table}}

主要发现：

- **把相关强度 $\rho$ 从 0 拧到 1，解码准确率平滑下降，且 $\rho=1$ 的经验协方差模拟几乎精确复现真实数据**：在 `pool` 的 $N=64$ 上，模拟 $\rho=0$（纯独立噪声）准确率为 {{get:cs.layers.pool.rho_cv_acc.0.mean.4|pct:1}}，$\rho=1$（完全经验相关矩阵）降到 {{get:cs.layers.pool.rho_cv_acc.1.mean.4|pct:1}}，真实数据锚点为 **{{get:cs.layers.pool.real_anchor.mean.4|pct:1}}**（与 $\rho=1$ 模拟的差值绝对值仅 {{get:computed.cs_pool_sim1_real_abs_diff_pp|num:2}} 个百分点）；`layer3` 在 $N=64$ 上模拟 $\rho=1$ 为 {{get:cs.layers.layer3.rho_cv_acc.1.mean.4|pct:1}}，真实锚点为 **{{get:cs.layers.layer3.real_anchor.mean.4|pct:1}}**（差值绝对值仅 {{get:computed.cs_l3_sim1_real_abs_diff_pp|num:2}} 个百分点！）。`layer3` 从 $\rho=0$ 的 {{get:cs.layers.layer3.rho_cv_acc.0.mean.4|pct:1}} 到 $\rho=1$ 的 {{get:cs.layers.layer3.rho_cv_acc.1.mean.4|pct:1}} 也是同方向的温和下移。
- **二阶协方差几何足以解释大部分“相关对解码的压制”**：真实数据包含非高斯分布、截断非线性、多峰响应等复杂统计特性，但把每个底图的均值 $\boldsymbol\mu_j$ 和试次协方差矩阵 $\Sigma_{\mathrm{real}}$ 提取出来做高斯矩匹配模拟后，模拟 $\rho=1$ 曲线几乎压在真实数据星号锚点上（图 15 黑/青虚线末端与柿色星号几乎重叠）。这说明在本网络、本噪声强度下，**决定线性探针解码损失的二阶相关结构已经被 $\Sigma_{\mathrm{real}}$ 充分概括**，高阶非高斯细节对线性 LogReg 解码的边际影响相对很小。
- **模拟 $\rho=0$ 与真实打乱锚点的关系相互印证 shuffle 结论**：真实 trial-shuffle 锚点（空心方框虚线）在 `pool` 大 $N$ 时最高（$N=64$ 达 {{get:cs.layers.pool.shuf_anchor.mean.4|pct:1}}，高于模拟 $\rho=0$ 的 {{get:cs.layers.pool.rho_cv_acc.0.mean.4|pct:1}} 和真实锚点的 {{get:cs.layers.pool.real_anchor.mean.4|pct:1}}），与第 7 节 shuffle 去相关收益方向完全一致。模拟 $\rho=0$ 与真实打乱锚点在小 $N$ 处略有差异（如 $N=4$ 模拟 $\rho=0$ 为 {{get:cs.layers.pool.rho_cv_acc.0.mean.0|pct:1}}，真实打乱锚点为 {{get:cs.layers.pool.shuf_anchor.mean.0|pct:1}}），原因是 trial-shuffle 只打乱同底图内的试次对应关系、保留了每个单元在该底图上的真实经验边缘分布（含截断、偏态、非高斯重尾），而高斯模拟把噪声改成了严格高斯分布；两者在大 $N$ 趋势一致说明结论对噪声分布形状假设并不敏感。

**关于“高斯信息论上界”为什么只放在附录作警示**：很多分析报告会用连续高斯信道公式 $I \le \frac{1}{2}\log_2 \frac{\det(\mathbf S_{\mathrm{sig},N}+\Sigma_{\eta,N})}{\det(\Sigma_{\eta,N})}$ 来画“信息随 $N$ 增长曲线”。本项目把它算出真实的 bits 单位并放在附录图 A1 中，**特意画出 10 类均匀标签的信息论硬上限 $H(S)=\log_2 10 = 3.32$ bits 红色虚线**。可以清楚看到：一旦 $N$ 稍大，该连续高斯 log-det 界就超过 3.32 bits 一路涨到 4–9 bits——**超过离散类别最大熵的上界在数学上虽然不错（它确实 $\ge$ 真实 MI），但对 10 类分类而言是“空泛不约束”的上界（vacuous bound），绝不能误当作实际类别互信息来解释**。

![Appendix A1. 连续高斯 log-det 上界（bits）与 10 类信息硬上限 3.32 bits 对比](figures/figA1_gaussian_bound_bits.png)

### 8.2 内部随机掩码 vs 外部像素噪声：变异性来源决定相关结构

Pan et al. (2024)（*Neural Computation*, 36(4), 621–644，已核实 DOI `10.1162/neco_a_01652`）研究了 CNN 中 dropout 诱发的相关变异性。本网络（ResNet-20）本身不含 Dropout 层（`model_has_native_dropout=false`），我们在 `eval()` 模式（BN 使用运行统计量，不随掩码更新）下，通过前向 hook 在 **`layer3` 输出端**注入两类随机掩码（逆缩放 $\mathbf O' = \mathbf O \cdot \mathbf m / (1-p)$，使期望激活幅度不变）：

- **逐元素独立掩码（element mask）**：对 `layer3` 张量的每一个 `(样本, 通道, h, w)` 位置独立以概率 $p$ 置零（保持其余位置缩放 $1/(1-p)$）；
- **通道共享掩码（channel mask）**：在每个样本内，对同一通道的所有空间位置 `(h, w)` 共享同一个 0/1 掩码值（同一通道内全部位置一起保留或一起置零），不同通道之间独立抽取。

掩码丢弃概率 $p\in\{0.1, 0.2, 0.3\}$，每档 30 个试次（共 1,500 张主带噪池底图），掩码正确传播到下游 `layer3` 后续层、GAP、`pool` 和 `logits`。

为了把“方差大小”与“相关几何”拆开，我们先比较各掩码条件产生的 `layer3` 实际试次变异 $\mathrm{CV}^2$ 中位数，并在预设网格中选出与像素噪声 $\sigma=0.1$ 最接近的匹配组：像素噪声目标 `layer3` $\mathrm{CV}^2$ 中位为 {{get:ino.matched_pair_selection.cv2_pix|num:3}}，最接近的网格匹配落在 **逐元素 $p={{get:ino.matched_pair_selection.elem_p|num:2}}$**（$\mathrm{CV}^2={{get:ino.matched_pair_selection.cv2_elem|num:3}}$）和**通道共享 $p={{get:ino.matched_pair_selection.channel_p|num:2}}$**（$\mathrm{CV}^2={{get:ino.matched_pair_selection.cv2_chan|num:3}}$）。需要如实指出：**这是预设 $p\in\{0.1,0.2,0.3\}$ 网格上的“最接近匹配”，掩码组 $\mathrm{CV}^2$ 比像素噪声目标高出约 {{get:computed.cv2_elem_excess_pct|num:1}}%–{{get:computed.cv2_chan_excess_pct|num:1}}%，并非严格相等**——因此下面的对比重点不在“同 CV² 精确相等”，而在“三种来源各自的 NC 结构完全不同”。

![Fig 16. 像素噪声与两种内部掩码的 CV²、NC 强度与 shuffle 去相关收益对比](figures/fig16_internal_vs_input_noise.png)

{{table:internal_cv_nc}}

{{table:internal_shuffle_table}}

机制链条清晰自洽，每一层现象都能由掩码的代数结构直接解释：

1. **逐元素独立掩码几乎不产生跨单元噪声相关**：在 `layer3` 层内，像素噪声（$\sigma=0.1$）的平均 $|NC|$ 为 {{get:ino.nc_compare.layer3.pixel.mean_abs_nc|num:4}}，而逐元素掩码只有 **{{get:ino.nc_compare.layer3.elem.mean_abs_nc|num:4}}**，`corr(SC, NC)` 接近 0（{{get:ino.nc_compare.layer3.elem.corr_sc_nc|num:3}}）。原因是独立掩码只让**同一个单元自身**的激活乘上独立的 $m/(1-p)$ 缩放，同一底图下两个**不同单元**乘的是彼此独立的随机掩码，乘积的期望仍等于各自期望之积，因此协方差增加部分几乎相互抵消（残余微弱耦合见表内 elem 项数值）。
2. **通道共享掩码在注入层内部产生“同通道高度相关、跨通道独立”的相关结构**：通道掩码下 `layer3` 的平均 $|NC|$ 达到 {{get:ino.nc_compare.layer3.channel.mean_abs_nc|num:4}}（接近像素噪声的 {{get:ino.nc_compare.layer3.pixel.mean_abs_nc|num:3}}！），层内 `corr(SC, NC)` 达 {{get:ino.nc_compare.layer3.channel.corr_sc_nc|num:3}}。这是因为**同一通道内抽取的不同空间位置单元共享了完全同一个掩码随机变量 $m_c$**：它们各自除以 $(1-p)$ 后的波动项 $(m_c/(1-p)-1)$ 是同一个数，乘上各自激活幅值后高度同步（即使调谐相似度不一定极高，因此 SC–NC 相关 {{get:ino.nc_compare.layer3.channel.corr_sc_nc|num:2}} 略低于像素噪声的 {{get:ino.nc_compare.layer3.pixel.corr_sc_nc|num:2}}）。但由于**不同通道的掩码相互独立**，一旦经过 GAP 在空间上求平均再进入 `pool`，同一通道的 64 个位置共享的波动变成通道级权重，而跨通道两两相关被独立掩码稀释，`pool` 上通道掩码的平均 $|NC|$ 跌回 **{{get:ino.nc_compare.pool.channel.mean_abs_nc|num:4}}**（几乎等于 0），逐元素掩码在 `pool` 也只剩 {{get:ino.nc_compare.pool.elem.mean_abs_nc|num:4}}。相比之下像素噪声经网络非线性与跨通道混合后在 `pool` 仍保持高达 {{get:ino.nc_compare.pool.pixel.mean_abs_nc|num:4}} 的平均 $|NC|$。
3. **trial-shuffle 去相关收益的大小，精确追踪“被解码特征层上是否存在跨单元共享相关”**：在 `layer3` 特征上做线性探针时（表 `internal_shuffle_table` 上三行），$N=64$ 处的打乱−原始准确率差值为：
   - 像素噪声：**{{get:ino.shuffle_cv_compare.layers.layer3.pixel.delta_acc.3|spp:2}} 个百分点**（95% CI {{get:ino.shuffle_cv_compare.layers.layer3.pixel.delta_ci95.3|ppci:2}}）——显著正收益；
   - 通道掩码：**{{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_acc.3|spp:2}} 个百分点**（95% CI {{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_ci95.3|ppci:2}}）——**同样显著为正**（CI 严格大于 0）！因为它在 `layer3` 内部确实有 {{get:ino.nc_compare.layer3.channel.mean_abs_nc|num:3}} 的平均 |NC| 和 {{get:ino.nc_compare.layer3.channel.corr_sc_nc|num:2}} 的 SC–NC 相关；通道掩码的 Δ 曲线在 $N=16,32,64$ 分别为 {{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_acc.1|spp:2}}、{{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_acc.2|spp:2}}、{{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_acc.3|spp:2}} 个百分点，呈非单调后趋稳形态；
   - 逐元素掩码：{{get:ino.shuffle_cv_compare.layers.layer3.elem.delta_acc.3|spp:2}} 个百分点（95% CI {{get:ino.shuffle_cv_compare.layers.layer3.elem.delta_ci95.3|ppci:2}}）——置信区间跨过 0，与零无显著差异（内部噪声主要是各单元私有噪声，去掉本来就近乎零的相关自然没有收益）。
   而在空间平均后的 `pool` 特征上（表下三行），像素噪声仍保持强劲的 **{{get:ino.shuffle_cv_compare.layers.pool.pixel.delta_acc.3|spp:2}} 个百分点**（95% CI {{get:ino.shuffle_cv_compare.layers.pool.pixel.delta_ci95.3|ppci:2}}；$N=8$ 时为 {{get:ino.shuffle_cv_compare.layers.pool.pixel.delta_acc.0|spp:2}} 个百分点，再次复现了小 N 负、大 N 正的转换），而通道掩码在 `pool` 的 Δ 只剩 {{get:ino.shuffle_cv_compare.layers.pool.channel.delta_acc.3|spp:2}} 个百分点（95% CI {{get:ino.shuffle_cv_compare.layers.pool.channel.delta_ci95.3|ppci:2}} 擦边跨 0），逐元素掩码为 {{get:ino.shuffle_cv_compare.layers.pool.elem.delta_acc.3|spp:2}} 个百分点（CI 跨 0）。
4. **一句话总结变异性来源**：外部输入像素噪声之所以能在 `pool` 上形成强相关并限制大群体线性解码，是因为**同一批扰动像素被不同通道的卷积核与重叠感受野共同读取**，噪声在传播中被“跨通道绑定”；而测试时临时加的独立随机失活掩码（尤其逐元素掩码）本质上更接近“各单元各自的私有波动”，方差虽大，却并不自动产生那种限制群体编码的跨通道相关结构。这也是与 Pan et al. (2024) 对照时必须强调的边界：Pan 等研究的是训练/前向传播全网络累积的 dropout 相关变异，而本文是在单个层输出处注入瞬时掩码，两者相关变异来源和累积层级不同，不能混称同一机制。

### 8.3 等总方差激活噪声协方差探针：检验 Preble et al. (2026) 的几何命题

Preble、Venkatesh、Mihalas 与 Harris（2026，arXiv:2606.13801，arXiv 官网核实摘要）的核心发现是：**利用“修改输入与干净输入下激活的协方差”构造结构化相关噪声注入人工网络，可以显著提升网络对对抗攻击和自然图像修改的鲁棒性**；同时他们也发现结构效应具有扰动类型特异性（自然图像修改的噪声结构跨修改类型迁移较差，而对抗攻击的噪声结构可跨攻击类型泛化）。

本项目的探针是对这一思想的**简化矩匹配检验**（不是原方法复现，边界写清）：在预训练 ResNet-20（`eval()` 模式、权重完全固定）的 **`fc` 输入端（`pool` 64 维激活）**叠加高斯随机向量 $\boldsymbol\eta \sim \mathcal N(\mathbf 0, \mathbf K)$。协方差矩阵 $\mathbf K$ 统一缩放到**完全相同的迹** $\mathrm{tr}(\mathbf K)=\gamma\,\mathrm{tr}(\mathbf S_{\mathrm{sig}})$，保证三种结构注入的**总方差一模一样、只差协方差几何方向**（特征值设下限 $10^{-4}\mathrm{tr}(\mathbf K)/64$ 后做 Cholesky 分解保证正定）：

- `isotropic`：$\mathbf K_{\text{iso}} \propto \mathbf I_{64}$（各向同性，向所有特征方向均匀撒噪声）；
- `signal_aligned`：$\mathbf K_{\text{sig}} = (\gamma\,\mathrm{tr}(\mathbf S_{\mathrm{sig}}))\,\mathbf S_{\mathrm{sig}}/\mathrm{tr}(\mathbf S_{\mathrm{sig}})$，其中 $\mathbf S_{\mathrm{sig}}$ 为**干净 `pool` 10 个类均值向量的样本协方差**（沿类均值差异最大的方向注入更多噪声）；
- `empirical_noise`：$\mathbf K_{\text{emp}} \propto \mathbf S_{\text{noise}}$，其中 $\mathbf S_{\text{noise}}$ 为 **$\sigma=0.1$ 外部像素噪声下 `pool` 的试次残差经验协方差**（按底图减去试次均值后的协方差）。

注入强度 $\gamma\in\{0.1, 0.3, 0.6, 1.0\}$（$\gamma$ 是注入总方差与干净类均值信号协方差迹之比），外部输入像素噪声档为 $\sigma_{\text{ext}}\in\{0.05, 0.1\}$，每条件 20 个试次，共 1,500 张主带噪底图。**所有 $\gamma$ 和所有协方差结构之间共用完全相同的外部噪声样本和注入标准正态随机数种子（严格配对）**，95% CI 为 1,500 张底图配对差值 $t$ 区间。与 Preble 方法的本质区别在于：Preble 用**修改图与干净图之间**的协方差针对目标扰动学习噪声结构，而我们测试的是**事先指定的通用协方差（单位阵 / 干净信号协方差 / 外部噪声协方差）**，且网络 `fc` 不做任何重训适配。

![Fig 17. 等总方差不同协方差结构的激活噪声注入对外部像素噪声鲁棒性的影响](figures/fig17_activation_noise_robustness.png)

{{table:preble_probe_table}}

结果是明确的**阴性鲁棒性增益 + 强几何效应**，两点都要诚实报告：

1. **在我们这组预设协方差与未经适配的干净网络上，没有观察到注入内部噪声带来外部扰动鲁棒性的提升**：所有三种结构、所有 $\gamma>0$ 档的准确率都**低于**不注入时的基线（图 17 所有曲线都位于黑色虚线基线下方；即使 $\gamma=0.1$ 最小档，外部 $\sigma=0.05$ 时 `signal_aligned` 也从基线 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.baseline_acc|pct:2}} 略降到 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.signal_aligned.acc.0|pct:2}}）。这与 Preble 报道的“结构化噪声提升鲁棒性”方向**不同**，最直接的解释来自设定差异而非互相否定：Preble 的增益依赖**利用修改图/干净图协方差构造的特定扰动匹配结构**并针对对抗攻击或特定自然图像修改测试；我们注入的是通用单位阵或干净信号协方差，没有把判别边界推离扰动方向，额外加入任何方差对未重训的 `fc` 权重而言都只是净增扰动。因此我们既不宣称“推翻 Preble”，也不宣称“复现了 Preble 的鲁棒性提升”。
2. **在总方差严格相等的前提下，协方差几何对伤害程度的影响巨大（在 $\sigma_{\text{ext}}=0.05$、$\gamma=1$ 处各向同性伤害幅度约为 `S_sig` 伤害幅度的 {{get:computed.preble_iso_over_sig_damage_ratio_s005|num:2}} 倍）**：同样是外部 $\sigma=0.05$、$\gamma=1.0$ 的最大注入档，各向同性噪声把准确率从 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.baseline_acc|pct:2}} 砸到 **{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.isotropic.acc.3|pct:2}}**（相对基线 **{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.isotropic.diff_vs_baseline.3|spp:2}} 个百分点**，95% CI {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.isotropic.diff_ci95.0.3|spp:2}} 到 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.isotropic.diff_ci95.1.3|spp:2}}），而沿信号协方差 `S_sig` 只降到 **{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.signal_aligned.acc.3|pct:2}}**（差值 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.signal_aligned.diff_vs_baseline.3|spp:2}} 个百分点），沿经验噪声协方差也只降到 **{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.empirical_noise.acc.3|pct:2}}**（{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.empirical_noise.diff_vs_baseline.3|spp:2}} 个百分点）。外部 $\sigma=0.1$ 下方向一致：基线 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.1.baseline_acc|pct:2}} 在各向同性注入后跌到 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.1.curves.isotropic.acc.3|pct:2}}（{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.1.curves.isotropic.diff_vs_baseline.3|spp:2}} 个百分点），而 `signal_aligned` 保持在 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.1.curves.signal_aligned.acc.3|pct:2}}（仅 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.1.curves.signal_aligned.diff_vs_baseline.3|spp:2}} 个百分点，95% CI {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.1.curves.signal_aligned.diff_ci95.0.3|spp:2}} 到 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.1.curves.signal_aligned.diff_ci95.1.3|spp:2}}）。

为什么各向同性噪声比沿 `S_sig` 或 `S_noise` 的噪声**毒得多**（在总方差相同的情况下）？从 `fc` 线性读出的几何看，`fc` 判别不同类别的超平面主要沿少数判别法向 $\mathbf w_{c_1,c_2}$ 区分细粒度特征差异；各向同性噪声 $\mathbf K\propto\mathbf I$ 把方差均匀铺到全部 64 个正交方向上（包括 `fc` 最敏感的那些高判别权重方向），对 margin 方差的贡献是 $\mathbf w^\top \mathbf I \mathbf w = \|\mathbf w\|^2$ 全额计入。而 `S_sig`（类均值协方差）的方差高度集中在**整体亮度/尺度/激活范数等少数大类主导方向上**，这些方向的特征模式虽然方差大，但与细粒度区分超平面的法向重叠较少（甚至部分落在被 ReLU 截断或 GAP 均值化的零空间/弱权重子空间内），因此在迹（总方差）相同的情况下对决策 margin 的实际扰动更小。这一点用 $w^\top K w$ 一行公式就能说清：**破坏分类决策的不是噪声的总方差 $\mathrm{tr}(\mathbf K)$，而是噪声协方差在判别权重方向上的二次型 $\mathbf w^\top \mathbf K \mathbf w$**——这也正是 Preble et al. (2026) “结构比总量重要”的核心思想在另一个方向上的独立印证。

---

## 9. 扩展 E2：连续刺激维度——旋转角调谐、群体解码与 Fisher 信息 / CRB

前三个 RQ 的刺激变量都是离散的 10 个类别。课件 L4 第 39–40 页和第 48–49 页讨论的群体解码、Fisher 信息与 Cramér–Rao 下界（CRB）天然面向**连续刺激变量**（如方向角 $\theta$）。CIFAR-10 图像是正方形，自然存在连续可控的物理几何参数——**平面内旋转角 $\theta \in [0,360)^\circ$**。

### 9.1 刺激构造与旋转伪影控制

对 20 张独立抽取的底图（`rot` 池，每类 2 张，与 `clean`/`noisy`/`rob` 完全互斥），用仿射网格采样将底图旋转角度 $\theta \in \{0^\circ, 10^\circ, \dots, 350^\circ\}$（共 36 个角度，覆盖完整圆环）。具体预处理为：

1. 旋转前统一做高斯预模糊（核大小 $5\times5$，高斯核标准差 $\sigma_{\text{blur}}=0.8$ 像素），减小 `grid_sample` 双线性插值在不同角度（$0^\circ$ 不需要插值、$45^\circ$ 插值最强）造成的**角度依赖性插值模糊伪影**——若不预模糊，单元激活会系统性地在 $0^\circ,90^\circ,\dots$ 高于斜角，那是重采样伪影而不是真实方向调谐；
2. 旋转采用双线性插值、`reflection`（镜像反射）边界填充，避免零填充把黑色外框注入画面；
3. 每个（底图 $\times$ 角度）组合加独立高斯像素噪声（档 $\sigma\in\{0.02, 0.05\}$）并截断 $[0,1]$，共 $T=30$ 个独立试次，网络处于 `eval()` 模式。

### 9.2 调谐曲线拟合、奇偶试次分半与预注册门槛

采用**环形傅里叶级数（$M=3$）**拟合调谐均值曲线。对单元 $u$，设计矩阵 $\Phi(\theta) = [1, \cos\theta, \sin\theta, \dots, \cos 3\theta, \sin 3\theta]$（维度 $P=7$）：

- **分半防过拟合**：试次按序号奇偶分半，偶数序号试次（$t=0,2,\dots,28$，共 $T_{\text{fit}}=15$ 个）用于估计均值 $\hat{\boldsymbol\mu}_{\text{fit}}$ 与傅里叶系数 $\mathbf c_u = \Phi^\dagger \hat{\boldsymbol\mu}_{\text{fit}}$（`pinv` 最小二乘），奇数序号试次（$t=1,3,\dots,29$，共 $T_{\text{test}}=15$ 个）完全独立地用于计算留出决定系数 $R^2$ 和解码器测试误差。因此曲线拟合与解码测试之间没有试次共享。
- **跨 $\theta$ 不变的噪声方差假设**：$v_u$ 取偶数试次拟合半在该底图、36 个角度上合并估计的试次方差（对角同方差模型；设小方差下限 $10^{-6}\times$ 正均值方差防除零）。
- **调谐信噪比与预注册门槛**：定义调谐幅度与试次标准差之比 $\mathrm{SNR}_{\text{tune},u} = (\max_\theta \mu_u(\theta) - \min_\theta \mu_u(\theta)) / \sqrt{v_u}$。事先规定在 $\sigma=0.05$ 下若某层满足“留出 $R^2>0.3$ 的活跃单元比例 $\ge 30\%$ 且调谐 SNR 中位 $\ge 1.0$”则判定预注册调谐门槛通过。

{{table:rotation_gate_table}}

`pool` 和 `layer3` 的门槛均以明显优势**通过**：`pool` 活跃单元的留出 $R^2$ 中位数达 **{{get:rot.pilot_gate_sigma_005.pool.median_heldout_R2|num:3}}**，**{{get:rot.pilot_gate_sigma_005.pool.frac_units_heldout_R2_gt_0.3|pct:1}}** 的单元 $R^2>0.3$，调谐幅度/试次标准差中位达 {{get:rot.pilot_gate_sigma_005.pool.median_tuning_snr_amp_over_sd|num:2}}；`layer3` 留出 $R^2$ 中位也有 {{get:rot.pilot_gate_sigma_005.layer3.median_heldout_R2|num:3}}（{{get:rot.pilot_gate_sigma_005.layer3.frac_units_heldout_R2_gt_0.3|pct:1}} 单元 $R^2>0.3$）。这说明 CNN 中层与汇聚层单元确实具有稳健、可跨试次复现的**连续角度调谐特性**（类似视觉皮层方向/朝向选择性的粗粒度对应）。

### 9.3 解码器、Fisher 信息与 CRB 的公式与实现

- **高斯最大似然解码（对角同方差高斯）**：单次试次群体激活向量 $\mathbf r$（取全部活跃单元）的对数似然（去掉与 $\theta$ 无关的常数项）为

$$\ln p(\mathbf r \mid \theta) = -\frac{1}{2}\sum_{u} \frac{\big(r_u - \mu_u(\theta)\big)^2}{v_u} \quad\Longleftrightarrow\quad \ell(\theta) = \sum_{u} \frac{r_u \mu_u(\theta)}{v_u} - \frac{1}{2}\sum_{u} \frac{\mu_u(\theta)^2}{v_u},$$

在步长 $0.5^\circ$ 的稠密圆环网格（720 个格点）上求 $\hat\theta_{\mathrm{MLE}} = \arg\max_\theta \ell(\theta)$。注意代码（`circular_mle`）显式保留了 $-\frac{1}{2}\sum \mu_u(\theta)^2/v_u$ **模板能量项**（当各角度总调谐能量不完全相等时不能略去）。
- **圆重心解码（Circular COM）**：参照课件 L4 第 44 页质心思想在圆环上的标准形式——各单元偏好角 $\theta_{\text{pref},u}$（拟合曲线在稠密网格上的最大值位置），基线取拟合曲线最小值 $b_u = \min_\theta \mu_u(\theta)$，权重 $w_u = \max(r_u - b_u, 0)$，估计角为

$$\hat\theta_{\mathrm{COM}} = \operatorname{atan2}\!\left(\sum_u w_u \sin\theta_{\text{pref},u},\ \sum_u w_u \cos\theta_{\text{pref},u}\right) \pmod{360^\circ}.$$

- **局部 Fisher 信息与 CRB**：在独立同方差高斯似然下，$\mathrm{Var}_{\text{Fisher}}\big(\hat\theta\big)$ 的 Fisher 信息为对数似然对 $\theta$ 一阶导平方的期望。由解析导数 $\mu_u'(\theta)$（对 $\theta$ 以弧度求导后乘 $(\pi/180)^2$ 换算到每度平方 $\mathrm{deg}^{-2}$）得

$$I_F(\theta) = \left(\frac{\pi}{180}\right)^2 \sum_{u} \frac{\big[\mu_u'(\theta)\big]^2}{v_u},\qquad \mathrm{CRB}(\theta) = \frac{1}{I_F(\theta)}.$$

CRB 等效 RMSE 参考为 $\sqrt{\mathrm{CRB}(\theta)}$（$\theta$ 处局部无偏估计的理论方差下界开方），整体标量参考取 36 个角度 CRB 的均值 $\overline{\mathrm{CRB}}$ 再开方（记为“CRB 对应 RMSE”）。误差一律使用**环形包裹误差** $e(\hat\theta,\theta) = \big((\hat\theta - \theta + 180^\circ) \bmod 360^\circ\big) - 180^\circ \in [-180^\circ, 180^\circ)$，避免 $359^\circ$ 估计与 $0^\circ$ 真值被算成 $359^\circ$ 大误差；每张底图的指标为该底图所有角度与试次的平均，再在 20 张底图上报告中位数。

### 9.4 结果：MLE 优于 COM，CRB 差距的实验归因

![Fig 18. 连续旋转调谐曲线、群体 Fisher 信息、分角度 RMSE 与多基准对比](figures/fig18_continuous_tuning_fisher_crb.png)

{{table:rotation_table}}

{{table:rotation_diag_table}}

*注（表格比值口径）*：`median_ratio_mse_to_crb` 是**先对每张底图求 36 角度的平均 MSE 与平均逐点 CRB 的比值，再对 20 张底图取中位数**（中位数之比不等于比值的中位数，因此不要直接用表中的两个 RMSE 中位数平方相除来核对它）；同理 `median_ratio_mse_sim_to_crb` 是模拟噪声比值的中位数。所有 RMSE 都是“每张底图整体 RMSE 跨 20 张底图的中位数”。

这套结果把 Fisher/CRB 分析讲出了一个**自洽验证 + 机制归因**的完整故事，而不是简单展示“理论线远低于实测线”：

1. **高斯 MLE 显著优于圆重心 COM**：在 $\sigma=0.05$ 时，`pool` 高斯 MLE 的整体 RMSE 中位为 **{{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_deg|num:2}}°**，而圆重心 COM 达 **{{get:rot.results_by_sigma.0.05.pool.median_rmse_com_deg|num:2}}°**（`layer3` 差距更悬殊：MLE **{{get:rot.results_by_sigma.0.05.layer3.median_rmse_mle_deg|num:2}}°** vs COM **{{get:rot.results_by_sigma.0.05.layer3.median_rmse_com_deg|num:2}}°**）。COM 只做线性加权平均，忽略了偏好角重叠的基线背景与多峰调谐结构，在非高斯重尾调谐曲线上偏差很大；考虑完整平方残差（模板均值与模板能量）的 MLE 明显更准。
2. **Fisher 信息与 CRB 的数学实现经“独立高斯模拟基准”严格验证**：直接拿真实 ANN 激活与对角高斯 CRB 比，无法区分“CRB 公式/代码算错”与“真实数据不满足高斯独立假设”。为此我们在拟合好的调谐曲线均值 $\mu_{\text{fit}}(\theta)$ 附近**人工生成严格独立同方差高斯噪声**（每角度 30 个模拟试次），用同一个 `circular_mle` 解码器测试：在 `layer3` 上，独立高斯模拟 MLE 的 MSE/CRB 比值中位在 $\sigma=0.02$ 和 $\sigma=0.05$ 分别为 **{{get:rot.results_by_sigma.0.02.layer3.median_ratio_mse_sim_to_crb|num:3}}** 和 **{{get:rot.results_by_sigma.0.05.layer3.median_ratio_mse_sim_to_crb|num:3}}**——几乎精确等于理论值 1！在 `pool` 上该比值为 {{get:rot.results_by_sigma.0.02.pool.median_ratio_mse_sim_to_crb|num:3}} 和 {{get:rot.results_by_sigma.0.05.pool.median_ratio_mse_sim_to_crb|num:3}}（略大于 1，源于有限样本下宽调谐曲线似然偏离局部二次型、非渐近效率略损，RMSE 对应为 {{get:rot.results_by_sigma.0.05.pool.median_rmse_sim_indep_gauss_deg|num:2}}° 对 CRB {{get:rot.results_by_sigma.0.05.pool.median_rmse_crb_equiv_deg|num:2}}°）。这证明 **Fisher 公式、单位换算与 MLE 实现本身是正确且自洽的**；真实数据 MSE 远高于 CRB（实测 MSE/CRB 中位在 `pool` $\sigma=0.05$ 为 {{get:rot.results_by_sigma.0.05.pool.median_ratio_mse_to_crb|num:2}}），只能来自真实数据偏离“对角独立高斯 + 精确曲线模型 + 局部无偏”这三条假设。
3. **归因一：跨单元噪声相关（trial-shuffle 去相关干预）**。CRB 公式假设各单元噪声独立，把它们的局部 Fisher 信息简单相加 $\sum (\mu')^2/v_u$，相当于默认 64 个单元的噪声能彼此独立地平均抵消。但前面已证明 `pool` 有强跨单元正相关。我们在留出测试试次中**对每个角度内的试次轴跨单元独立打乱**（保持均值和方差、只去掉同步共涨落）再用同一解码器测试：在 $\sigma=0.05$ 下，`layer3` MLE RMSE 中位从 **{{get:rot.results_by_sigma.0.05.layer3.median_rmse_mle_deg|num:2}}° 降到 {{get:rot.results_by_sigma.0.05.layer3.median_rmse_mle_shuffled_deg|num:2}}°**，`pool` 从 **{{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_deg|num:2}}° 降到 {{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_shuffled_deg|num:2}}°**！去相关让解码误差大幅收窄（尽管尚未回到 CRB 水平，剩余差距由下述两点解释），直接证明**跨单元同步涨落把单次角度估计整体推向错误方向，是实测误差超出对角高斯 CRB 的首要原因之一**。
4. **归因二：调谐曲线模型失配**。CRB 公式里的 $\mu_u(\theta)$ 是真实条件均值曲线，而我们用的是 $M=3$ 傅里叶截断曲线。图 18A 的散点与拟合线显示部分单元的调谐轮廓并非光滑三阶正弦。我们计算归一化模型残差 $\frac{1}{36\,U}\sum_{a,u}\big(\hat\mu_{u,\text{test}}(\theta_a) - \mu_{u,\text{fit}}(\theta_a)\big)^2 / v_u$：若傅里叶模型完全正确，在奇偶分半各 15 试次下其理论期望仅为 $\frac{1}{15}+\frac{1}{15}\approx0.1333$（两半均值估计各自的抽样方差之和）。实测该比值的中位数在 `layer3` 为理论期望的 **{{get:rot.results_by_sigma.0.05.layer3.model_resid_excess_ratio_median|num:2}} 倍**（$\sigma=0.02$ 时达 {{get:rot.results_by_sigma.0.02.layer3.model_resid_excess_ratio_median|num:2}} 倍），在 `pool` 为 **{{get:rot.results_by_sigma.0.05.pool.model_resid_excess_ratio_median|num:2}} 倍**（$\sigma=0.02$ 时达 {{get:rot.results_by_sigma.0.02.pool.model_resid_excess_ratio_median|num:2}} 倍）。曲线拟合残差超出纯抽样方差，意味着解码时“真实均值函数”与“似然里写入的 $\mu_u(\theta)$”之间存在系统偏差，MLE 会朝错误模板拟合方向偏移。
5. **归因三：CRB 只管“局部方差”，不管“全局多峰跳峰离群误差”——也是理解 pool 大 RMSE 的关键**。看表 `rotation_diag_table` 里**绝对角误差的中位数**：在 $\sigma=0.05$ `pool` 上，实测 MLE 的**绝对角误差中位数只有 {{get:rot.results_by_sigma.0.05.pool.median_abs_ang_err_mle_deg|num:2}}°**（远小于 {{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_deg|num:2}}° 的 RMSE！），而 RMSE 之所以被拉到 {{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_deg|num:2}}°，是因为存在少量“跳到相距很远的错误峰”的大偏差试次——实测 **$|e|>60^\circ$ 的误差占比中位数高达 {{get:rot.results_by_sigma.0.05.pool.median_frac_err_gt_60deg_mle|pct:1}}**，而同样 MLE 在独立高斯模拟中的 $|e|>60^\circ$ 占比只有 **{{get:rot.results_by_sigma.0.05.pool.median_frac_err_gt_60deg_sim|pct:2}}**。角度似然函数在 $[0,360)$ 圆环上有多个局部峰，一旦噪声让错误的峰略占优势，MLE 的误差就是几十度甚至上百度的跳变；**CRB 是对“估计量围绕真值的无偏局部方差”的下界，本来就不约束多峰似然下的全局离群跳变概率**（在统计理论中，这类全局行为需用 Barankin 界等非局部下界或后验尾部概率分析，而非 CRB）。这也解释了为什么 CRB 与 RMSE 在 `pool` 的比值差异大于 `layer3`：`pool` 只有 64 个较宽调谐的单元，调谐曲线重叠度更高、全局多峰竞争更强；而 `layer3` 有 512 个调谐更尖锐的单元，多峰跳变比例极低（`layer3` $\sigma=0.05$ 绝对误差中位只有 {{get:rot.results_by_sigma.0.05.layer3.median_abs_ang_err_mle_deg|num:2}}°，去相关后整体 RMSE 已降到 {{get:rot.results_by_sigma.0.05.layer3.median_rmse_mle_shuffled_deg|num:2}}°）。

这一小节给出的方法论启示比单纯摆一条 CRB 线更有价值：**在环形刺激估计中报告解码精度，必须同时区分典型误差（绝对误差中位数）与重尾跳变误差（RMSE、$|e|$ 大偏差比例），并用独立高斯模拟与去相关干预把理论下界和真实噪声结构之间的桥梁搭起来。**

---

## 10. 扩展 E3：训练分布与外部效度——噪声增强训练、新底图与非高斯噪声

### 10.1 噪声增强训练对照（核心问题：架构不能抗噪，还是训练分布太窄？）

前文看到预训练 ResNet-20 在 $\sigma=0.1$ 像素噪声下 10 类正确率跌到 {{get:na.per_sigma.0.1.acc10_base|pct:2}}。一个自然的替代解释是：ResNet-20 这种小型网络**本身**不具备抗噪表征能力；另一个解释是：**基线模型只在干净自然图像分布上训练过，权重没有学习去抑制这类分布外像素扰动方向**。

为检验同一架构在加入噪声训练后能否获得强抗噪表征，我们从零开始（随机初始化 `pretrained=False`，同架构 ResNet-20）训练一个**噪声增强模型（M10-D 对照）**，并与预训练基线在**完全相同的底图和完全相同的噪声样本**上做配对评估。该对比直接检验“同架构能否达到”，但不是与基线仅噪声开关不同的匹配消融：两个模型的完整训练流程、初始化与权重来源不同，因此不能把全部差值都解释为噪声增强的独立因果效应。训练协议严格隔离测试集：

| 训练设置项 | 实际设定 |
| --- | --- |
| 拟合数据 | 只用 CIFAR-10 **训练集**的 50,000 张分层划分为 **45,000 张训练**（每类 4,500 张）+ **5,000 张内部验证**（每类 500 张）；CIFAR-10 测试集**从不参与训练、超参调节或 checkpoint 挑选** |
| 噪声增强分布 | 训练时**每个样本独立**从离散集合 $\{0, 0.02, 0.05, 0.1, 0.2\}$ 均匀抽取 $\sigma$（即 20% 样本保持干净、其余 80% 均分四档带噪），加高斯噪声后截断到 $[0,1]$ |
| 常规图像增广与顺序 | 标准 `RandomCrop(32, padding=4)` + `RandomHorizontalFlip` 在加噪前施加；顺序为：随机裁剪/翻转 → 加像素高斯噪声 → 截断 $[0,1]$ → 通道标准化 |
| 优化器与学习率 | SGD，初始学习率 `lr=0.1`，动量 `momentum=0.9`，权重衰减 `weight_decay=5e-4`，余弦退火 `CosineAnnealingLR(T_max=160)` 降至 0；交叉熵损失，AMP 混合精度，批大小 128 |
| 训练轮数与权重选取规则 | 共 160 个 epoch（实测用时 {{get:traindone.total_seconds|num:1}} 秒）。**主报告统一使用事先指定的第 160 轮最终权重 `m10d_final.pt`**（训练前预注册终点，不根据测试集表现挑 epoch；内部验证干净准确率最高仅另存备查，不作主结果）。最终 epoch 内部验证干净准确率 {{get:train_last.val_clean_acc|pct:2}}、内部验证 $\sigma=0.1$ 准确率 {{get:train_last.val_s01_acc|pct:2}}，与全测试集结果高度一致 |
| 配对评估 | 在测试集同一批 1,500 张 `noisy` 底图上，使用与基线**相同的噪声种子和配对生成机制**（同底图同 trial 序号生成相同基础高斯张量 $\mathbf Z$，故增强模型和基线吃的是同一批加噪图像），输出单试次正确率、逐底图配对差值及 1,500 底图配对 $t$ 区间 |

![Fig 19. 基线干净训练模型与噪声增强模型在相同输入试次上的抗噪表现与线性探针对比](figures/fig19_noise_augmentation_robustness.png)

{{table:m10d_robustness}}

核心结果具有很强的说服力：

1. **干净性能代价极小**：在全 CIFAR-10 测试集 10,000 张干净图像上，基线准确率为 **{{get:na.clean_accuracy.full_cifar10_test_baseline|pct:2}}**，噪声增强模型为 **{{get:na.clean_accuracy.full_cifar10_test_noise_aug|pct:2}}**——干净准确率只下降了 **{{get:computed.clean_full_drop_pp|num:2}} 个百分点**。这不是用“大幅牺牲干净识别”换来的虚假抗噪。
2. **带噪鲁棒性出现数量级跃升**：在 $\sigma=0.05$ 下，10 类正确率从基线的 {{get:na.per_sigma.0.05.acc10_base|pct:2}} 跃升至增强模型的 **{{get:na.per_sigma.0.05.acc10_aug|pct:2}}**（配对提升 **{{get:na.per_sigma.0.05.diff_aug_minus_base_ci95|ppci:2}} 个百分点**）；在 $\sigma=0.1$ 下，从 {{get:na.per_sigma.0.1.acc10_base|pct:2}} 跃升至 **{{get:na.per_sigma.0.1.acc10_aug|pct:2}}**（提升 **{{get:na.per_sigma.0.1.diff_aug_minus_base_ci95|ppci:2}} 个百分点**！）；在 $\sigma=0.2$ 下，从 {{get:na.per_sigma.0.2.acc10_base|pct:2}} 提升到 **{{get:na.per_sigma.0.2.acc10_aug|pct:2}}**（{{get:na.per_sigma.0.2.diff_aug_minus_base_ci95|ppci:2}} 个百分点）；即使噪声大到 $\sigma=0.4$（训练时从未见过的最高训练档 $\sigma=0.2$ 的两倍），增强模型仍保持 {{get:na.per_sigma.0.4.acc10_aug|pct:2}}（基线仅 {{get:na.per_sigma.0.4.acc10_base|pct:2}}），表现出对未训练更高噪声强度的外推能力。
3. **猫狗二选一阈值/判据层面同样大幅抗噪，且低噪端存在诚实的交叉权衡**：图 19B 猫狗 2AFC 在**与 SDT 完全相同的半 B 留出底图**上评估（基线 `pc` 与 SDT `net_default_pc` 数值一致到小数点后 9 位，代码内有 `1e-9` 一致性断言；AUC 已核对为以 cat 为正类标签 `y=(label==cat)`、分数为 `logit_cat-logit_dog` 计算）。在最低噪声 $\sigma=0.01$ 时，基线默认判据更锐利，猫狗正确率为 {{get:na.per_sigma.0.01.pair_2afc_pc_base|pct:2}}（AUC {{get:na.per_sigma.0.01.pair_2afc_auc_base|num:4}}），增强模型默认判据略保守、正确率为 {{get:na.per_sigma.0.01.pair_2afc_pc_aug|pct:2}}（AUC {{get:na.per_sigma.0.01.pair_2afc_auc_aug|num:4}}）；但噪声稍一增大两条线立即交叉，到 $\sigma=0.05$ 增强模型猫狗默认判据正确率已达 {{get:na.per_sigma.0.05.pair_2afc_pc_aug|pct:2}}（基线 {{get:na.per_sigma.0.05.pair_2afc_pc_base|pct:2}}），$\sigma=0.1$ 时达 **{{get:na.per_sigma.0.1.pair_2afc_pc_aug|pct:2}}**（基线仅 {{get:na.per_sigma.0.1.pair_2afc_pc_base|pct:2}}），猫狗 AUC 在 $\sigma=0.1$ 时为 **{{get:na.per_sigma.0.1.pair_2afc_auc_aug|num:3}}** 对基线的 {{get:na.per_sigma.0.1.pair_2afc_auc_base|num:3}}。如实呈现低噪端的微弱劣势与噪声端的大幅优势，说明结果不是平滑美化出来的曲线。

#### 增强模型的内部表征本身是否变得更抗噪？——干净固定探针证据

仅仅看到增强模型 `logits` 抗噪，还可能是“它的 `fc` 最后一层学会了特殊的带噪补偿权重，而内部特征仍然一团糟”。为回答这一点，我们分别对基线和增强模型的 `pool`、`layer3` 提取带噪激活，比较两种外部线性读出：**各自在干净训练集上拟合、在带噪试次上固定不变的“干净固定探针”**，以及**在带噪试次上做 3 折 CV 重拟合的探针**（基线模型探针只用 `clean_train` 1,400 张拟合；增强模型干净固定探针用与增强模型训练划分一致的干净训练图特征拟合，详细实现见 `src/analyze_noise_aug.py`，两个模型的干净固定探针都在**完全相同的 1,400 张 `clean_train` 底图**上拟合——分别取基线模型与增强模型在这 1,400 张干净图上的前向激活，用相同的 `C={{get:cfg.LR_C_CLEAN|num:1}}` 与训练折 scaler 规则拟合后固定）。

{{table:m10d_probes}}

表格进一步显示，两个模型的差异并不只体现在最终 `fc` 权重：

- **基线模型**在 $\sigma=0.1$ 时，干净固定探针（pool {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_clean_fixed|pct:2}}）与重拟合探针（pool {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:2}}）之间相差 {{get:computed.base_pool_01_refit_minus_cf_pp|num:2}} 个百分点——干净学到的线性边界完全切不准带噪类簇，必须换一个新边界才能找回部分信息。
- **噪声增强模型**在 $\sigma=0.1$ 时，**只学干净数据的固定探针**就已经达到 `pool` **{{get:na.layer_probes_clean_fixed.aug.pool.4|pct:2}}**、`layer3` **{{get:na.layer_probes_clean_fixed.aug.layer3.4|pct:2}}**（远高于基线干净固定探针的 {{get:na.layer_probes_clean_fixed.base.pool.4|pct:2}}）；而在增强模型带噪数据上**重拟合**探针，准确率只是 `pool` **{{get:na.layer_probes_noise_refit.aug.pool.4|pct:2}}**（与干净固定的差值绝对值仅 {{get:computed.aug_pool_01_abs_refit_cf_diff_pp|num:2}} 个百分点）和 `layer3` **{{get:na.layer_probes_noise_refit.aug.layer3.4|pct:2}}**（与干净固定的 {{get:na.layer_probes_clean_fixed.aug.layer3.4|pct:2}} 相比差异已在零附近）！
- 在这个噪声增强训练实例中，**网络内部表征几何同样表现出抗噪稳定性**，差异不可能只由 `fc` 权重解释：同一类别在噪声扰动下的激活仍大多落在干净类簇边界内侧，干净学得的线性边界无需重拟合即可使用。与“信号方向同噪声方差主轴解耦”的解释一致，但现有对照不能把这一几何差异全部唯一归因于噪声增强；要分离训练配方与噪声本身的贡献，需要增加同流程、同初始化、仅噪声开关不同的匹配对照。

### 10.2 外部效度稳健性：独立新底图池与均匀分布非高斯噪声

最后检验 RQ3 的“干净固定崩溃、重拟合部分恢复”是否只是特定底图抽样或特定高斯噪声形状的巧合。我们测试两个外部扰动条件（均针对 `pool` 和 `layer3` 报告，下面表取 `pool`）：

- **独立新底图池（M10-A，`rob` 池）**：使用从未参与任何模板/阈值训练的另外 1,500 张底图（每类 150 张），高斯噪声 $\sigma\in\{0.01,0.05,0.1,0.2\}$（20 试次/底图），干净固定探针直接从主实验 `clean_train` 迁移过来不做任何重新训练，重拟合探针在该新池内部做 3 折 `GroupKFold`（`C={{get:cfg.LR_C_NOISY|num:1}}`）。
- **均匀分布像素噪声（M10-B）**：把输入噪声从高斯分布换成 $U(-\sqrt{3}\sigma,+\sqrt{3}\sigma)$ 均匀分布（截断前标准差同为 $\sigma$），同样有界非高斯形状（峰度不同），底图仍为主 `noisy` 池。

![Fig 20. 独立底图池、均匀分布像素噪声与主实验条件下的重拟合读出对照](figures/fig20_robustness_checks.png)

{{table:robustness_table}}

在 $\sigma=0.1$ 下：

- 独立新底图池（高斯噪声）网络 logits 为 {{get:rob.rob_pool_gaussian.pool.0.1.net|pct:2}}、干净固定 LR 为 {{get:rob.rob_pool_gaussian.pool.0.1.clean_fixed|pct:2}}、重拟合 LR 为 **{{get:rob.rob_pool_gaussian.pool.0.1.noise_refit|pct:2}}**，重拟合相对网络的配对提升为 **{{get:rob.rob_pool_gaussian.pool.0.1.refit_minus_net_ci95|ppci:2}} 个百分点**——与主底图池的 {{get:rob.main_gaussian_reference.pool.0.1.refit_minus_net|ppci:2}} 个百分点几乎完全一致（置信区间高度重叠）；
- 均匀分布像素噪声下，网络 logits 为 {{get:rob.uniform_noise.pool.0.1.net|pct:2}}、干净固定 LR 为 {{get:rob.uniform_noise.pool.0.1.clean_fixed|pct:2}}、重拟合 LR 为 **{{get:rob.uniform_noise.pool.0.1.noise_refit|pct:2}}**，重拟合相对网络提升为 **{{get:rob.uniform_noise.pool.0.1.refit_minus_net_ci95|ppci:2}} 个百分点**。图 20B 的高斯与均匀噪声曲线均使用同一个主 `noisy` 底图池；所有测试噪声档上的对应曲线几乎重合。

结论：**“干净固定线性读出随外推噪声崩溃、噪声重拟合能找回约一半左右损失但仍不能恢复全部”这一 RQ3 核心判断，对底图抽样和像素噪声的概率分布形状（高斯 vs 均匀、同标准差）都是稳健的**，不是某一个随机种子或正态假设下的特例。

---

## 11. 综合讨论与结论

把上述各组实验放在一起，可以用一条统一的线索回答最初的问题：**人工神经网络内部的“神经群体”在噪声下的表现，不能只看单神经元的调谐尖不尖、方差大不大，而要看判别信息储存在哪个子空间、读出权重如何读取、以及噪声方差如何投影到读出判别方向上。** 下面分四个层次总结本项目对 RQ1–RQ4 与扩展问题的回答，并讨论对神经科学类比的启示与边界。

### 11.1 对四个核心研究问题的总结回答

- **RQ1（编码基础）**：CNN 深层人工单元的类别调谐稀疏度确实沿深度增强（`layer3` $S$ 中位 {{get:basics.clean_sparseness.layer3.s_class_median|num:3}}，`pool` {{get:basics.clean_sparseness.pool.s_class_median|num:3}}，远高于浅层中位水平（`relu` 与 `layer1` 分别为 {{get:basics.clean_sparseness.relu.s_class_median|num:3}} 和 {{get:basics.clean_sparseness.layer1.s_class_median|num:3}}）），这与生物视觉腹侧流从 V1 到 IT 感受野逐渐复杂、类别选择性逐渐集中的经典叙事方向一致（课件 L4 第 9 页调谐概念）。但“稀疏”在 ANN 里有两个不可混同的侧面：单图 ReLU 零激活比例在卷积层处于 {{get:basics.clean_sparseness.layer1.zero_fraction_clean_mean|pct:1}}（`layer1` 最低）到 {{get:basics.clean_sparseness.layer3.zero_fraction_clean_mean|pct:1}}（`layer3`）之间，到空间平均后的 `pool` 则降为 0。同时，单空间位置深层单元的单试次涨落很大（$\sigma=0.1$ 时 `layer2`、`layer3` 单点 $\mathrm{CV}^2$ 中位超过 1），说明外部像素噪声对单个深层空间位置的感受野输入造成了剧烈冲击；空间平均（GAP / `pool`）通过跨位置汇聚把 $\mathrm{CV}^2$ 压到单点的约四分之一（比例 {{get:computed.pool_cv2_at_01_over_layer3_single_cv2|num:3}}）。
- **RQ2（神经测量与心理测量阈值）**：在判据与感受性严格分离、代表单元在半 A 选出后在半 B 独立测试的条件下，ResNet-20 的群体行为抗噪能力**显著优于单个固定神经元**，方向与 Britten et al. (1992) 在 MT 区观察到的“单神经元阈值≈心理物理阈值”（课件 L4 第 31 页）相反。猫狗任务中，网络 margin（半 A 学判据）的 75% 阈值 $\sigma^*={{get:sdt.thresholds.net_margin_learnA_pc.sigma_star|num:4}}$，代表高 AUC 单神经元 #{{get:sdt.best_unit_selected_on_halfA.unit_index|int}} 为 {{get:sdt.thresholds.unit_rep_learnA_pc.sigma_star|num:4}}，中位表现固定代表单神经元 #{{get:sdt.median_perf_unit_selected_on_halfA.unit_index|int}} 在最小噪声档已低于 75%；在逐单元各自最优-最差类别对上做的 {{get:sdt.all_units_thresholds.halfA_learned.n_measurable_both|int}} 单元配对比较中，{{get:sdt.all_units_thresholds.halfA_learned.frac_unit_sigma_less_than_net|pct:1}} 单元 $\sigma^*$ 低于同一类别对上的网络 $\sigma^*$（比值中位 {{get:sdt.all_units_thresholds.halfA_learned.median_unit_over_net_ratio|num:3}}）。同时我们发现：**在干净集训练的分类器上直接加 OOD 像素噪声，行为曲线下跌的第一推手往往是判据漂移而非纯感受性归零**（网络默认判据判猫比例从 {{get:sdt.network_default_frac_predict_cat.0|pct:1}} 飙到 {{get:sdt.network_default_frac_predict_cat.4|pct:1}}），若不校准判据或不看 AUC，很容易把判据偏置误读为表征崩溃。
- **RQ3（群体解码与互信息）**：线性探针的重拟合对照把性能损失清楚地拆成两块：**读出失配**（干净固定线性边界对带噪分布偏移不适配，在 $\sigma=0.1$ `pool` 上重拟合可找回 {{get:dec.by_layer.pool.per_sigma.0.1.diff_vs_net_ci95.lr_noise_refit_cv.0|spp:2}} 个百分点左右）与**真实表征信息退化**（即便重拟合权重也只恢复到约 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:1}}，而非回到最低噪声档 $\sigma=0.01$ 的 {{get:dec.by_layer.pool.per_sigma.0.01.acc.net_logits|pct:1}}）。模板解码显示分布内单试次泊松/高斯模板就能解释网络接近全部判别力（低噪泊松 MLE {{get:dec.by_layer.pool.per_sigma.0.01.acc.poisson_mle_full|pct:2}} 对网络 {{get:dec.by_layer.pool.per_sigma.0.01.acc.net_logits|pct:2}}），而分布外噪声下所有固定模板模型一起失效。互信息分析在排除了零值并箱伪影、采用未截断双侧 MM 校正和底图块置换零假设后，证明单神经元 MI 在带噪下明显压缩，但即使 $N=4$ 的小二值词在 $\sigma=0.1$ 仍携带显著高于零假设的类别信息——与“信息退化但未归零”的解码结论互相印证。
- **RQ4（噪声相关）**：噪声相关是否限制编码**不能只看平均 NC 的正负号或均值大小**，而取决于相关协方差在判别超平面法向 $\mathbf w$ 上的投影 $\mathbf w^\top(\Sigma_{\mathrm{noise}}-\mathbf D)\mathbf w$。同一个 ResNet-20 里，跨单元 $r(\mathrm{SC},\mathrm{NC})$ 在 `pool` 高达 {{get:noise.sc_nc.pool.corr_sc_nc_all_valid|num:3}}，但在小群体 $N=4,8$ 时噪声相关表现为课件 p67 的 “Good noise”（打乱去相关反而显著降低准确率），在 $N=32,64$ 时转为 p66 的 “Bad noise”（打乱显著提升准确率，$N=64$ 提升 {{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.4|spp:2}} 个百分点）。受控协方差插值模拟进一步证明，经验协方差 $\Sigma_{\mathrm{real}}$ 的二阶几何足以复现真实数据与打乱数据的绝大部分差距。

### 11.2 扩展分析串起的统一机制链

把第 8–10 节串起来看，可以得到一组相互衔接的机制解释；其中噪声增强部分属于非匹配训练对照，因果归属需单独限定：

1. **噪声源通过结构耦合决定相关几何（E1）**：输入端像素噪声因为被不同通道的感受野共同读取，在网络深层产生了跨通道共享的试次涨落；测试时独立加的随机失活掩码主要产生私有噪声。由此解释了为什么去相关收益在像素噪声下一直延伸到 `pool`（{{get:ino.shuffle_cv_compare.layers.pool.pixel.delta_acc.3|spp:2}} 个百分点），而在掩码条件下只停留在注入层内部（`layer3` 通道掩码 {{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_acc.3|spp:2}} 个百分点，`pool` 降到接近 0）。进一步地，在等总方差注入实验中，$\mathbf w^\top\mathbf K\mathbf w$ 而非 $\mathrm{tr}(\mathbf K)$ 决定噪声对分类的破坏程度——沿 `S_sig` 或 `S_noise` 的噪声比同方差各向同性噪声“温和”得多。这条原理（噪声危害取决于协方差与读出方向的耦合，而非方差总量）同时统一了 RQ4 的 shuffle 符号转换和 Preble 探针的结构差异。
2. **连续刺激下的理论边界由假设前提决定（E2）**：CNN 单元对旋转角有真实、跨试次可复现的调谐（留出 $R^2$ 中位分别为 `layer3` {{get:rot.pilot_gate_sigma_005.layer3.median_heldout_R2|num:2}}、`pool` {{get:rot.pilot_gate_sigma_005.pool.median_heldout_R2|num:2}}），群体高斯 MLE 明显优于简单圆重心 COM；Fisher 信息公式本身经独立高斯模拟基准验证准确（`layer3` 模拟 MSE/CRB 为 {{get:rot.results_by_sigma.0.05.layer3.median_ratio_mse_sim_to_crb|num:3}}）。真实误差远超 CRB 并非“理论失效”，而是同时叠加了跨单元同步噪声相关、有限阶傅里叶曲线拟合失配与环形多峰似然的全局跳峰误差（CRB 只约束局部无偏方差，本就不约束多峰离群跳变）。
3. **同架构可以通过训练获得稳定的抗噪表征（E3）**：混合噪声训练实例仅用 {{get:computed.clean_full_drop_pp|num:2}} 个百分点的干净精度代价，换取了 $\sigma=0.1$ 下 {{get:na.per_sigma.0.1.diff_aug_minus_base_ci95.0|spp:2}} 个百分点的正确率提升，并且其内部表征具备“**干净学得的线性边界直接可读**”的几何稳定性。这排除了“ResNet-20 架构本身无法实现强抗噪”的解释，也与“训练使噪声与判别子空间解耦”的机制一致；但由于缺少仅噪声开关不同的匹配训练对照，不能把观测增益全部归因于噪声增强本身。

### 11.3 对神经科学类比的启示：什么可以借鉴，什么不能照搬

- **可以借鉴的方法论内核**：把 ANN 当作可完全控制实验条件的“模型生物”，非常适合做神经科学里难以做到的**受控干预实验**——在同一份数据上精确打乱单元试次而不改单单元边缘分布（trial-shuffle）、在严格同迹条件下替换噪声协方差矩阵（等方差几何干预）、从零训练同架构模型隔离训练分布因素、以及精确控制底图划分消除选择偏差。这些方法在人工系统上的成功落地，反过来也能启发对生物群体编码数据的分析（例如：对皮层群体做神经-行为阈值比较时，必须区分读出池大小与判据漂移；报告群体 MI 或解码误差时，必须检查零假设是否保留了同刺激试次相关性、CRB 是否被误当成全局误差保证）。
- **不能照搬的生物学解释**：
  - CNN 的“神经元”是通过梯度下降针对 10 类标签监督优化出来的判别特征检测器，层与层之间是严格前馈/残差工程结构，没有生物皮层兴奋/抑制分离（Dale 定律）、侧向抑制回路、脉冲发放动力学与复杂的突触短期可塑性；
  - 像素高斯噪声不是生物视觉面对的自然物理噪声（生物视觉的自然噪声更多来自光子散粒噪声、眼动漂移、感受器采样与内部神经噪声，且低层视觉通路本身在发育中适应了这种统计结构）；
  - 因此本文与 Britten MT 结论的差异，不应被解释为“皮层编码不如 CNN”，而是揭示了**当读出池规模、判据自由度、训练分布与噪声统计改变时，“单神经元是否约等于行为”本身是一个依条件而变的系统性质，而不是普适常数**。

---

## 12. 局限性与可检验的后续方向

本项目在实验纪律和交叉验证上做了严格控制，但仍存在以下明确局限；每条局限同时对应可执行的后续改进方向：

1. **单元抽样而非全群体穷尽记录**：卷积层只随机抽取了 512 个 `(通道, 空间位置)` 单元，`pool` 取了全部 64 通道。抽样引入了子集代表性方差（尤其小 $N$ shuffle 分析中 6 次单元抽样不能完全消除子集间几何差异，置信区间也只反映了底图抽样方差）。后续可在服务器上保存全量 `layer3`（4,096 维）激活，做包含全单元子集重复抽样的分层 bootstrap（同时对底图和单元子集两层重抽样），给出同时包含底图与单元选择不确定性的置信区间。
2. **线性读出假设**：LogReg、对角高斯 MLE 与泊松 MLE 都是线性或对数线性的读出规则。“重拟合线性探针在 $\sigma=0.1$ 只能恢复到约 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:1}}”中的剩余损失严格说是“**对当前线性读出家族不可恢复的损失**”，不排除非线性解码器（MLP、核方法或基于噪声分布重参数化的读出）能恢复更多。后续可用一个小型两层 MLP 探针在同样 GroupKFold 与底图隔离协议下做对照，把“线性不可读”与“信息完全丢失”进一步区分开。
3. **像素噪声属于分布外外部扰动**：像素高斯/均匀噪声覆盖了自然图像的局部相关结构（自然图像像素高度相关，独立像素噪声破坏了这种相关性）。后续可加入更贴近自然退化的扰动（如散粒噪声 Poisson 噪声、离焦模糊、随机遮挡、对比度变化），检验 Britten 式神经-心理阈值接近性是否在生态扰动下部分恢复。
4. **内部掩码只做了单层注入与未重训网络**：内部随机掩码只在 `layer3` 输出注入且基线模型没有按 dropout 训练（Pan et al., 2024 的模型在训练中使用 dropout）。掩码组 $\mathrm{CV}^2$ 与像素噪声也只是网格最接近匹配（高出约 {{get:computed.cv2_elem_excess_pct|num:1}}%–{{get:computed.cv2_chan_excess_pct|num:1}}%），并非精确等 CV²。后续可在训练中引入通道 dropout、并对掩码概率做连续细网格扫描实现 $\mathrm{CV}^2$ 精确匹配（误差 <1%），再在多层同时注入，检验跨层累积的相关结构。
5. **激活噪声探针未优化协方差**：Preble 探针只测试了三种先验固定的协方差（单位阵、`S_sig`、`S_noise`），没有按 Preble 原方法用“目标扰动下修改图与干净图的协方差差”来构造噪声，也没有测试对抗攻击。负结果只否定“任意固定结构噪声都能提升抗噪”，不否定 Preble 的优化协方差方法。后续若要真正复现 Preble，应按其原论文协方差公式构造针对特定扰动的噪声并在相同扰动族上评估。
6. **连续旋转任务底图数较少、似然曲线为有限阶傅里叶近似**：`rot` 池只有 20 张底图（旋转基准每个角度组合本身试次多，但跨底图样本量为 20，底图间中位数代表性有限），调谐拟合采用 $M=3$ 且假设跨角度同方差 $v_u$；未估计跨角度方差函数 $v_u(\theta)$ 与非独立高斯全协方差似然，也未计算非局部下界（如 Barankin 界）。后续可扩充旋转底图至 100 张（需更大划分池或复用已验证独立划分），拟合异方差高斯调谐模型与全协方差高斯似然，分离方差调制与曲线形状对 CRB 的贡献。
7. **噪声增强训练缺少匹配干净对照，且只跑了单一超参方案与预指定终点**：M10-D 与预训练基线的初始化、完整训练配方和权重来源不同，并非仅噪声开关不同的消融，因此当前差值不能全部解释为噪声增强的独立因果效应。后续应以相同初始化、数据划分、常规图像增广、优化器和 epoch 数训练 $\sigma\equiv0$ 的匹配对照，再比较唯一变量为噪声增强时的增益。M10-D 也只验证了固定增强分布 $\{0,0.02,0.05,0.1,0.2\}$、160 epoch cosine 这一种配置，没有扫描噪声权重配比、训练强度或 epoch 数；低噪端增强模型默认判据略保守（2AFC 从 {{get:na.per_sigma.0.01.pair_2afc_pc_base|pct:1}} 降到 {{get:na.per_sigma.0.01.pair_2afc_pc_aug|pct:1}}）也提示干净/带噪配比存在权衡。后续可在匹配对照基础上做小范围超参网格（保持测试集只读，仅用内部验证集选型），并测量增强模型内部 `pool` 的类内/类间距离比随 $\sigma$ 的曲线。
8. **计算与硬件环境依赖**：前向与训练在特定 GPU（RTX 5090）和特定 PyTorch/CUDA 版本上完成，跨硬件重跑可能产生 $10^{-6}$ 量级的浮点非确定性（线性/LogReg 收敛后的点预测在极少数边界样本上可能相差个别 trial），不影响本报告所有三位小数及以上精度的结论。仓库通过 `run_all.py`、环境变量单线程 BLAS 约束与 `build_report.py --verify` 保证了同一环境下的确定性复现与报告字节级一致性。

---

## 13. 复现、数据与代码索引

### 13.1 一键复现与确定性校验

在仓库根目录（大体积激活与权重放在本地磁盘或服务器大盘目录，通过路径配置指定）执行：

```bash
# Linux / macOS 服务器（推荐先设置大盘缓存目录，避免根分区写满）
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TMPDIR=/path/to/bigdisk/tmp MPLCONFIGDIR=/path/to/bigdisk/mpl
export TORCH_HOME=/path/to/bigdisk/torch_cache

# 端到端全流程：提取激活 -> 训练噪声增强模型（--resume 可续训）-> 10 个分析 -> 导出表格 -> 生成报告
python src/run_all.py

# 若服务器已有全部激活 bundle 和 m10d_final.pt，仅重算分析与重建报告：
# 即使 --skip-extract，也会先逐包校验 manifest、数组形状、底图集合、trial 与标签
python src/run_all.py --skip-extract --skip-train

# 校验 报告.md、README.md 与当前 JSON 结果、表格模板字节级一致（不写任何文件）：
python src/build_report.py --verify
```

报告中的全部 Markdown 表格由 `src/export_tables.py` 从 `activations/*_results.json` 直接格式化生成，正文数字由 `src/build_report.py` 通过占位符从 JSON 读取，**不存在手工敲入的实验结果数字**；重算任意模块后执行 `python src/build_report.py` 即可同步更新全文数字和表格，`--verify` 会检查文档是否与模板生成结果逐字节相同。

### 13.2 分析脚本、结果 JSON 与图表对照表

| 分析脚本（均在 `src/`） | 对应结果 JSON（位于 `activations/`） | 输出图（位于 `figures/`，每图均提供 PNG + 矢量 PDF + SVG） | 报告对应章节 |
| --- | --- | --- | --- |
| `extract_activations.py` | `meta.json`（划分、权重哈希、数据集映射）与 `activations/<bundle>/`（`.npy` + `manifest.json`） | 数据基础 | 第 3 节 |
| `analyze_basics.py` | `basics_results.json` | `fig01`–`fig04` | RQ1（第 4 节） |
| `analyze_sdt.py` | `sdt_results.json` | `fig05`–`fig07` | RQ2（第 5 节） |
| `analyze_decoding.py` | `decoding_results.json` | `fig08`–`fig10` | RQ3 解码（第 6.1–6.3 节） |
| `analyze_info.py` | `info_results.json` | `fig11`–`fig12` | RQ3 互信息（第 6.4 节） |
| `analyze_noise.py` | `noise_results.json` | `fig13`–`fig14` | RQ4（第 7 节） |
| `analyze_corr_sweep.py` | `corr_sweep_results.json` | `fig15`、`figA1` | 扩展 E1.1（第 8.1 节） |
| `analyze_internal_noise.py` | `internal_noise_results.json` | `fig16`–`fig17` | 扩展 E1.2–E1.3（第 8.2–8.3 节） |
| `analyze_continuous_stimulus.py` | `rotation_results.json` | `fig18` | 扩展 E2（第 9 节） |
| `train_noise_aug.py` + `analyze_noise_aug.py` | `audit/m10d_train_log.jsonl` + `noise_aug_results.json`（权重 `checkpoints/m10d_final.pt`） | `fig19` | 扩展 E3.1（第 10.1 节） |
| `analyze_robustness.py` | `robustness_results.json` | `fig20` | 扩展 E3.2（第 10.2 节） |
| 公共基础设施 | `config.py`、`data_utils.py`、`stats_utils.py`、`spawn_cv.py`、`run_all.py`、`export_tables.py`、`build_report.py` | 全部图样式与表格/报告生成 | 全文 |

注：大体积激活 bundle 目录（`.npy` 数组与 `manifest.json`）、模型 checkpoint（`.pt`）和 CIFAR-10 原始数据均已在 `.gitignore` 中排除，不进入 Git 仓库；仓库只保留代码、模板、小型结果 JSON、`meta.json`、图表（PNG/PDF/SVG）、生成的报告与 README。基线体检与修改决策记录保存在 `体检报告与修改方案.md`（与正式报告分开），其基线原始代码和参照 JSON 快照归档在 `audit/baseline_src/` 与 `audit/baseline_data_ref/` 中，可随时独立复核。

---

## 参考文献

1. 课程课件：《系统和计算神经科学导论》L1 *Introduction*（第 2 页课程邮箱、第 10 页课程大纲与 Project Presentation 安排、第 15 页成绩构成），授课教师王睿（`rwang@nju.edu.cn`）。
2. 课程课件：《系统和计算神经科学导论》L4 *Neural Information Processing*（页码均按本机原 PDF 逐页核对：p6–9 Poisson 发放模型、Fano factor 与调谐曲线；p11 Bayes 编解码关系；p12–22 信号检测论、判据、ROC 与 $d'$；p23–31 随机点运动 2AFC、MT 脑区与神经/心理测量阈值；p39–40 群体方向调谐；p43–47 WTA、COM、MLE 与其他估计准则；p48–49 Fisher 信息与 Cramér–Rao 下界；p53–62 信息、熵、互信息、Spike train word 信息与刺激/噪声分布；p65 SC 与 NC 定义；p66 “Bad noise” 与去相关提升编码；p67 “Good noise” 与去相关降低编码；p68 不同 $c$ 下信息随群体规模变化；p70 Project Idea 原文）。
3. Britten, K. H., Shadlen, M. N., Newsome, W. T., & Movshon, J. A. (1992). *J. Neurosci.*（1992 年 MT 运动方向辨别神经测量与心理物理比较经典工作；作者、期刊与年份按课程课件 L4 第 23、29–31 页标注引用）。
4. Green, D. M., & Swets, J. A. (1966). *Signal Detection Theory and Psychophysics*（信号检测论经典著作；按课程课件 L4 第 12–22 页标注 `Green and Swets, 1966` 引用）。
5. Shannon, C. E. (1948). A mathematical theory of communication（信息论奠基论文；按课程课件 L4 第 53–56 页标注 `Shannon 1948` 引用）。
6. Reinagel, P., & Reid, R. C. (2000)（刺激/噪声条件下刺突序列信息分析；按课程课件 L4 第 62 页标注 `Reinagel and Reid, 2000` 引用，本文第 6.4 节底图刺激身份信息与该节标签区分参考了课件词信息思路）。
7. Preble, R., Venkatesh, P., Mihalas, S., & Harris, K. D. (2026). *Neural Variability Enhances Artificial Network Robustness*. arXiv:2606.13801（2026 年 6 月 11 日提交；标题、作者与摘要内容已通过 arXiv 官方页面 `https://arxiv.org/abs/2606.13801` 核实，第 8.3 节引用了其“利用修改图与干净图下激活协方差构造结构噪声、自然修改与对抗攻击的结构迁移性不同”的结论）。
8. Pan, X., Coen-Cagli, R., & Schwartz, O. (2024). *Probing the Structure and Functional Properties of the Dropout-Induced Correlated Variability in Convolutional Neural Networks*. *Neural Computation*, 36(4), 621–644. DOI: `10.1162/neco_a_01652`（作者、题名与卷期页码已通过 Crossref 记录核实；第 8.2 节用于对照 dropout/掩码相关变异的来源差异）。

*说明：代码统一实现与大规模重算在 AI 助手辅助下完成；所有实验划分、统计区间、交叉验证防泄漏规则与脚本结果一致性断言（包括跨模块 2AFC 数值一致性断言和报告 `--verify` 字节级校验）均以可执行代码形式固化在仓库中，便于小组成员互审、复核与课堂答辩检验。*
