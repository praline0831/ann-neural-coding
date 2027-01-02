# 像素噪声下的视觉编码与群体解码

《系统和计算神经科学导论》课程研究报告 · CIFAR-10 上的 ResNet-20

小组成员（不分先后）：李政轩　续博森　陈怡琼　许浩博　林大任

## 摘要

面对同一张带噪图像，分类器给出错误答案时，网络内部还保留了多少可用于分类的信息？我们用不同噪声反复呈现同一张图像，记录 ResNet-20 各层的响应，比较单个单元、单元群体和网络输出的辨别能力。

在像素噪声标准差 $\sigma=0.1$ 时，预训练网络的十分类正确率为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.net_logits|pct:2}}。冻结网络，用带噪数据重新拟合线性分类器后，空间平均层的正确率达到 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:2}}。打乱这一层全部 64 个通道的试次后，固定分类器的正确率下降，重新训练分类器后的正确率高于原始组。

在三次配对训练中，噪声增强组在 $\sigma=0.1$ 时的正确率平均高出 {{get:matched.by_sigma.0.1.gain.mean|pp:2}} 个百分点，在干净测试集上平均变化 {{get:matched.full_clean_test.gain.mean|spp:2}} 个百分点。结果表明，评估网络对噪声的耐受性，需要同时考虑训练条件和读取单元响应的方式。

## 1. 研究问题

我们将课程讲义 L4 中的神经编码分析方法用于卷积神经网络，研究四个问题。

| 问题 | 主要比较 |
| --- | --- |
| RQ1　不同层的响应有何区别？ | 类别偏好、零激活比例与重复试次间的变异 |
| RQ2　单元和网络能承受多强的噪声？ | 在同一对类别上比较辨别能力、判据和正确率阈值 |
| RQ3　群体响应中有多少类别信息可供读取？ | 固定与重拟合分类器的正确率、离散响应的互信息 |
| RQ4　单元间的同步波动如何影响解码？ | 保留各单元的响应分布，打乱试次对应关系，比较固定和重训的分类器 |

三组扩展实验分别改变噪声来源与协方差结构（E1）、将离散类别换为连续旋转角（E2）、改变训练和测试中的噪声条件（E3）。

---

## 2. 研究对象与测量

**单元与群体**。卷积层中一个通道在一个固定空间位置的输出记为单元响应。多个单元对同一输入的响应组成群体向量。这里用连续激活值类比神经元发放率，不涉及单个动作电位的时序。

**刺激与试次**。底图是加噪前的原始图像。一次试次指对底图施加一次随机扰动并记录网络响应。固定底图后，响应随试次的变化反映输入扰动或指定的内部随机掩码带来的变异。

**调谐与读出**。调谐描述平均响应如何随刺激变化。读出指根据响应推断类别或旋转角。用网络分类结果作为行为参照，可以在同一任务中比较单元和整个系统的表现。

---

## 3. 实验设计与统计方法

### 3.1 网络和单元抽样

基线为在 CIFAR-10 上预训练的 ResNet-20（[模型来源](https://github.com/chenyaofo/pytorch-cifar-models/tree/{{get:cfg.MODEL_REVISION|raw}})），在 10,000 张干净测试图像上的十分类正确率为 {{get:na.clean_accuracy.full_cifar10_test_baseline|pct:2}}。除第 10 节的训练实验外，网络权重保持不变。

初始卷积块 `relu` 和三个残差阶段 `layer1`、`layer2`、`layer3` 的输出形状依次为 $16\times32\times32$、$16\times32\times32$、$32\times16\times16$ 和 $64\times8\times8$（通道数 × 高 × 宽）。每层无放回抽取 {{get:cfg.N_UNITS_PER_LAYER|int}} 个单元，抽样种子为 {{get:cfg.UNIT_SEED|int}}。全局平均池化（GAP）将 `layer3` 的每个通道在空间上取平均，得到 `pool` 的 64 个特征。全连接层 `fc` 将它们映射为十个类别得分（logits）。

### 3.2 底图划分

按类别分层抽取四组互不重叠的测试图像（划分种子 {{get:cfg.SPLIT_SEED|int}}）。同一底图的全部试次始终属于同一组。

| 图像组 | 每类张数 | 总张数 | 用途 |
| --- | --- | --- | --- |
| 干净图像（`clean`） | {{get:cfg.N_CLEAN_PER_CLASS|int}} | {{get:computed.clean_total_images|int}} | 其中 {{get:computed.clean_halfA_count|int}} 张用于拟合固定读出、模板和判据，另 {{get:computed.clean_val_count|int}} 张留作验证 |
| 主实验（`noisy`） | {{get:cfg.N_NOISY_PER_CLASS|int}} | {{get:computed.noisy_total_images|int}} | 8 个噪声水平，每图每档 {{get:cfg.TRIALS_NOISY|int}} 个试次。二选一任务按类别均分为半 A 和半 B |
| 独立测试（`rob`） | 150 | 1,500 | 检验更换底图后的表现，每图每档 20 个试次 |
| 旋转实验（`rot`） | 2 | 20 | 每图 36 个角度，每角度每档 30 个试次 |

### 3.3 像素噪声

图像像素缩放到 $[0,1]$。主实验加入独立标准正态噪声 $Z$，得到 $x'=\mathrm{clip}(x+\sigma Z,0,1)$。噪声标准差依次为 $0.01,0.02,0.03,0.05,0.1,0.2,0.3,0.4$。同一底图和试次在不同噪声水平共用相同的 $Z$。

均匀噪声对照从 $[-\sqrt 3\sigma,\sqrt 3\sigma]$ 独立采样。两种噪声在截断前的标准差均为 $\sigma$，截断后实际方差可能不同。加噪后按 CIFAR-10 的通道均值和标准差归一化。

### 3.4 统计方法

1. **选择与评估分开**。猫狗二选一任务用半 A 选择单元和学习判据，在半 B 上评估。两半各有 75 张猫图和 75 张狗图。
2. **按底图交叉验证**。十分类重拟合探针与试次打乱实验均按底图分为三折。每次用两折训练，在剩余一折测试。标准化参数、分类器权重和模板均在训练折内估计。
3. **重复试次**。主实验的逻辑回归每张训练图取前 4 个试次，高斯模板取前 10 个试次。测试使用留出图像的全部试次。
4. **逻辑回归的正则化强度**。参数 `C` 越小，正则化越强。主分类实验中，干净固定探针取 `C={{get:cfg.LR_C_CLEAN|num:1}}`，带噪重拟合探针取 `C={{get:cfg.LR_C_NOISY|num:1}}`。试次打乱实验中，第 7 节比较读出方式，取 `C={{get:noise.shuffle_cv.C|num:1}}`。第 8.2 节比较噪声来源，取 `C={{get:ino.shuffle_cv_compare.C|num:1}}`。每项实验内各对照组使用相同的 `C`。
5. **按底图计算区间**。同一底图的 30 个试次共享底图内容，不能当作 $1500\times30$ 个独立样本计算标准误。下列 95% 区间基于已有的留出预测，未在各次重抽样中重新选单元或训练模型。每个区间对应单项比较，未作多重比较校正。
   - **底图级配对 bootstrap**。RQ3 主探针表采用 {{get:cfg.N_BOOTSTRAP|int}} 次有放回重抽样，每次对各方法使用相同的底图索引，取每张底图的试次平均正确率之差，再取差值均值的 2.5% 和 97.5% 分位数。
   - **底图级配对 $t$ 区间**。打乱试次、内部噪声、噪声增强和扩展稳健性实验均以每张底图的平均正确率差计算。打乱试次实验先对单元抽样和打乱重复取平均，因此区间只反映底图间的变异。
   - **阈值区间**。将半 B 底图按类别分层分成 10 组，每次删除一组，采用刀切法（jackknife）估计阈值的标准误，用 $t_9$ 分位数构造 95% 置信区间。
6. **阈值插值**。在正确率跨过 75% 的相邻两档之间，沿 $\log_{10}\sigma$ 轴线性插值，再换回原尺度。若最小噪声水平下正确率已低于 75%，则不外推。

---

## 4. RQ1　类别调谐与试次变异

### 4.1 类均值稀疏度和零激活比例

本节把干净图像上平均激活超过 $10^{-4}$ 的单元纳入分析，在各噪声水平追踪同一组单元。用 $\bar r_u(c)$ 表示单元 $u$ 对类别 $c$ 的平均响应，定义类均值稀疏度为

$$S_u = 1 - \frac{\left(\sum_{c=1}^{10} \bar r_u(c)\right)^2}{10 \sum_{c=1}^{10} \bar r_u(c)^2}.$$

对十类非负响应，$0\leq S_u\leq0.9$。各类均值相等时 $S_u=0$，只有一类响应非零时 $S_u=0.9$。另计算单元在全部干净图像上的零激活比例，衡量它有多频繁地保持静默。

![图 1　各层分位数与最大稀疏度参考单元的类别调谐曲线](figures/fig01_tuning_typical.png)

![图 2　类别均值稀疏度分布与单图零激活比例](figures/fig02_sparseness_and_zeros.png)

{{table:basics_sparseness_cv}}

稀疏度中位数从 `relu` 的 {{get:basics.clean_sparseness.relu.s_class_median|num:3}} 升至 `layer3` 的 {{get:basics.clean_sparseness.layer3.s_class_median|num:3}} 和 `pool` 的 {{get:basics.clean_sparseness.pool.s_class_median|num:3}}。后两层的类别偏好都较集中，但零激活比例分别为 {{get:basics.clean_sparseness.layer3.zero_fraction_clean_mean|pct:1}} 和 {{get:basics.clean_sparseness.pool.zero_fraction_clean_mean|pct:1}}。类别选择性与单图静默频率可以有不同的变化趋势。

### 4.2 试次变异

激活值乘以常数时，方差与均值之比（Fano 因子）也会随之改变。为比较不同层，我们使用尺度不变的变异系数平方

$$\mathrm{CV}^2_u(\sigma) = \frac{\frac{1}{N}\sum_{j=1}^{N} \mathrm{Var}_{t=1,\dots,T}\big(r_{u,j,t}(\sigma)\big)}{\left[\frac{1}{N}\sum_{j=1}^{N} \left(\frac{1}{T}\sum_{t=1}^{T} r_{u,j,t}(\sigma)\right)\right]^2},$$

其中 $N$ 为底图数，$T$ 为每张底图的试次数。分子是每张底图的试次样本方差再对底图取平均，分母是总体平均激活的平方。

另计算各单元的底图间方差与试次内方差之比，再取中位数。分子是不同底图的试次均值之间的方差，包含类别差异、同类图像的差异及有限试次带来的波动。

![图 3　各层单空间位置与 GAP 特征的 CV² 随噪声水平变化](figures/fig03_cv2_vs_sigma.png)

![图 4　跨底图均值方差与试次噪声方差之比](figures/fig04_signal_noise_variance_ratio.png)

{{table:basics_gap_cv}}

在 $\sigma=0.1$ 时，`layer2` 和 `layer3` 单个空间位置的 $\mathrm{CV}^2$ 中位数分别为 {{get:basics.cv2_by_sigma.single.layer2.median.4|num:3}} 和 {{get:basics.cv2_by_sigma.single.layer3.median.4|num:3}}。空间平均后的 `pool` 为 {{get:basics.cv2_by_sigma.single.pool.median.4|num:3}}，约为 `layer3` 的 {{get:computed.pool_cv2_at_01_over_layer3_single_cv2|num:3}} 倍。这个比较反映两种特征的相对变异，不能直接推算它们对分类正确率的贡献。
在 `layer3`，底图间方差与试次内方差之比从 $\sigma=0.01$ 时的 {{get:basics.signal_to_noise_variance_ratio.single.layer3.0|num:2}} 降至 $\sigma=0.1$ 时的 {{get:basics.signal_to_noise_variance_ratio.single.layer3.4|num:2}}。不同底图间的响应差异相对试次涨落减小。

---

## 5. RQ2　单元和网络的辨别能力

### 5.1 感受性、判据与噪声阈值

信号检测论（SDT）区分感受性和判据（Green 与 Swets，1966）。

**感受性**衡量两类得分的可分程度。改变决策阈值，得到命中率与虚报率的关系曲线（ROC）。从猫和狗两类试次中各随机抽取一次。曲线下面积（AUC）等于猫试次得分较高的概率，加上两者得分相同的概率的一半。等方差高斯假设下，可换算为 $d'=\sqrt 2\,\Phi^{-1}(\mathrm{AUC})$，其中 $\Phi^{-1}$ 为标准正态分位数函数。

**判据**是把得分判为猫的分界值。网络得分为猫与狗两类输出之差，默认判据为零。另在半 A 上选择使平衡正确率最高的判据，再用于半 B。单元得分按干净图像上的两类均值统一方向，使高分指向猫。我们也比较固定和重新拟合的线性读出。

**代表单元**。在 {{get:sdt.n_catdog_preferring_layer3_units|int}} 个偏好猫或狗的 `layer3` 单元中，按半 A 在 $\sigma=0.02$ 时的表现选择 AUC 最高的 #{{get:sdt.best_unit_selected_on_halfA.unit_index|int}} 和正确率最接近中位数的 #{{get:sdt.median_perf_unit_selected_on_halfA.unit_index|int}}。两个单元在各噪声水平保持不变。

**噪声阈值** $\sigma^*$ 是半 B 正确率降至 75% 时的噪声标准差。阈值越高，表示达到同一判别标准时能承受的噪声越强。

### 5.2 感受性随噪声强度的变化

![图 5　半 A 选出代表单元的半 B ROC 曲线与各读出 AUC 随噪声变化](figures/fig05_roc_auc_sdt.png)

{{table:sdt_aucs}}

随着噪声增强，网络得分的 AUC 总体下降。在 $\sigma=0.01$、$0.05$ 和 $0.1$ 时，AUC 分别为 {{get:sdt.auc_curves.net_margin.0|num:3}}、{{get:sdt.auc_curves.net_margin.3|num:3}} 和 {{get:sdt.auc_curves.net_margin.4|num:3}}。

### 5.3 判别阈值与预测偏向

![图 6　猫狗任务半 B 正确率曲线，噪声适配判据（A）与干净固定判据（B）](figures/fig06_neurometric_psychometric.png)

{{table:sdt_sigma_thresholds}}

{{table:sdt_pc_table}}

1. **默认判据下，判猫比例先升后降**。在猫狗各占一半的测试试次中，判猫比例从 $\sigma=0.01$ 时的 {{get:sdt.network_default_frac_predict_cat.0|pct:1}} 升至 $\sigma=0.2$ 时的 {{get:sdt.network_default_frac_predict_cat.5|pct:1}}，随后降至 $\sigma=0.4$ 时的 {{get:sdt.network_default_frac_predict_cat.7|pct:1}}。50% 表示两种预测同样频繁。判猫比例描述预测偏向，AUC 衡量类别得分的区分能力。
2. **网络的阈值点估计高于代表单元**。在半 A 学习判据后，网络为 {{get:sdt.thresholds.net_margin_learnA_pc.sigma_star|num:4}}，代表单元 #{{get:sdt.best_unit_selected_on_halfA.unit_index|int}} 为 {{get:sdt.thresholds.unit_rep_learnA_pc.sigma_star|num:4}}。表中区间分别对应各自的估计值，未检验配对差异。
3. **部分单元无法估计阈值**。单元 #{{get:sdt.median_perf_unit_selected_on_halfA.unit_index|int}} 在最小噪声水平的正确率为 {{get:sdt.thresholds.unit_medfixed_learnA_pc.pc_curve.0|pct:2}}，已低于 75%。该单元的曲线和逐档计算的群体中位数曲线含义不同。

![图 7　逐单元阈值与比值分布，同一判据规则下单元与网络对比](figures/fig07_threshold_scatter_ratio.png)

### 5.4 在相同类别对上比较单元和网络的阈值

对每个 `layer3` 单元，选择干净图像上平均响应最高的类别 $p$ 和最低的类别 $n$。单元用激活值区分这两类图像，网络用两类输出得分之差区分。两者采用相同的判据学习规则。只有两条曲线均能估计阈值的单元才纳入比较。

{{table:sdt_allunits_threshold}}

统计以单元为单位。在半 A 学习判据时，{{get:sdt.all_units_thresholds.halfA_learned.n_measurable_both|int}} 个可测单元涉及 {{get:sdt.all_units_thresholds.halfA_learned.n_distinct_ordered_pairs|int}} 个不同的有序类别对 $(p,n)$。多个单元可对应同一类别对，其网络阈值也会重复计入。表中先逐单元计算阈值比，再取中位数。

在半 A 学习判据时，{{get:sdt.all_units_thresholds.halfA_learned.frac_unit_sigma_less_than_net|pct:1}} 的可测单元阈值低于网络。使用干净图像确定并固定判据时，{{get:sdt.all_units_thresholds.clean_fixed.n_measurable_both|int}} 个可测单元中有 {{get:sdt.all_units_thresholds.clean_fixed.frac_unit_sigma_less_than_net|pct:1}} 的阈值低于网络。两种规则下可测的单元集合可能不同。

### 5.5 与猕猴运动方向辨别实验的对照

Britten 等（1992）让猕猴判断随机点的运动方向，同时记录颞中区（MT）神经元的响应。在针对单个神经元偏好设置的刺激条件下，多数受测神经元的辨别能力接近动物的行为表现。

在 ResNet-20 的配对类别任务中，使用固定判据和半 A 学习的判据时，网络与单元阈值之比的中位数分别为 {{get:sdt.all_units_thresholds.clean_fixed.median_net_over_unit_ratio|num:2}} 和 {{get:sdt.all_units_thresholds.halfA_learned.median_net_over_unit_ratio|num:2}}。

Britten 等改变的是随机点运动相干度。本研究改变像素噪声强度，并以汇聚 64 个通道的分类层作为行为参照。两项研究的刺激、阈值尺度和读出方式均不同，无法从这一比较中分离各因素的作用。

---

## 6. RQ3　群体解码与互信息

### 6.1 三种分类方式

我们冻结网络权重，比较网络原始输出与两种线性探针。探针是用某层激活预测类别的逻辑回归分类器。固定探针用 1,400 张干净图像训练，再用于各个噪声水平。重拟合探针在每个噪声水平分别训练，按底图做三折交叉验证。两种探针的标准化参数均由各自的训练数据估计。

干净图像上的补充结果包含参与拟合的图像，只用于描述拟合程度。以下带噪正确率均在对应读出未使用的底图上评估。

![图 8　pool 与 layer3 的干净固定与噪声重拟合线性探针正确率曲线](figures/fig08_probe_curves_pool_layer3.png)

![图 9　五层特征 × 8 档噪声的线性探针正确率热图](figures/fig09_probe_heatmaps.png)

{{table:dec_probe_key_sigma}}

### 6.2 重拟合对带噪分类的影响

以下比较采用 `pool` 特征上的十分类正确率。方括号为底图级配对 bootstrap 95% 置信区间，表中的差值统一按**探针减网络**计算，单位为百分点。

- **网络原始输出**。正确率从 $\sigma=0.01$ 的 {{get:dec.by_layer.pool.per_sigma.0.01.acc.net_logits|pct:2}} 降至 $\sigma=0.05$ 的 {{get:dec.by_layer.pool.per_sigma.0.05.acc.net_logits|pct:2}}、$\sigma=0.1$ 的 **{{get:dec.by_layer.pool.per_sigma.0.1.acc.net_logits|pct:2}}**（随机猜测水平为 10%）。
- **干净固定探针**。在 $\sigma=0.1$ 时，探针正确率为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_clean_fixed|pct:2}}。干净固定探针减网络的差值为 **{{get:dec.by_layer.pool.per_sigma.0.1.diff_vs_net_ci95.lr_clean_fixed|ppci:2}} 个百分点**，{{get:computed.pool_fixed_ci_position}}。
- **带噪重拟合探针**。在 $\sigma=0.1$ 时，重拟合探针正确率为 **{{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:2}}**。重拟合探针减网络的差值为 **{{get:dec.by_layer.pool.per_sigma.0.1.diff_vs_net_ci95.lr_noise_refit_cv|ppci:2}} 个百分点**。换成干净固定探针作参照，重拟合高出 {{get:computed.base_pool_01_refit_minus_cf_pp|num:2}} 个百分点。最后这个差值只报告点估计。
- **不同噪声水平下的重拟合结果**。在 $\sigma=0.01$ 时，`pool` 重拟合探针正确率为 {{get:dec.by_layer.pool.per_sigma.0.01.acc.lr_noise_refit_cv|pct:2}}，比 $\sigma=0.1$ 时高 {{get:computed.dec_pool_refit_001_minus_01_pp|num:2}} 个百分点。

固定探针和重拟合探针的训练分布、底图数量、每图训练试次数和正则化强度均有差别（第 3 节）。重拟合的优势与固定读出失配的解释相符，但差值不能单独归因于失配。分类正确率以百分比计，互信息以比特计。仅凭正确率无法量化不可逆的信息损失，也无法给出其他解码方法的性能上限。
图 9 还显示，$\sigma=0.1$ 时 `pool` 和 `layer3` 的重拟合探针正确率高于其他三层。本节表格列出了各层的配对比较。

### 6.3 基于响应模板的解码

模板 $f_i(s)$ 表示单元 $i$ 对类别 $s$ 的平均激活。赢家通吃法（WTA）选择响应最强单元偏好的类别。偏好投票法按各单元超出自身基线的响应为类别加权。若 $\bar f_i$ 是该单元在十个类别上的平均响应，则

$$\hat s=\arg\max_c\sum_i\max(r_i-\bar f_i,0)\,\mathbf 1[\mathrm{pref}_i=c].$$

**泊松模板**。如果响应是相互独立的泊松计数，忽略与类别无关的项后，对数似然为 $\sum_i [r_i\ln f_i(s)-f_i(s)]$。网络激活是连续值，本文将该表达式用作分类评分。设 $\tilde f_i(s)=f_i(s)+10^{-3}$ 以避免对零取对数，比较以下两种规则。

- 完整评分取 $\hat s=\arg\max_s\sum_i[r_i\ln\tilde f_i(s)-\tilde f_i(s)]$。
- 省略模板总响应项时取 $\hat s=\arg\max_s\sum_i r_i\ln\tilde f_i(s)$。

对角高斯模型按 $\ell(s)=-\tfrac12\sum_i[(r_i-\mu_{i,s})^2/v_{i,s}+\ln v_{i,s}]$ 评分，方差设正下限。干净模板用干净训练子集估计，带噪高斯模板在每个训练折内重新估计均值和方差。

![图 10　多种模板解码器与重拟合线性探针在 pool 和 layer3 上的对比](figures/fig10_template_decoders.png)

{{table:dec_poisson_f_term}}

{{table:dec_templates}}

在 $\sigma=0.01$ 时，`pool` 上完整泊松模板和干净高斯模板的正确率接近网络。到 $\sigma=0.1$ 时，完整泊松模板为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.poisson_mle_full|pct:2}}，省略 $-\sum_i f_i(s)$ 项后为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.poisson_no_f_term|pct:2}}。两者差异的方向随噪声水平变化，现有比较不能确定原因。

同一高噪声条件下，重拟合高斯模板的正确率为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.gauss_refit_cv_mle|pct:2}}，重拟合逻辑回归为 {{get:dec.by_layer.pool.per_sigma.0.1.acc.lr_noise_refit_cv|pct:2}}。两者的模型假设、优化目标和每图训练试次数都有差异。

### 6.4 互信息估计与置换检验

互信息（MI）$I(S;R)=H(R)-H(R\mid S)$ 表示知道刺激 $S$ 后，响应 $R$ 的不确定性平均减少多少，单位为比特（Shannon，1948）。本节检验类别标签或底图身份与离散响应之间的关联。

1. **单元分箱**。若某个活跃单元的零值比例至少为 20%，则零值单独成箱，正值按三分位点最多分成 3 箱。否则按所有响应的四分位点最多分成 4 箱。分箱只用响应值，不用类别标签。
2. **偏差校正**。有限样本会使频率估计得到的熵偏低。我们对边际熵和各个条件熵都使用 Miller–Madow 一阶校正 $H_{\mathrm{MM}}=H_{\mathrm{ML}}+(K_{\mathrm{occ}}-1)/(2n\ln 2)$，其中 $K_{\mathrm{occ}}$ 为非空箱数，$n$ 为相应分布的样本数。取熵差得到的负估计也保留，避免抬高置换基线。
3. **类别标签按底图置换**。干净集有 2,000 张底图，每图一次前向。带噪集（$\sigma=0.1$）有 1,500 张底图，每图 30 个试次。同一底图的试次共用一个类别标签。每次在底图之间交换类别标签，所有单元共享这次置换。图 11 对每层全部活跃单元的 MI 取中位数，表中置换均值为各次置换所得中位数的平均值。
4. **小群体的二值响应词**。Reinagel 与 Reid（2000）用时间序列中的放电模式研究视觉信息。本研究以同一试次中不同单元的响应构造模式。在带噪集上，将 $N=1,2,3,4$ 个单元的响应分别按是否高于各自中位数编码成 0 或 1，组成最多 $2^N$ 种响应词。每层、每个规模随机抽取 {{get:info.small_word.n_draws|int}} 组单元。组内无重复，置换时保持各组成员不变。每次置换对所有组合使用同一套标签，先求各组 MI，再取组间平均。图 12 的误差棒为各组观察值的标准差，灰带为**每次置换所得均值**的第 5 至 95 百分位区间。
5. **区分类别与底图身份**。类别信息沿用底图块置换。底图身份若整块交换只会重命名底图，MI 不变。因此在检验身份信息时，假设无身份关联时试次可以交换，在全部试次间打乱身份标签，每个身份仍有 30 个试次。这一检验只衡量当前底图集合中的身份关联。

每项统计量 $T$ 做 $B={{get:info.permutation.n_perm|int}}$ 次置换。单侧经验 $p=(1+\#\{T_b\ge T_{\mathrm{obs}}\})/(B+1)$，相等计入上尾，最小可报告值为 $1/(B+1)$。本节将 5 层 × 2 个条件的中位数检验及 2 层 × 4 个群体规模 × 2 种标签的均值检验合为 **{{get:info.permutation.n_tests|int}} 项**，统一用 Bonferroni 法校正，校正后 $p_{\mathrm{adj}}=\min(1,{{get:info.permutation.n_tests|int}}p)$。当所有置换值都低于实测值时，经验 $p$ 达到分辨率下限。相同的 $p$ 值不代表效应大小相同。逐单元的未校正检验仅供探索。

![图 11　干净与 σ=0.1 带噪条件下的单神经元类别互信息箱线图对比](figures/fig11_perunit_mi_clean_vs_noisy.png)

{{table:info_perunit_table}}

![图 12　σ=0.1 带噪条件下小词空间互信息相对置换零假设带的分离](figures/fig12_smallword_mi_null.png)

{{table:info_smallword}}

**结果与解释**

- **单元类别信息**。干净条件下，`layer3` 和 `pool` 的单元 MI 中位数分别为 {{get:info.per_unit.clean.layer3.mi_median|num:4}} 和 {{get:info.per_unit.clean.pool.mi_median|num:4}} bit。带噪条件下分别为 {{get:info.per_unit.noisy_s01.layer3.mi_median|num:4}} 和 {{get:info.per_unit.noisy_s01.pool.mi_median|num:4}} bit。两组的底图和重复次数不同，不能把估计值之差解释为精确的信息损失量。
- **群体类别信息**。`pool` 层四单元组合的类别 MI 均值为 **{{get:info.small_word.layers.pool.class.mean.3|num:4}} bit**，块置换均值为 {{get:info.small_word.layers.pool.class.null_mean.3|num:4}} bit，单侧经验 $p={{get:info.small_word.layers.pool.class.p_empirical.3|num:3}}$，校正后 $p={{get:info.small_word.layers.pool.class.p_bonferroni.3|num:3}}$。检验针对固定组合的平均值，不能推断每个单元均显著，也没有检验层间或群体规模之间的差异。
- **底图身份信息**。相同四单元组合的底图身份 MI 均值为 {{get:info.small_word.layers.pool.image_stim.mean.3|num:4}} bit，试次置换均值为 {{get:info.small_word.layers.pool.image_stim.null_mean.3|num:4}} bit，校正后 $p={{get:info.small_word.layers.pool.image_stim.p_bonferroni.3|num:3}}$。每个身份只有 30 个试次，最多对应 16 个响应词，稀疏计数仍可能造成偏差。结果不代表对未见底图的泛化能力。

---

## 7. RQ4　噪声相关与群体读出

### 7.1 信号相关与噪声相关

**信号相关（SC）**衡量两个单元对类别的偏好有多相似。取两个单元在干净图像上的十个类别均值，计算皮尔逊相关系数。

**噪声相关（NC）**衡量同一底图上两个单元的试次涨落是否同步。取 $\sigma=0.1$ 的 1,500 张底图，每图 30 个试次。对每个单元减去其在该图上的试次均值。若两个单元在底图 $j$ 上的试次标准差均超过 $10^{-8}$，计算残差相关系数 $C^{(j)}_{ab}$。记有效底图集合为 $J_{ab}$。

$$\mathrm{NC}_{ab}=\frac{1}{|J_{ab}|}\sum_{j\in J_{ab}}C^{(j)}_{ab}.$$

仅统计有效底图超过半数的单元对。卷积层还要求单元平均激活超过 $10^{-4}$，试次标准差的中位数超过 $10^{-5}$。平均绝对 NC 衡量相关强度。计算 SC 与 NC 的关系时保留 NC 的正负号。

### 7.2 噪声相关与空间距离

![图 13　SC vs NC 散点、空间距离对 NC 的衰减与距离分层偏相关](figures/fig13_sc_nc_spatial.png)

{{table:noise_nc_summary}}

{{table:noise_spatial_bins}}

**调谐相似性与噪声相关**。在 `pool` 中，信号相关与噪声相关的相关系数为 {{get:noise.sc_nc.pool.corr_sc_nc_all_valid|num:2}}。调谐越相似的单元对，试次涨落越倾向于同向变化。

**空间距离**。在 `layer3` 中，按切比雪夫距离 $d_\infty=\max(|\Delta h|,|\Delta w|)$ 分组，同位置单元对的平均绝对噪声相关为 {{get:noise.sc_nc.layer3.spatial_bins.0.mean_abs_nc|num:3}}，距离至少为 4 时为 {{get:noise.sc_nc.layer3.spatial_bins.3.mean_abs_nc|num:3}}。各距离组内，信号相关与噪声相关仍呈正相关。共享输入或卷积权重可能参与这一过程，本实验没有单独操纵这两个因素。

### 7.3 打乱试次后，固定解码器与重新训练有何差别？

对每张底图，独立打乱各单元的 30 个试次。这样保留每个单元在这张图上的全部响应值，同时改变不同单元在同一试次中的对应关系。

在 $\sigma=0.1$ 时，用同一批单元、底图和交叉验证分折比较三种条件。

| 条件 | 训练折 | 留出测试折 |
| --- | --- | --- |
| 原始 | 用原始试次拟合标准化参数和分类器 | 原始试次 |
| 打乱·固定 | 直接复用该折原始组的标准化参数、权重和截距 | 打乱试次 |
| 打乱·重训 | 每次打乱后，在打乱的训练试次上重新拟合标准化参数和分类器 | 与固定组完全相同的打乱试次 |

- 十分类逻辑回归使用 `C={{get:noise.shuffle_cv.C|num:1}}`，按底图做 {{get:noise.shuffle_cv.cv_folds|int}} 折 `GroupKFold`。训练时每张底图取当前版本的前 {{get:noise.shuffle_cv.train_trials_per_image|int}} 个试次，测试时保留全部 {{get:noise.shuffle_cv.test_trials_per_image|int}} 个试次。打乱局限在同一底图内，训练折和测试折不共享底图。
- 每个规模从活跃单元中无放回抽取 $N$ 个单元，重复 {{get:noise.shuffle_cv.n_unit_draws|int}} 次。同层各次抽样使用相同的 {{get:noise.shuffle_cv.n_shuffle_replicates|int}} 份独立打乱数据。先在每张底图上平均各次结果，再计算底图配对 $t$ 区间。`pool` 在 $N=64$ 时每次都取全部通道，只有排列顺序可能不同。

**固定减原始**衡量同一解码器在测试试次打乱后的变化。**重训减原始**比较两种分布各自拟合读出后的表现。**重训减固定**在完全相同的打乱测试集上比较两种训练方式。重训时标准化参数、分类器和进入训练的单元响应都可能变化，因此这项差异不能单独归因于权重变化。

**固定权重下的方差预测**。取一个固定的二分类权重向量 $\mathbf w$，或固定两个类别的权重之差。给定底图，其分数差的噪声方差为 $\mathbf w^\top\Sigma_{\mathrm{noise}}\mathbf w$。对独立打乱取期望，噪声协方差变为 $\mathbf D=\operatorname{diag}(\Sigma_{\mathrm{noise}})$，因此有

$$\mathbb E_{\pi}[\mathrm{Var}_{\text{shuf}}(\text{margin})] - \mathrm{Var}_{\text{orig}}(\text{margin}) \;=\; -\,\mathbf w^\top (\Sigma_{\mathrm{noise}} - \mathbf D)\,\mathbf w = -\sum_{a\ne b} w_a w_b\,\mathrm{Cov}(r_a, r_b).$$

投影 $\mathbf w^\top(\Sigma_{\mathrm{noise}}-\mathbf D)\mathbf w$ 为正时，打乱使该方向上的方差在期望上减小。投影为负时，方差在期望上增大。
**适用范围**。固定组保留了同一分类器，但十分类正确率还受类别边界、分数均值和分布形状影响。即使固定权重，也不能由正确率差反推出上述方差投影的符号。

若噪声主要沿分类边界的法向波动，样本更容易跨过边界。若噪声主要沿边界方向波动，判别得分可能变化很小。因此，仅凭平均噪声相关无法预测打乱试次对正确率的影响。

![图 14　原始、试次打乱后固定解码器与重训解码器的交叉验证正确率及配对差值](figures/fig14_shuffle_cv_decoding.png)

表中前三个结果列为正确率，后三列为配对差值（百分点），方括号内为 95% 置信区间。各差值用未舍入的底图级结果计算。

{{table:noise_shuffle_cv}}

1. **固定解码器时，`pool` 五个规模的正确率均下降**。在 $N=64$ 时，正确率从 {{get:noise.shuffle_cv.layers.pool.orig_mean.4|pct:2}} 降至 {{get:noise.shuffle_cv.layers.pool.fixed_shuf_mean.4|pct:2}}，配对差值为 {{get:noise.shuffle_cv.layers.pool.delta_fixed_minus_orig.4|spp:2}} 个百分点（95% CI {{get:noise.shuffle_cv.layers.pool.delta_fixed_ci95.4|ppci:2}}）。
2. **重训后，`pool` 相对原始组的差值随规模变号**。$N=4,8$ 时仍低于原始组，$N=16,32,64$ 时高于原始组。$N=64$ 时重训正确率为 {{get:noise.shuffle_cv.layers.pool.shuf_mean.4|pct:2}}，比原始组高 {{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.4|pp:2}} 个百分点。在同一批打乱试次上，重训组比固定组高 {{get:noise.shuffle_cv.layers.pool.delta_refit_minus_fixed.4|pp:2}} 个百分点（95% CI {{get:noise.shuffle_cv.layers.pool.delta_refit_minus_fixed_ci95.4|ppci:2}}）。
3. **`layer3` 大群体也出现方向差异**。在 $N=64$ 时，相对原始组的正确率差在固定组为 {{get:noise.shuffle_cv.layers.layer3.delta_fixed_minus_orig.4|spp:2}} 个百分点，在重训组为 {{get:noise.shuffle_cv.layers.layer3.delta_shuf_minus_orig.4|spp:2}} 个百分点。不能把重训组的提升解释为打乱本身使已有读出更准确。
4. **低噪声参照**。$N=64$ 时，`pool` 的低噪声原始正确率为 {{get:noise.shuffle_cv.layers.pool.s001_ref_mean.4|pct:2}}，高噪声下打乱并重训后的正确率为 {{get:noise.shuffle_cv.layers.pool.shuf_mean.4|pct:2}}。两档噪声下的均值和方差均可能改变，无法用这一差距估计总方差的贡献。
5. **区间的范围**。配对区间以 {{get:noise.shuffle_cv.n_images|int}} 张底图为统计单位，先在每张底图上平均单元抽样与打乱重复，再用该图三组正确率计算配对差。区间反映底图间的变异，未包含更换单元子集或训练折带来的额外不确定性。

---

## 8. 扩展 E1　相关强度、噪声来源与协方差结构

### 8.1 相关强度与解码正确率

在 $\sigma=0.1$ 的 `layer3` 与 `pool` 数据上，记每底图试次均值 $\boldsymbol\mu_j = \frac{1}{T}\sum_t \mathbf r_{j,t}$（保留每张具体底图自己的响应水平，不只是 10 个类均值），以及试次残差的经验噪声协方差矩阵

$$\Sigma_{\mathrm{real}} = \frac{1}{N_{\mathrm{img}}(T-1)} \sum_{j,t} (\mathbf r_{j,t}-\boldsymbol\mu_j)(\mathbf r_{j,t}-\boldsymbol\mu_j)^\top,\qquad \mathbf D = \mathrm{diag}(\Sigma_{\mathrm{real}}).$$

模拟噪声协方差取插值族

$$\Sigma(\rho) = (1-\rho)\mathbf D + \rho\,\Sigma_{\mathrm{real}} + \lambda \mathbf I,\qquad \rho \in \{0,\;0.25,\;0.5,\;0.75,\;1\},$$

为保证矩阵正定，取 $\lambda=10^{-6}\,\mathrm{mean}(\mathrm{diag}(\Sigma_{\mathrm{real}}))$。令 $L(\rho)L(\rho)^\top=\Sigma(\rho)$，模拟响应为 $\tilde{\mathbf r}_{j,t}=\boldsymbol\mu_j+L(\rho)\mathbf z_{j,t}$。

同一底图和试次在各个 $\rho$ 下共用标准正态向量 $\mathbf z_{j,t}$，只改变其线性变换。

逻辑回归取 `C=0.1`，按底图进行三折交叉验证。每张训练图取前 4 个试次，测试图保留全部 30 个试次。每个规模抽样 4 次，先按底图平均，再计算配对 $t$ 区间。相同分折和子集下，分别评估原始响应与两次独立打乱后的响应。

![图 15　受控相关强度模拟曲线与真实/打乱锚点的对比](figures/fig15_corr_strength_cv_acc.png)

{{table:corr_sweep_table}}

- **大群体的变化并非处处单调**。在 `pool` 的 $N=64$ 条件下，模拟正确率从 $\rho=0$ 的 {{get:cs.layers.pool.rho_cv_acc.0.mean.4|pct:2}} 降至 $\rho=0.75$ 的 {{get:cs.layers.pool.rho_cv_acc.0.75.mean.4|pct:2}}，再回升到 $\rho=1$ 的 {{get:cs.layers.pool.rho_cv_acc.1.mean.4|pct:2}}。对应真实数据的正确率为 {{get:cs.layers.pool.real_anchor.mean.4|pct:2}}。
- **模拟与实测的差距**。在 $N=64$ 时，$\rho=1$ 的模拟结果与真实结果的绝对差在 `pool` 为 {{get:computed.cs_pool_sim1_real_abs_diff_pp|num:2}} 个百分点，在 `layer3` 为 {{get:computed.cs_l3_sim1_real_abs_diff_pp|num:2}} 个百分点。这些点估计相近，支持协方差结构可能影响解码，尚不足以排除高阶依赖的作用。

即使 $\rho=0$，模拟数据也可能与真实打乱数据有差异。模拟采用高斯分布，而打乱保留了每个单元对每张底图的经验响应分布。

在加性独立高斯噪声模型下，连续信号的信息上界为 $\tfrac12\log_2[\det(S_{\mathrm{sig}}+\Sigma_\eta)/\det(\Sigma_\eta)]$。十个等概率类别的熵只有 $\log_2 10\approx3.32$ 比特。图 A1 中超过此值的部分无法进一步约束类别互信息。

![图 A1　连续高斯 log-det 上界（bits）与 10 类信息硬上限 3.32 bits 对比](figures/figA1_gaussian_bound_bits.png)

### 8.2 内部随机掩码与外部像素噪声

Pan 等（2024）研究了卷积网络中随机失活引起的相关变异。本研究的 ResNet-20 没有随机失活层。我们仅在测试时对 `layer3` 的输出施加随机掩码，固定网络权重和批归一化统计量。

- **逐元素掩码**。各通道和空间位置独立地以概率 $p$ 置零。
- **通道掩码**。同一通道的所有位置共用一个掩码，不同通道独立抽取。

两种掩码都将保留的响应乘以 $1/(1-p)$。在 1,500 张主实验底图上，取 $p=0.1,0.2,0.3$，每档每图 30 个试次。

我们在预设网格内按 `layer3` 的 $\mathrm{CV}^2$ 中位数选择相近的条件。像素噪声取 $\sigma=0.1$，两种掩码均取 $p=0.3$。逐元素和通道掩码组的中位数分别比像素噪声组高 {{get:computed.cv2_elem_excess_pct|num:1}}% 和 {{get:computed.cv2_chan_excess_pct|num:1}}%。因此，比较中仍存在变异程度的差异。

![图 16　像素噪声与两种内部掩码的 CV²、NC 强度与 shuffle 去相关收益对比](figures/fig16_internal_vs_input_noise.png)

{{table:internal_cv_nc}}

本节对三种噪声来源分别拟合原始组和打乱组的分类器。每组使用 `C={{get:ino.shuffle_cv_compare.C|num:1}}`，按底图做 {{get:ino.shuffle_cv_compare.cv_folds|int}} 折交叉验证。每图取 {{get:ino.shuffle_cv_compare.train_trials_per_image|int}} 个试次训练，测试时使用全部 {{get:ino.shuffle_cv_compare.test_trials_per_image|int}} 个试次。每个群体规模抽取 {{get:ino.shuffle_cv_compare.n_draws|int}} 次单元，共用 {{get:ino.shuffle_cv_compare.n_shuffle_reps|int}} 份打乱数据。

{{table:internal_shuffle_table}}

在 $\sigma=0.1$、`pool` 全部 64 个通道上，重训后打乱组相对原始组的正确率差在本节为 {{get:ino.shuffle_cv_compare.layers.pool.pixel.delta_acc.3|spp:2}} 个百分点，第 7 节为 {{get:noise.shuffle_cv.layers.pool.delta_shuf_minus_orig.4|spp:2}} 个百分点。两次分析的正则化参数、抽样次数和打乱种子不同。两项结果方向一致，数值应在各自的实验内比较。

逐元素掩码在不同位置独立抽取，通道掩码则在同一通道的各位置共享。在 `layer3` 中，两组的平均绝对噪声相关分别为 {{get:ino.nc_compare.layer3.elem.mean_abs_nc|num:4}} 和 {{get:ino.nc_compare.layer3.channel.mean_abs_nc|num:4}}。空间平均后，通道掩码组的这一指标为 {{get:ino.nc_compare.pool.channel.mean_abs_nc|num:4}}。

当 $N=64$ 时，通道掩码组打乱后重训的正确率变化在 `layer3` 为 {{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_acc.3|spp:2}} 个百分点（95% CI {{get:ino.shuffle_cv_compare.layers.layer3.channel.delta_ci95.3|ppci:2}}），在 `pool` 为 {{get:ino.shuffle_cv_compare.layers.pool.channel.delta_acc.3|spp:2}} 个百分点（95% CI {{get:ino.shuffle_cv_compare.layers.pool.channel.delta_ci95.3|ppci:2}}）。后一个区间包含零，尚不能确定变化的方向。两层间的差异需要单独检验。

像素噪声组在 `pool` 中仍有较高的平均绝对噪声相关。不同通道接收部分相同的扰动像素，可能有助于解释这一结果。噪声注入位置、边缘分布和变异程度也有差异，无法将组间差异单独归因于共享输入。

### 8.3 总方差相同时，噪声的协方差结构如何影响分类？

Preble 等（2026，预印本）根据图像受扰前后的激活构造噪声，研究其对网络鲁棒性的影响。我们考察一个范围更窄的问题。在固定的 ResNet-20 中，向分类层输入的 64 维 `pool` 特征加入零均值高斯噪声，改变协方差结构，比较十分类正确率。

三种协方差的初始矩阵分别为单位阵、干净图像上 10 个类别均值向量的样本协方差 $S_{\mathrm{sig}}$，以及 $\sigma=0.1$ 时各底图试次残差的合并协方差 $S_{\mathrm{noise}}$。先将特征值下限设为该矩阵平均特征值的 $10^{-4}$ 倍，再统一缩放，使最终协方差 $K$ 满足

$$
\mathrm{tr}(K)=\gamma\,\mathrm{tr}(S_{\mathrm{sig}}),\qquad \gamma\in\{0.1,0.3,0.6,1.0\}.
$$

矩阵的迹是各维方差之和。我们核对了实际用于生成噪声的分解矩阵 $L$，使 $\mathrm{tr}(LL^\top)$ 与目标总方差一致。外部像素噪声标准差取 0.05 和 0.1。每个条件使用相同的 1,500 张底图，每图 20 个试次。各组共用相同的外部扰动和标准正态随机数。表中 95% 置信区间按底图计算相对无注入基线的配对差值，未校正多重比较。

![图 17　等总方差不同协方差结构的激活噪声注入对外部像素噪声鲁棒性的影响](figures/fig17_activation_noise_robustness.png)

{{table:preble_probe_table}}

在 $\sigma_{\mathrm{ext}}=0.05$、$\gamma=1$ 时，各向同性组的正确率降幅最小。相对无注入基线，各向同性、信号协方差和经验噪声协方差三组的变化依次为 **{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.isotropic.diff_vs_baseline.3|spp:2}}、{{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.signal_aligned.diff_vs_baseline.3|spp:2}} 和 {{get:ino.fc_activation_noise_probe.by_ext_sigma.0.05.curves.empirical_noise.diff_vs_baseline.3|spp:2}} 个百分点**。

在 $\sigma_{\mathrm{ext}}=0.1$ 时，部分条件下正确率略有上升，但这些差值的置信区间均包含零。现有结果未显示三种预设噪声能稳定提高正确率。对固定的分类权重差向量 $w$，噪声在判别分数上的方差为 $w^\top K w$。即使总方差相同，这个投影方差也可能不同。其与分类错误的关系还需直接测量。

---

## 9. 扩展 E2　旋转角调谐与群体解码

我们把解码目标从类别换成图像的旋转角，检验群体响应能在多大程度上区分相近的角度。

### 9.1 刺激构造与旋转伪影控制

取 20 张独立底图，每张从 $0^\circ$ 到 $350^\circ$ 每隔 $10^\circ$ 旋转一次。旋转前用 $5\times5$ 高斯核预模糊（标准差 0.8 像素），减小不同角度间的插值模糊差异。旋转采用双线性插值和镜像边界填充。每个角度分别加入 $\sigma=0.02$ 或 $0.05$ 的高斯像素噪声，每档 30 个试次。

### 9.2 调谐曲线的拟合与检验

对每张底图中的每个活跃单元，分别拟合三阶傅里叶曲线。36 个角度共用 7 个系数，基函数为 $1,\cos\theta,\sin\theta,\ldots,\cos3\theta,\sin3\theta$。每个角度用 15 个偶数序号试次拟合，在其余 15 个试次上计算决定系数 $R^2$，衡量曲线能解释多少角度间的平均响应差异。

假设各角度的试次方差相同，取拟合试次在各角度的样本方差的均值 $v$，下限为该底图各单元正方差均值的 $10^{-6}$ 倍。调谐信噪比为拟合曲线的峰谷差除以 $\sqrt v$。两个指标均按底图与单元的组合汇总。预设判据为在 $\sigma=0.05$ 时，至少 30% 的组合满足 $R^2>0.3$，且调谐信噪比中位数不低于 1。

{{table:rotation_gate_table}}

两层都满足预设判据。同一单元在 20 张底图上分别计数。结果表明，在给定底图和角度时，调谐曲线能预测新试次的平均响应。实验没有检验同一条曲线能否推广到新底图或未测角度。

### 9.3 最大似然解码、圆重心法与 Fisher 信息

**最大似然解码**。假设给定角度时各单元的响应独立且服从高斯分布。略去与角度无关的常数，群体响应 $\mathbf r$ 的对数似然为

$$\ell(\theta)=-\frac12\sum_u\frac{[r_u-\mu_u(\theta)]^2}{v_u}.$$

在步长为 $0.5^\circ$ 的圆周网格上选择使 $\ell(\theta)$ 最大的角度。计算保留了随角度变化的模板平方项。

**圆重心法**。令 $\theta_{\mathrm{pref},u}$ 为拟合曲线的峰值角，$w_u=\max[0,r_u-\min_\theta\mu_u(\theta)]$。按响应权重求偏好角的向量平均方向。

$$\hat\theta_{\mathrm{COM}} = \operatorname{atan2}\!\left(\sum_u w_u \sin\theta_{\text{pref},u},\ \sum_u w_u \cos\theta_{\text{pref},u}\right) \pmod{360^\circ}.$$

**Fisher 信息与下界**。若单元噪声相互独立、服从高斯分布，且各单元的方差不随角度变化，Fisher 信息可由调谐曲线的斜率计算。下式中导数以弧度为单位，系数 $(\pi/180)^2$ 将信息换算为每平方度。

$$I_F(\theta) = \left(\frac{\pi}{180}\right)^2 \sum_{u} \frac{\big[\mu_u'(\theta)\big]^2}{v_u},\qquad \mathrm{CRB}(\theta) = \frac{1}{I_F(\theta)}.$$

在这一模型和局部无偏等条件下，Cramér–Rao 下界（CRB）给出估计方差的下限。我们对每张底图的 36 个角度取 CRB 均值，再开平方，得到与均方根误差（RMSE）单位相同的参照。实际解码器可能有偏，且真实响应存在相关性，不能要求实测误差达到这一下界。

### 9.4 旋转角解码误差与模型检验

![图 18　连续旋转调谐曲线、群体 Fisher 信息、分角度 RMSE 与多基准对比](figures/fig18_continuous_tuning_fisher_crb.png)

{{table:rotation_table}}

{{table:rotation_diag_table}}

对每张底图，先将角度误差折回 $[-180^\circ,180^\circ)$，再计算各项指标。表中报告 20 张底图的中位数。MSE/CRB 先在每张底图内用平均均方误差除以平均 CRB，再跨底图取中位数。

**解码误差**。在两个噪声水平下，两层的高斯最大似然解码（MLE）误差均低于圆重心法（COM）。在 $\sigma=0.05$ 时，按底图和角度分别打乱各单元的试次后，`pool` 的 RMSE 中位数从 {{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_deg|num:2}}° 降至 {{get:rot.results_by_sigma.0.05.pool.median_rmse_mle_shuffled_deg|num:2}}°，`layer3` 从 {{get:rot.results_by_sigma.0.05.layer3.median_rmse_mle_deg|num:2}}° 降至 {{get:rot.results_by_sigma.0.05.layer3.median_rmse_mle_shuffled_deg|num:2}}°。这提示单元间的同步波动会影响解码精度。

**调谐曲线的留出残差**。对每个角度和单元，计算留出试次的平均响应与拟合值之差。将差值平方后除以拟合试次估计的方差，再对角度和单元取平均。若真实均值能由三阶傅里叶曲线表示、试次独立且方差已知，36 个角度的拟合值只占 7 个自由度。因此归一化残差的期望为

$$
\frac{1}{T_{\rm test}}+\frac{7}{36T_{\rm fit}}=\frac{1}{15}+\frac{7}{36\times15}\approx0.0796.
$$

实际分析需要估计方差并跨底图取中位数。为匹配这一过程，我们以拟合曲线和方差为参数，在独立同方差高斯模型下模拟 {{get:rot.results_by_sigma.0.05.pool.residual_reference.draws|int}} 次。每次分别模拟曲线空间内的 7 个分量与正交空间内的 29 个分量，重新估计方差（504 个自由度），应用相同的方差下限和汇总规则。以各次残差中位数的中位数为参照。两层的实测值均高于该参照，提示曲线形状或噪声假设与真实响应有差异。

**大角度误差**。在 $\sigma=0.05$ 时，`pool` 的绝对角误差中位数为 {{get:rot.results_by_sigma.0.05.pool.median_abs_ang_err_mle_deg|num:2}}°，绝对误差超过 60° 的试次占比中位数为 {{get:rot.results_by_sigma.0.05.pool.median_frac_err_gt_60deg_mle|pct:1}}。大误差对 RMSE 的影响更大。相关波动、模型偏差和大角度误差可能同时出现，现有对照无法分别量化它们的贡献。

---

## 10. 扩展 E3　训练噪声与泛化能力

### 10.1 训练时加入像素噪声对分类和表征的影响

分别用三个种子（{{get:matched.seeds.0|int}}、{{get:matched.seeds.1|int}}、{{get:matched.seeds.2|int}}）各训练一对 ResNet-20。每对模型从相同权重出发，使用相同的图像顺序、裁剪、翻转和优化方案。增强组在标准化前加入高斯噪声。三个种子共用训练与验证划分（种子 {{get:matched.training.split_seed|int}}）、测试底图和测试噪声。

| 配对训练设置 | 两组共用的条件与噪声干预 |
| --- | --- |
| 训练与验证 | 按类别分层划分训练集，45,000 张用于训练，5,000 张用于内部验证。测试图像不参与权重选择 |
| 训练噪声 | 干净组 $\sigma=0$。增强组为每个样本独立地从 $\{0,0.02,0.05,0.1,0.2\}$ 等概率抽取 $\sigma$，加高斯噪声后将像素截断至 $[0,1]$ |
| 图像处理 | 四周填充 4 像素后随机裁剪至 32 × 32，随机水平翻转，加噪并截断，最后按通道标准化 |
| 优化 | 小批量随机梯度下降，批大小 128，动量 0.9，权重衰减 $5\times10^{-4}$。学习率从 0.1 按余弦曲线降至 0，损失函数为交叉熵 |
| 权重选取 | 预先指定第 {{get:matched.training.epochs|int}} 轮，六个网络均用终点权重。验证集仅用于监测 |
| 测试 | {{get:matched.by_sigma.0.1.n_images|int}} 张底图，每档带噪条件每图 {{get:matched.by_sigma.0.1.trials|int}} 个试次，配对模型的输入相同 |

#### 三个训练种子下的配对结果

主要指标为 $\sigma=0.1$ 时增强组减干净组的十分类正确率差，以百分点计。每张底图先对试次取平均，再计算配对差。表中方括号和图中误差线表示每对模型的底图配对 95% 置信区间。

{{table:matched_by_seed}}

![图 19 补充一　左图为三个训练种子的平均正确率，右图为各对模型在 σ=0.1 下的正确率差、底图区间与跨种子均值](figures/fig19_matched_training.png)

跨种子汇总时，每对模型贡献一个差值。下表报告三个差值的均值、样本标准差和范围。其他噪声水平用于描述正确率随噪声强度的变化。

{{table:matched_training}}

- **带噪识别**。$\sigma=0.1$ 时，三次配对的正确率差均为正，均值为 **{{get:matched.by_sigma.0.1.gain.mean|spp:2}} 个百分点**，种子间样本标准差为 {{get:matched.by_sigma.0.1.gain.sd|pp:2}} 个百分点。在较弱的 $\sigma=0.01$ 下，差值从 {{get:matched.by_sigma.0.01.gain.min|spp:2}} 到 {{get:matched.by_sigma.0.01.gain.max|spp:2}} 个百分点，三次结果方向不一致。
- **噪声水平与训练效果**。在每个种子下，用 $\sigma=0.1$ 时的组间差值减去 $\sigma=0$ 时的组间差值。三次的平均变化为 {{get:matched.gain_change.mean|spp:2}} 个百分点，种子间样本标准差为 {{get:matched.gain_change.sd|pp:2}} 个百分点。
- **全部干净测试图像**。在全部 10,000 张干净测试图像上，干净组与增强组的平均正确率分别为 {{get:matched.full_clean_test.clean|pct:2}} 和 {{get:matched.full_clean_test.aug|pct:2}}，平均差值为 {{get:matched.full_clean_test.gain.mean|spp:2}} 个百分点，种子间样本标准差为 {{get:matched.full_clean_test.gain.sd|pp:2}} 个百分点。该集合包含上表的 1,500 张底图。

#### 噪声增强后，线性探针还需要在带噪数据上重拟合吗？

冻结六个网络的权重，分别从 `layer3` 和 `pool` 取特征。所有探针都在 $\sigma=0.1$ 下对同一批 1,500 张底图的 30 个试次进行十分类。同一批底图的前向顺序和批大小（{{get:matched.probe_batch_size|int}}）固定，以减少分批计算造成的数值波动。标准化和逻辑回归都只用相应的训练数据拟合。

- **干净固定探针**在 1,400 张干净训练图像上拟合，每图一次，正则化参数 `C={{get:matched.fixed_probe_C|num:1}}`，随后冻结。
- **三折重拟合**沿用第 6.1 节的方法。按底图分为 {{get:matched.probe_protocol.cv_folds|int}} 折，每次用 1,000 张底图各自的前 {{get:matched.probe_protocol.cv_train_trials|int}} 个带噪试次训练（`C={{get:matched.probe_protocol.cv_C|num:1}}`），预测其余 500 张底图的全部试次。同一底图的所有试次在同一个折中，每张底图只贡献一次折外评估结果。
- **相同训练底图对照**用与固定探针完全相同的 1,400 张训练底图、批次顺序、每图试次数和 `C`，仅在提取训练特征前加入 $\sigma=0.1$ 的像素噪声。训练和测试底图互不重叠，噪声种子分别为 `{{get:matched.probe_protocol.same_images_noise_seed|int}}` 和 `{{get:matched.noise_seed|int}}`。这一对照将训练样本数量和正则化强度固定下来。

下表按网络的训练方式区分干净组和增强组。各项正确率取三个种子的均值。差值为**重拟合减固定**（百分点），负值表示重拟合后正确率较低。

{{table:matched_probes}}

![图 19 补充二　左图为两层三个训练种子的平均读出正确率，右图为逐种子的探针绝对差距缩小量](figures/fig19_matched_probes.png)

对每个种子，记重拟合与固定探针的正确率差为 $g$。用 $\lvert g_{\rm clean}\rvert-\lvert g_{\rm aug}\rvert$ 衡量两种探针的差距缩小了多少。先取绝对值可避免不同种子的正负差值相互抵消。表中以种子配对，逐行给出双侧精确符号检验的原始 $p$ 值。

{{table:matched_probe_reductions}}

**在三次配对中，两层的探针差距都缩小了。** 三折重拟合下，`layer3` 和 `pool` 分别平均缩小 {{get:matched.probe_comparison.layer3.cv.absolute_reduction.mean|pp:2}} 和 {{get:matched.probe_comparison.pool.cv.absolute_reduction.mean|pp:2}} 个百分点。控制训练底图、样本数和正则化后，平均缩小量分别为 {{get:matched.probe_comparison.layer3.same_images.absolute_reduction.mean|pp:2}} 和 {{get:matched.probe_comparison.pool.same_images.absolute_reduction.mean|pp:2}} 个百分点。增强组的固定探针已能较好地读取带噪图像的类别信息，重拟合带来的额外收益有限。

每项比较都只有三个种子。在差值正负等可能的假设下，三次同向的双侧概率为 $2/2^3=0.25$。这些观察不足以确认跨种子的统计显著性，也不能说明两种探针等效。各层和两种分析共用模型与测试图像，不能合并当作独立重复。

#### 预训练基线与另一个增强模型的补充比较

另取从头训练的增强模型 M10-D（第 {{get:na.aug_model.final_ckpt_epoch_index|int}} 轮）与预训练基线比较。两者使用相同的测试试次，但初始化和训练流程不同，组间差异包含训练噪声以外的因素。

![图 19　预训练基线与 M10-D 的带噪识别和线性探针对比](figures/fig19_noise_augmentation_robustness.png)

{{table:m10d_robustness}}

猫狗二选一采用第 5 节的半 B 底图和默认判据。下表对两个模型分别拟合探针。固定探针使用相同的 1,400 张干净训练底图，重拟合探针采用带噪底图的三折分组交叉验证。

{{table:m10d_probes}}

在 $\sigma=0.1$ 时，预训练基线的 `pool` 重拟合探针比固定探针高 {{get:computed.base_pool_01_refit_minus_cf_pp|num:2}} 个百分点。增强模型的两种探针相差 {{get:computed.aug_pool_01_abs_refit_cf_diff_pp|num:2}} 个百分点。
- M10-D 的两种探针点估计接近。上文三次配对训练进一步比较了两层的绝对差距，单凭相近的正确率仍无法断言两种读出等效。

### 10.2 更换底图和噪声分布

保持第 6 节的读出方式，分别改变两项测试条件。第一组改用 1,500 张独立底图，仍加入高斯噪声。第二组保留主实验底图，改用截断前标准差相同的均匀噪声。两组均使用每图 20 个试次。

![图 20　独立底图池、均匀分布像素噪声与主实验条件下的重拟合读出对照](figures/fig20_robustness_checks.png)

{{table:robustness_table}}

在 $\sigma=0.1$ 时，三种条件下的重拟合探针均优于网络原始输出。主实验采用按底图配对的自助法区间，两个扩展条件采用底图配对 $t$ 区间。点估计相近，尚未检验不同条件之间是否等效。

---

## 11. 讨论与结论

**读出方式会改变对噪声相关的判断。** 对相同的 `pool` 响应，固定原始分类器时，打乱试次降低了所有受测规模的正确率。在打乱数据上重新训练后，16、32 和 64 个通道的正确率均高于原始组。分析群体编码时，需要说明读出是否随响应分布调整。

**训练经历影响带噪识别。** 三组配对模型中，增强组在 $\sigma=0.1$ 时都表现更好，固定探针与重拟合探针的差距也更小。结合第 6 节的结果，预训练网络在噪声下分类错误时，其内部响应中仍有可供其他读出利用的类别信息。分类正确率差不能换算为丢失的信息量。

**单元与网络的比较受任务限制。** 在本研究中，网络对像素噪声的耐受阈值通常高于单元。模型单元的连续激活没有描述神经元的脉冲时序，网络输出也只反映特定任务下的分类决策。以上观察适用于本实验中的模型和刺激条件。

## 12. 局限与后续研究

- **抽样范围**。每个卷积层抽取了 512 个单元，旋转实验使用 20 张底图。可更换单元子集和底图，检验结果对抽样的敏感性。
- **相关结构**。各噪声来源的相对变异未完全匹配。后续可在更细的掩码概率网格上匹配变异程度，并直接测量噪声在分类权重方向的投影。
- **角度估计**。三阶傅里叶曲线和对角高斯模型可能遗漏尖锐调谐、角度依赖的方差及单元间相关。可在同一留出集上比较允许方差随角度变化或估计单元间协方差的模型。
- **训练重复**。三个种子共用数据划分、网络结构和训练终点。需增加独立训练次数，并更换数据划分，评估训练效果的稳定性。

---

## 参考文献

1. 王睿. 《系统和计算神经科学导论》课程讲义 L1. *Introduction*.
2. 王睿. 《系统和计算神经科学导论》课程讲义 L4. *Neural Information Processing*.
3. Britten, K. H., Shadlen, M. N., Newsome, W. T., & Movshon, J. A. (1992). [The analysis of visual motion: a comparison of neuronal and psychophysical performance](https://doi.org/10.1523/JNEUROSCI.12-12-04745.1992). *The Journal of Neuroscience, 12*(12), 4745–4765.
4. Green, D. M., & Swets, J. A. (1966). [*Signal detection theory and psychophysics*](https://www.iucat.iu.edu/catalog/400294/librarian_view). Wiley.
5. Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal, 27*, [379–423](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x), [623–656](https://doi.org/10.1002/j.1538-7305.1948.tb00917.x).
6. Reinagel, P., & Reid, R. C. (2000). [Temporal coding of visual information in the thalamus](https://doi.org/10.1523/JNEUROSCI.20-14-05392.2000). *The Journal of Neuroscience, 20*(14), 5392–5400.
7. Preble, R., Venkatesh, P., Mihalas, S., & Harris, K. D. (2026). [Neural variability enhances artificial network robustness](https://arxiv.org/abs/2606.13801). arXiv:2606.13801 [预印本].
8. Pan, X., Coen-Cagli, R., & Schwartz, O. (2024). [Probing the structure and functional properties of the dropout-induced correlated variability in convolutional neural networks](https://doi.org/10.1162/neco_a_01652). *Neural Computation, 36*(4), 621–644.
