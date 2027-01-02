# L4 Project　像素噪声下的视觉编码与群体解码

《系统和计算神经科学导论》课程 L4 Project（占总评 30%，课件 L1 p15；Project Presentation 见 L1 p10）。选题依据为课件 L4 p70 的 Project Idea：把 L4 学到的编码、解码与信息分析方法应用到人工神经网络的人工神经元上。

代码实现、实验重算和文稿整理使用了 AI 助手。研究设计、分析方法和结果见[正式报告](报告.md)。

## 快速入口

| 交付物 | 路径 | 说明 |
| --- | --- | --- |
| **正式学术报告** | [`报告.md`](报告.md) | 面向任课教师的完整报告（RQ1–RQ4 + 连续旋转 CRB、内部掩码/噪声协方差、噪声增强训练三组扩展）。由脚本自动生成，**请勿直接手改**（改了会被覆盖，`--verify` 也会报错） |
| **汇报幻灯片（原生可编辑）** | `slides/L4_Project_汇报_原生可编辑.pptx` | 用 `python-pptx` 直接写入的原生形状/文本框/原生图表（双击图表即可“编辑数据”）/原生填色表格，无嵌套组合；封面署名五位组员；共 28 页：正讲第 1–11 页（建议用时约 9 分 15 秒）+ 补充与 Q&A 备查第 12–28 页；每页单人讲稿与建议用时写在备注（Speaker Notes）中 |
| **幻灯片 PDF（矢量文本）** | `slides/L4_Project_汇报.pdf` | 由 PowerPoint 从上述 PPTX 直接导出的 28 页矢量 PDF（含全部补充与备查页，便于课后审阅；现场若用 PDF 放映，正讲放第 1–11 页即可） |
| **按钮级改图与导出说明** | `slides/改图与导出说明.txt` | 中文逐步说明：在 PowerPoint 里如何改标题/配色/图表数据/文字框、如何导出 PDF 与图片，以及手动修改前为什么要先另存副本 |
| **结果图库** | `figures/` | 23 张正式结果图（`fig01_*`–`fig20_*`，含三张 `fig19_*`，另有 `figA1_*`），每张同时提供 `.png`（位图预览）、`.pdf`（嵌入 TrueType 字体的矢量图）、`.svg`（保留可编辑文字对象的 SVG）。早期基线图归档在 `figures/baseline_archive/` |
| **结果数据与运行记录** | `activations/*_results.json`、`activations/meta.json`、`audit/` | 结果与元数据用于生成表格和正文。服务器耗时与训练日志取自 `audit/` 存档。 |
| 基线源码快照与核查记录 | `audit/` | 早期基线（`f101d9b`）源码与参照 JSON 快照（`audit/baseline_src/`、`audit/baseline_data_ref/`）及审计脚本；早期内部核查过程稿归档于 `audit/体检报告与修改方案.md`（非正式报告正文） |

---

## 1. 一键复现管线

### 1.1 环境与依赖安装

- 核心分析环境（服务器实测版本）：Python {{get:meta.python_version|raw}}、PyTorch {{get:meta.torch_version|raw}}、torchvision `0.23.0+cu128`、NumPy {{get:meta.numpy_version|raw}}、scikit-learn {{get:meta.sklearn_version|raw}}、SciPy `1.13.1`、Matplotlib `3.9.4`。
- 幻灯片生成额外需要 `python-pptx`（本机实测 `1.0.2`）；在 Windows 上若要从 PPTX 自动导出矢量 PDF，需要本机安装 Microsoft PowerPoint（脚本仅用 PowerPoint 做导出与逐页预览检查，不用于画图）。

安装依赖：

```bash
pip install -r requirements.txt
```

### 1.2 首次准备大文件（仅第一次需要联网下载一次）

代码中激活提取与训练默认 `download=False`（训练与正式运行阶段**绝不联网**），模型源码只从固定提交 `{{get:cfg.MODEL_REVISION|raw}}` 的本地 torch hub 缓存离线加载（`source="local"`），并在每次加载预训练模型时核对权重 SHA-256。因此在新机器或干净目录上第一次运行前，先联网执行一次下面的准备脚本，把 **CIFAR-10 数据集** 和 **固定版本的预训练 ResNet-20 权重与 hub 仓库缓存** 准备好：

```bash
python - <<'EOF'
import torch, torchvision

# CIFAR-10 保存到仓库根目录下的 data/
torchvision.datasets.CIFAR10(root="data", train=True, download=True)
torchvision.datasets.CIFAR10(root="data", train=False, download=True)

# 在线触发一次固定提交的官方 torch.hub 下载，把权重和仓库代码存入默认 TORCH_HOME 缓存目录
m = torch.hub.load(
    "chenyaofo/pytorch-cifar-models:{{get:cfg.MODEL_REVISION|raw}}",
    "cifar10_resnet20", pretrained=True,
)
print("Prepared pinned CIFAR-10 ResNet-20 source and checkpoint cache.")
EOF
```

**服务器磁盘位置约定**：根分区 `/` 空间较小而 `/data0` 空间充足时，务必把仓库工作副本直接放在大盘上（例如服务器上的 `/data0/lzx11/ann_rigorous`），并设置缓存/临时目录环境变量到大盘；本机空间不足时也可把 `activations/`、`checkpoints/`、`data/` 三个目录软链接到移动硬盘或其他分区（Windows 管理员命令行 `mklink /D` 或普通权限目录联接 `mklink /J`，macOS/Linux 用 `ln -s`）。`.gitignore` 已排除 `data/`、`activations/*/`（`.npy` 目录包）、`checkpoints/`、`logs/`、`tables/`、缓存目录，**不会**误把大文件提交进 Git。

### 1.3 必须遵守的运行纪律（共享 GPU 服务器实测关键）

1. **强制单线程 BLAS**：启动 Python 之前就在 shell 导出 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`（`src/run_all.py` 在子进程启动前也已统一设置这五个变量）。在部分共享服务器上，多线程 OpenBLAS 自旋会导致矩阵运算卡在内核态空转；同时代码中不使用 `threadpool_limits` 动态改线程数（避免线程栅栏死锁）。
2. **一次只串行跑一套分析**：`run_all.py` 已按依赖顺序**严格串行**调用 11 个分析脚本，不要同时开多个进程池并行抢 CPU。交叉验证内部采用 `spawn` 进程池（每个 worker 是全新 Python 解释器，不继承父进程 BLAS 锁），特征数组以 `mmap_mode='r'` 共享页缓存读取。
3. **大盘缓存环境变量**：在服务器上运行前请导出 `TMPDIR`、`MPLCONFIGDIR`、`XDG_CACHE_HOME`、`TORCH_HOME` 指向大盘路径（详见 `run_all.py` 顶部说明）。

### 1.4 复现命令（在仓库根目录执行）

```bash
# 0) 单线程 BLAS 环境变量（也可直接依赖 run_all.py 内部设置，但命令行导出最稳妥）
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 完整流程会提取激活，训练 M10-D 和配对模型，运行 11 项分析并生成表格与报告
python src/run_all.py

# 跳过提取和训练需要全部激活、checkpoints/m10d_final.pt 和下述三份配对权重
# --skip-extract 也会先逐包校验 manifest、数组形状、底图集合、trial 完整性和标签一致性
python src/run_all.py --skip-extract --skip-train

# 单独复现三次配对训练，使用本地 CIFAR-10、模型源码和仓库中的 activations/meta.json
python src/train_matched.py --seed 20261225 --resume --num-workers 2
python src/train_matched.py --seed 20261226 --resume --num-workers 2
python src/train_matched.py --seed 20261227 --resume --num-workers 2
python src/analyze_matched.py

# 如只需用仓库中的三份评估 JSON 重新生成汇总、配对训练图与探针对照图，可单独执行下一行
python src/analyze_matched.py --summarize-only

# 从 JSON 重建全部 28 张表、报告.md 和 README.md
python src/build_report.py

# 只读核对报告、内嵌表格和 README。另可核对 PPTX 内容和改图说明
python src/build_report.py --verify
python src/build_slides.py --verify

# 重新生成原生可编辑 PPTX（在装有 python-pptx 的机器上运行；重跑会覆盖同名 PPTX，手改请先另存副本）：
python src/build_slides.py

# 在本机有 PowerPoint 时，自动导出矢量 PDF 并做页数/分组/文本溢出检查（可选）：
python src/build_slides.py --export-pdf
```

每个种子同时训练一对 ResNet-20，数据划分固定。`checkpoints/` 下的 `matched_noise.pt`、`matched_noise_20261226.pt` 和 `matched_noise_20261227.pt` 依次对应上述三个种子。`--resume` 从对应文件中两组共同完成的轮次继续，达到 160 轮后直接复用。若要重新初始化，可在备份权重后去掉 `--resume`。三次配对训练合计 {{get:matched.training_seconds|num:1}} 秒（含验证，按轮计时），设备为 `{{get:matched.devices|raw}}`。

`analyze_matched.py` 默认评估全部三对模型，写入 `activations/matched_noise*_results.json` 和 `audit/matched_train*_log.jsonl`，再生成 `activations/matched_seed_summary.json` 、配对训练图和探针对照图。若加 `--seed` 仅更新一对模型的评估，之后需要运行 `--summarize-only`。汇总先计算每对模型的正确率差（增强减干净），再计算三个差值的均值、样本标准差与范围。`build_report.py` 会从三份逐种子结果重算并核对汇总。

第 10.1 节的探针实验可直接复用这三份权重，执行 `python src/analyze_matched.py` 即可。`layer3` 和 `pool` 均在 $\sigma=0.1$ 下比较干净固定、带噪三折重拟合及使用相同训练底图的带噪重拟合。提取时使用 `meta.json` 的批大小（本次为 {{get:matched.probe_batch_size|int}}），训练底图前向顺序共用种子 `{{get:matched.probe_protocol.order_seed|int}}`。`probe_comparison` 记录每组的重拟合正确率、重拟合减固定的差值和逐种子绝对差距缩小量。各组在每张测试底图上先平均所有试次，跨种子检验的样本量为 3。

本地运行的各阶段耗时见 `logs/run_all_summary.json`。下列服务器历史记录来自 `audit/`，未包含新增的配对训练与评估。报告生成和校验都使用同一份存档，本机 `logs/` 中的试跑或续训记录不会改变这些历史数字。

- 噪声增强训练（160 epoch，`batch_size=128`）：{{get:traindone.total_seconds|num:1}} 秒；
- 激活全量提取（干净 + 8 档高斯 + 3 档均匀 + 6 组掩码 + 4 档稳健性池 + 2 档旋转共 20 余组前向，T=20–30）：GPU 前向分钟级完成（掩码子集单独重提 6 组实测约 20 秒）；
- 10 个正式分析脚本 + 表格导出串行合计：{{get:runall.total_seconds|num:1}} 秒（其中 `analyze_decoding.py` {{get:runall.steps.analyze_decoding.py|num:1}} 秒、`analyze_internal_noise.py` {{get:runall.steps.analyze_internal_noise.py|num:1}} 秒、`analyze_info.py` {{get:runall.steps.analyze_info.py|num:1}} 秒、`analyze_noise_aug.py` {{get:runall.steps.analyze_noise_aug.py|num:1}} 秒）。

---

## 2. 报告章节、代码、JSON 与图表对应表

| 报告章节 | 主题 | 分析脚本 | 读取的 JSON（`activations/` 下） | 图文件（`figures/` 下，均含 PNG/PDF/SVG） | 生成表格（`tables/` 下，自动生成） |
| --- | --- | --- | --- | --- | --- |
| 第 4 节（RQ1） | 类别调谐、类均值稀疏度 vs 单图零激活、CV² 与跨底图方差比 | `analyze_basics.py` | `basics_results.json` | `fig01`–`fig04` | `basics_sparseness_cv`、`basics_gap_cv` |
| 第 5 节（RQ2） | SDT、ROC/AUC/$d'$、固定判据下的预测偏向、半 A/B 阈值 $\sigma^*$、全层配对类别阈值比 | `analyze_sdt.py` | `sdt_results.json` | `fig05`–`fig07` | `sdt_sigma_thresholds`、`sdt_pc_table`、`sdt_allunits_threshold`、`sdt_aucs` |
| 第 6 节（RQ3 解码） | 干净固定 vs 噪声重拟合 LogReg、WTA/投票/泊松（±`-f`）/高斯 MLE | `analyze_decoding.py` | `decoding_results.json` | `fig08`–`fig10` | `dec_probe_key_sigma`、`dec_poisson_f_term`、`dec_templates` |
| 第 6.4 节（RQ3 信息） | MM 互信息、{{get:info.permutation.n_perm|int}} 次置换、经验 p 值与 Bonferroni 校正 | `analyze_info.py` | `info_results.json` | `fig11`–`fig12` | `info_perunit_table`、`info_smallword` |
| 第 7 节（RQ4） | SC/NC、控制空间距离偏相关、试次打乱后固定解码器与重训解码器的配对比较 | `analyze_noise.py` | `noise_results.json` | `fig13`–`fig14` | `noise_nc_summary`、`noise_spatial_bins`、`noise_shuffle_cv` |
| 第 8.1 节（E1） | 相关强度插值模拟 $\Sigma(\rho)$ 与真实/打乱锚点；高斯上界警示图 | `analyze_corr_sweep.py` | `corr_sweep_results.json` | `fig15`、`figA1` | `corr_sweep_table` |
| 第 8.2–8.3 节（E1） | 逐元素/通道共享内部掩码；等迹激活噪声协方差注入探针（Preble 对照） | `analyze_internal_noise.py` | `internal_noise_results.json` | `fig16`–`fig17` | `internal_cv_nc`、`internal_shuffle_table`、`preble_probe_table` |
| 第 9 节（E2） | 旋转角连续调谐、奇偶试次分半、高斯 MLE vs 圆 COM、Fisher 信息、CRB 与残差模拟参照 | `analyze_continuous_stimulus.py` | `rotation_results.json` | `fig18` | `rotation_gate_table`、`rotation_table`、`rotation_diag_table` |
| 第 10.1 节（E3） | 噪声增强训练 ResNet-20 对照、干净固定/重拟合表征探针 | `train_noise_aug.py` + `analyze_noise_aug.py` | `noise_aug_results.json` + `audit/m10d_train_log.jsonl` | `fig19_noise_augmentation_robustness` | `m10d_robustness`、`m10d_probes` |
| 第 10.1 节（E3） | 三次配对训练、相同试次测试、固定与重拟合探针对照 | `train_matched.py` + `analyze_matched.py` + `matched_summary.py` | `matched_noise*_results.json`、`matched_seed_summary.json`、`audit/matched_train*_log.jsonl` | `fig19_matched_training`、`fig19_matched_probes` | `matched_by_seed`、`matched_training`、`matched_probes`、`matched_probe_reductions` |
| 第 10.2 节（E3） | 独立新底图池（`rob`）与均匀分布像素噪声稳健性 | `analyze_robustness.py` | `robustness_results.json` | `fig20` | `robustness_table` |

公共模块说明：
- `src/config.py`：路径、层名、抽样种子、划分数量、噪声档位、正则化系数与配色（深青 `#1F6E6C`、柿色 `#B8563F`、冷灰）；
- `src/data_utils.py`：离线权重加载、带掩码下游传播的前向 hook 记录器、跨 σ 配对噪声生成、按 ID/trial 快速对齐（`to_aligned`）、`.npy` 目录包原子写入与 `mmap` 读取、`trial_shuffle`；
- `src/spawn_cv.py`：基于 `spawn` 的交叉验证执行器（支持 `logreg` 与 `gauss`，可复用原始训练折的标准化参数与分类器评估打乱测试集）；
- `src/info_word_draws.json` 保存原实验抽取的单元索引。改变置换次数时，群体互信息仍比较相同的 {{get:info.small_word.n_draws|int}} 组单元。
- `src/stats_utils.py` 实现未截断的 MM 互信息、零值比例达到 20% 时的单独分箱、置换检验、配对区间、阈值训练、统一 `save_fig`（同步输出 PNG/PDF/SVG）和严格 JSON 序列化（非有限值显式转 `None`）。
- `src/export_tables.py` + `src/build_report.py`：从 JSON 生成 28 张 Markdown 表，再填充 `report_src/报告_template.md` 和 `report_src/README_template.md` 生成 `报告.md` 与 `README.md`（`report_src/` 下的模板才是编辑入口）；
- `src/build_slides.py`：从同一份 JSON 和 `figures/` 生成原生可编辑幻灯片（所有数值直接从 JSON 读取，不手敲）。

---

## 3. 小组成员、汇报安排与交叉复核分工

**小组成员（封面署名，不分先后）**：李政轩、续博森、陈怡琼、许浩博、林大任（共 5 人）。

**汇报安排**：线上汇报，汇报时段为 **15:48–16:00（共 12 分钟）**，主要由 **1 人**汇报，封面署全部 5 位组员姓名。

- **正讲（第 1–11 页，封面 + 10 页正文）**：全讲建议用时约 **9 分 15 秒**，为开场衔接与老师提问预留约 2 分 45 秒；若提问也计入这 12 分钟且现场时间偏紧，跳过第 7 页（互信息）和第 10 页（研究局限）两页“可伸缩页”，剩余正讲建议用时约 **8 分 00 秒**，跳过后前后讲稿可直接衔接。
- **补充与备查（第 12–28 页）**：第 12–24 页为其余 RQ 与扩展实验结果页，第 25–28 页为 Q&A 备查页。正讲在第 11 页结束并停留，答疑时按需跳转；PPT 与 PDF 均保留全部 28 页，方便课后审阅完整结果。
- **讲稿与线上共享**：每页单人讲稿与建议用时写在备注（Speaker Notes）中，统一“我们/我代表小组”口吻，任何一位组员主讲均可直接照读。线上共享屏幕时共享“幻灯片放映”窗口，避免参会者看到演示者备注。按钮级操作与页码速查见 `slides/改图与导出说明.txt`。

代码与分析采用统一管线重算以保证口径一致；五位组员按模块分工做**交叉复核、数字与结论边界把关、答疑问题准备**：

| 姓名 | 交叉复核模块 | 报告对应 | 对应幻灯片 | 复核重点 |
| --- | --- | --- | --- | --- |
| 李政轩 | 实验设计、底图互斥划分与防泄漏、RQ1 编码基础与全篇口径一致性 | §1–§4、§3.5 | 正讲 P1–P4；补充 P12–P13 | 四个底图池互斥与 `meta.json` 记录；区分 $S$ 与单图零激活比例、CV² 与 Fano 的量纲 |
| 续博森 | RQ2 信号检测论 + 扩展 E2 连续旋转与 Fisher/CRB | §5、§9 | 正讲 P5；补充 P14–P17；备查 P25 | 代表单元 #{{get:sdt.best_unit_selected_on_halfA.unit_index\|int}} 的半 A 选择与判据方向；σ* 区间口径、课件 p66/p67 几何与 CRB 适用前提 |
| 陈怡琼 | RQ3 群体解码、模板似然与互信息置换检验 | §6 | 正讲 P6–P7；补充 P18；备查 P26、P28 | 干净固定/重拟合探针折划分；泊松 −f 项含义；块置换与 Bonferroni 校正后 p 值口径 |
| 许浩博 | 扩展 E3 噪声增强训练、三次配对训练与稳健性复核 | §10 | 正讲 P8；补充 P19–P20 | 三个种子的同初始化与同划分配对、第 160 轮权重；区分底图 bootstrap 区间与种子间标准差 |
| 林大任 | RQ4 噪声相关与试次打乱 + 扩展 E1 相关扫描、内部噪声探针 + 局限总结 | §7、§8、§11–§12 | 正讲 P9–P11；补充 P21–P24 | 原始/固定/重训三组差值方向（−17.84 pp、+4.79 pp）；Preble 探针阴性结果与固定读出不能验证投影符号的表述边界 |

---

## 4. 基线复核（可选，仅用于核查早期体检记录）

早期基线提交 `f101d9b` 的内部核查记录归档于 `audit/体检报告与修改方案.md`（历史过程稿，非正式报告正文）。为保证在 `src/` 已替换为最终管线后基线核查仍可原样运行：

- 基线 `f101d9b` 的 7 个原始源码文件按 git blob 原样存放在 `audit/baseline_src/`，对应的 6 个参照 JSON 快照存放在 `audit/baseline_data_ref/`；
- `audit/reproduce_audit.py` 的模块导入与参照 JSON 读取均指向上述快照目录，只读重算并覆盖写入 `audit/audit_results.json`；
- 该脚本的大体积输入仍是基线格式的 `.npz`（`activations/clean.npz`、`activations/noisy.npz`、`activations/noisy_s001.npz`，以及可选的其他早期噪声档 `.npz`），本机若保留这些早期文件即可运行；最终正式分析**不使用**这些旧 `.npz`，而是读取服务器大盘上的新版 `.npy` bundle 目录。

运行基线复核命令（需先具备上述基线 `.npz` 文件）：

```bash
PYTHONIOENCODING=utf-8 python audit/reproduce_audit.py
```

---

## 5. 数据与产物不入库的边界

以下文件/目录一律不进 Git（已在 `.gitignore` 配置）：
- `data/`（CIFAR-10 原始批次与图片缓存）；
- `activations/*/`（按数据集分目录存放的 `.npy` bundle，每个含若干 `.npy` 文件和 `manifest.json`；本项目从不写 zip 格式 `.npz`，读取也统一走内存映射）；
- `checkpoints/`（含 `matched_noise*.pt`、`m10d_final.pt`、`m10d_last.pt`、`m10d_best_val.pt` 等训练权重）；
- `logs/`、`tables/`（表格同时由 `build_report.py` 直接嵌入 `报告.md`，`tables/*.md` 只是方便单独查看的副本）、`.cache_runtime/`、`.tmp/`、`.mplconfig/`、`__pycache__/`。

服务器上对应的大盘存储位置为 `/data0/lzx11/ann_rigorous/` 下的 `activations/`、`checkpoints/`、`data/` 与 `logs/`，本机 Git 工作区只保存轻量代码、模板、JSON、图和文档。
