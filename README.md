# 基于 SEATrack 的 RGB-T 跟踪毕业设计

本项目以 SEATrack 为基线，研究 RGB 与热红外信息如何更有效地协同完成目标跟踪。工作包括基线复现、跨模态空间自相似约束（SS）、SS 消融与退化诊断、频域融合，以及寄存器 token 与 Register Guidance。仓库同时保留早期 RGB-D、RGB-E 实验和毕业设计汇报材料。

**本 README 是整个项目的总入口。** 各方向的代码与资料已汇集于当前 `main`；历史实验分支名称不代表当前工作区分支。详细实现进入专项说明，实时任务状态以真实日志为准。

| 阅读目的 | 入口 |
|---|---|
| 理解项目原理、方法与主要结论 | 本文 |
| 接手工作、查当前任务和服务器查询命令 | [项目交接](项目交接.md) |
| 查找专题解释、原始结果、部署和汇报材料 | [完整资料索引](PROJECT_GUIDE.md) |
| 追溯研究要求与逐日过程 | [师兄想法](师兄想法.md) · [实验日记](diary.md) |
| 安装与了解原始 SEATrack | [上游项目说明](SEATrack-main/README.md) |

## 1. 基线做什么，本项目改什么

给定首帧目标框，跟踪器从 RGB／热红外图像中裁出目标模板；随后依据上一帧预测框裁出搜索区域，在其中预测当前目标位置。因此，表征质量、跨模态融合和搜索区域是否覆盖目标都会影响最终跟踪结果。

默认 RGB-T 配置的主要流程：

```text
RGB + 热红外：模板 128×128、搜索区域 256×256
    ↓ 两模态分别使用共享 patch embedding，patch 大小 16×16
每个模态：64 个模板 token + 256 个搜索 token，特征维度 768
    ↓ 12 层 ViT，AMG-LoRA 跨模态注意力引导 + HMoE 特征交互
末层 RGB 与热红外搜索特征相加
    ↓ CENTER 预测头：目标分数、尺寸、偏移
窗口约束与框解码 → 当前预测框 → 下一帧搜索区域
```

基线采用参数高效微调，主要训练 `lora/moe/scaling` 参数，冻结主干的大部分参数及预测头。本项目沿用这套基础框架，分别探索训练约束、融合方式和 token 架构；它们不是默认同时开启的一套模型。

| 方向 | 研究问题 | 改动位置 |
|---|---|---|
| SS（10.18） | 两模态的空间关系对齐，能否改善跟踪？ | 中间层表征上的辅助训练损失 |
| SS 消融（11.12） | 模板、搜索背景、层次和约束强度，谁影响效果？ | SS 区域、系数和层选择，配合诊断 |
| 频域融合（11.9） | 两模态低频／高频互补，能否改善融合？ | 末层搜索特征；历史上也探索过决策图 |
| 寄存器与 RG（11.18） | 增加非空间 token 并作特征外推，能否改善表征？ | 后段 Transformer token 与推理特征 |
| Patch-to-CLS SS（12.14） | 用可学习 `[CLS]` 作语义锚点替代全量两两 SS，能否减噪降维？ | 尾部附加可学习 `ss_cls_token` 与 patch-to-CLS 对齐损失 |

## 2. 各方向的目的、做法与结果

### 2.1 空间自相似约束（SS）

**目的：** 不要求 RGB 与热红外逐点特征值相同，而是约束它们在同一区域内的空间关系一致。

**做法：** 对 token 特征归一化，计算区域内所有 token 两两余弦相似度矩阵 `S = U Uᵀ`，以两模态相似度矩阵的 MSE 作为 SS 损失。模板与搜索分别计算，在从 0 编号的 block 3、5、7、9、11 的**输入处**取特征，跨层平均：

```text
总损失 = 跟踪损失 + SS_WEIGHT × mean_layers(
    TEMPLATE_WEIGHT × 模板SS + SEARCH_WEIGHT × 搜索SS)
```

初版外层系数为 0.1、两区域系数各 0.5，因此每项有效系数为 0.05。SS 不引入可训练参数，普通跟踪推理不计算该损失，但训练后的权重仍受 SS 影响。关闭 SS 开关不能把一份 SS 权重变回独立基线。

**结果：** 初版在 RGBT234 上提升，在 LasHeR 及历史 RGB-D／RGB-E 指标上下降，不能概括为普遍有效或全部退步。当前实现是完整 pairwise SS；[早期理解笔记](理解.md)中的语义 anchor 是设想，不是已实现模块。

详细机制、代码与配置见 [SS 实现说明](SEATrack-main/README_SS.md)。

### 2.2 SS 消融、搜索漂移与优化诊断

**目的：** 判断退化来自搜索背景约束、约束总强度、作用层次，还是跟踪误差积累。

- **template-only：** 仅保留模板 SS，有效系数 0.05。
- **target-aware：** 保留模板 SS，搜索区域利用训练标注约束前景—前景和双向前景—背景关系。
- **half-weight：** 同时保留模板与搜索，两项有效系数各降为 0.025。
- **search-only：** 仅保留搜索 SS，多层有效系数 0.05；另有单层 l3／l5／l7／l9／l11 配置。

**结果：** template-only 和 target-aware 只恢复部分 LasHeR 表现；search-only 多层全量测试已完成，未恢复成功率。单层配置存在，但尚无五组完整重训及评测完成证据。半权重状态见下表。

两个诊断解释了问题的一部分：

- [搜索区域交叉回放](汇报/结果/搜索区域对照/实验记录.md)：在 5 个已知失败案例中固定模板、交换上一帧框，发现搜索区域漂移能解释部分退化。这是单步回放，不是闭环恢复率或全量因果结论。
- [训练动态](汇报/结果/SS_search_训练动态_20261118/Python版/读图说明.md)与[梯度诊断数据](汇报/结果/SS_优化动态_20261121)：SS 持续下降，但验证 IoU 约第 25 轮后趋于平台。ep60 的 48 批局部诊断中，加权 SS／跟踪梯度范数比中位数仅 0.04257%，梯度余弦中位数 0.01155，20/48 批为负。这不是全程梯度分析，也不是三次独立重训，不能仅据此决定增大系数。

配置及逐层日志见 [SS 消融说明](SEATrack-main/README_SS_ABLATION.md)。

### 2.3 频域融合

**目的：** 检查 RGB 与热红外在低频结构、高频细节上的互补性。

**当前实现：** 在末层归一化后的搜索特征上做二维 FFT，按径向截止频率 0.25 分离低／高频，混合完整复数频谱后逆变换。提供原始相加、等权、RGB 低频＋IR 高频、IR 低频＋RGB 高频四组对照，均关闭 SS。固定融合没有新增可训练参数；等权配置结合增益 2 与原始相加等价。

**已有结果来自另外两类历史诊断，不能直接当作当前无 SS 配置的全量结果：**

| 历史实验 | 做法 | 结果与边界 |
|---|---|---|
| 特征频段互换 | 在基线及初版 SS 上回放 8 个选定片段，共 88 帧、880 次预测 | SS 的 whitesuvturn 关键帧 IoU 从 0 到 0.8111，但稳定 66 帧均值从 0.8016 降至 0.7713；局部能救回，也会损伤稳定片段 |
| 可学习决策图融合 | 冻结初版 SS，仅学习低／高频两个全局权重；训练 384 帧、验证 128 帧 | 验证交叉熵 2.72052→2.69162，局部序列改善有限；没有全量收益结论 |

当前未核实到频域方案的最终全量评测结果。复现实验必须核对权重来源，不能将冻结初版 SS 的诊断与无 SS 基线实验混用。

详见 [当前频域模块](SEATrack-main/README_FREQUENCY_FUSION.md)、[历史特征观察](汇报/结果/RGBT频段互换观察/实验记录.md)、[决策图实验数据](汇报/结果/RGBT决策图频段融合)。

### 2.4 寄存器 token 与 Register Guidance

**目的：** 在无 SS、无频域融合的基线上，独立检验寄存器是否改善特征及跟踪表现。

**做法：** 在 block 9 输入处（从 0 编号，前 9 层之后）插入 4 个可学习寄存器，两模态共享初始参数、随后分别演化，共新增 3072 个参数。寄存器参与后续注意力、AMG 和 MLP，不进入空间 HMoE 分组；最终 LayerNorm 前移除，保留原搜索特征尺寸与预测头。

训练始终使用寄存器。推理时可对同一训练权重的有／无寄存器搜索特征作外推：

```text
F_RG = F_reg + w × (F_reg − F_no_reg)
```

`w=0` 只执行一次骨干前向；`w>0` 执行两次，再运行一次预测头。这里是对参考方法的跟踪特征层适配，不是扩散采样复现；同权重的无寄存器前向也不是独立训练基线。

**结果（2026-11-26 09:59，北京时间核验）：** 60 轮训练完成，使用同一份 ep60 权重的 `w=0` 与预设 `w=1` 均完成 LasHeR、RGBT234 全量评测。每组覆盖 LasHeR 245 条／220703 帧、RGBT234 234 条／116649 帧。

| 方案 | LasHeR PR | LasHeR NPR | LasHeR SR | RGBT234 MPR | RGBT234 MSR |
|---|---:|---:|---:|---:|---:|
| 历史基线 | 71.57 | 67.83 | 57.51 | 86.14 | 63.73 |
| 寄存器，w=0 | 70.28 | 66.36 | 56.28 | 86.55 | 63.56 |
| 寄存器＋RG，w=1 | 69.72 | 65.88 | 55.82 | 87.06 | 63.88 |

以上指标单位为百分比。寄存器 `w=0` 相对历史基线，LasHeR SR 下降 **1.23** 个百分点、RGBT234 MSR 下降 **0.17** 个百分点。加入 RG 后，相对同权重 `w=0`，LasHeR SR 再下降 **0.46** 个百分点，RGBT234 MSR 提升 **0.32** 个百分点；后者比历史基线高 **0.14** 个百分点。

**结论：当前配置尚未获得跨数据集一致的成功率提升。** RG 的效果依赖数据集，不能据此声称寄存器或 RG 已解决跟踪退化。实验仅有一次训练；与历史基线的训练设置尚未完全核对一致，因此不能将差异完全归因于架构。`w=0` 与 `w=1` 使用同一权重，可直接比较此次 RG 干预效果，但 `w=1` 是预设对照值，并非验证集选择的最优值。RGBT234 采用 `rounded_reference_protocol`，Python 评测尚未与 MATLAB 执行交叉验证。

末轮验证平均范数：寄存器 **279.32**、patch **487.20**，不支持“寄存器平均范数更高”的表述。空间平滑度与统一条件下的推理耗时仍待测量。原始指标、精确差值与比较限制见 [全量结果分析](汇报/结果/Register_ep60_20261125/全量结果分析.md)。

详见 [寄存器实现说明](SEATrack-main/README_REGISTER_GUIDANCE.md)、[部署说明](server_setup/register_20261123/README.md)与[当前交接](项目交接.md)。

### 2.5 Patch-to-CLS 空间自相似对齐（可学习 `[CLS]` 锚点）

**动机：** 原版全量 `pairwise` SS 对每个区域内的所有 patch 两两计算余弦相似度（搜索区 $256 \times 256 = 65536$ 对，模板区 $64 \times 64 = 4096$ 对）。在 RGB-T 跟踪中，搜索区域大部分是背景，RGB（纹理/光照）与热红外（温度分布）在背景区域的物理成像差异天然很大，强行对齐全部“背景—背景”两两关系容易引入噪声梯度并损伤模态互补性。因此引入一个可学习的全局 `[CLS]` token 作为统一语义锚点，用每个 patch 到 `[CLS]` 的一维相似度分布替代全量两两矩阵，将对齐目标从“逐对背景细节一致”转为“围绕全局语义中心的重要度分布一致”，同时把单层计算量从 $O(N^2)$ 降至 $O(N)$。

**设计思路：**

1. **尾部拼接可学习 `ss_cls_token`（兼容原序列与 HMoE）**
   - 在 `MODEL.SS.MODE = 'cls'` 时，于指定层 `CLS_INSERT_LAYER`（默认第 0 层）向 RGB 与热红外两条流各拼接 1 个共享初始值的可学习参数 `ss_cls_token`（形状 `[1, 1, 768]`，仅新增 768 个可训练参数，已纳入 PEFT 白名单）。
   - `ss_cls_token` 拼接在 `[template(64); search(256)]` 的**末尾**（总长 321），而不是开头：既保持模板与搜索的切片偏移完全不变，又与 `CEBlock_AP` 中 HMoE 的 `F.pad` 逻辑天然兼容（HMoE 只对前 320 个空间 token 做跨模态分组融合，末尾 `ss_cls_token` 补 0 保持残差，但完整参与每一层 self-attention、AMG-LoRA 与 MLP 交互）。
   - 过完 12 层后、进入最终 `LayerNorm` 与 CENTER 预测头前裁除 `ss_cls_token`，保持预测头输入仍为 `[B, 256, 768]`。
2. **Patch-to-CLS 跨模态对齐损失**
   - 在 `SS.LAYERS`（默认 block 3、5、7、9、11 的输入处），分别取出两模态的 patch 特征 $p_i$ 与当前层演化后的 `[CLS]` 特征 $c$，在 FP32 下计算归一化余弦相似度向量：
     $$s_i^{\text{RGB}} = \cos(p_i^{\text{RGB}},\ c^{\text{RGB}}), \quad s_i^{\text{TIR}} = \cos(p_i^{\text{TIR}},\ c^{\text{TIR}})$$
   - 模板区（长度 64）与搜索区（长度 256）分别计算两模态相似度向量的 MSE，按原有公式 `SS_WEIGHT × mean_layers(TEMPLATE_WEIGHT × 模板 + SEARCH_WEIGHT × 搜索)` 加权汇总，完全复用现有日志与训练器接口；默认 `MODE = 'pairwise'` 保持旧实验向后兼容。
3. **训练/推理一致与需关注的风险**
   - 推理时必须使用对应 `rgbt_ss_cls` 配置并严格加载权重（通过 `SEATRACK_CHECKPOINT`），因为前向序列需同样拼入 `ss_cls_token` 以匹配训练时的注意力分布（推理阶段跳过 SS loss 计算）。
   - 需持续观察两个风险点：一是可学习 `[CLS]` 是否会出现正交/常数“捷径退化”（导致 `Loss/ss` 迅速塌缩为 0）；二是向冻结 OSTrack 主干引入预训练未见过的额外 token 是否带来分布扰动。

**当前验证与状态（2026-12-14 20:59 北京时间核验，训练中）：**

- 服务器 `test_semantic_alignment.py` **12/12 单元测试通过**；2 轮 GPU 短测通过（峰值显存 2555 MiB，`ss_cls_token` 正常更新 0.001598）。
- 60 轮正式训练运行于 GPU 2（`tmux` `ss_cls_20261214`，目录 `/nas/liziyan103/seatrack/training_runs/20261214_ss_cls`），已推进至第 7/60 轮（6650/15000 microbatch）；第 5 轮验证 `IoU = 0.73955`、`Loss/ss = 0.00481`，目前未观察到 `Loss/ss` 塌缩为 0。尚无 60 轮权重与全量 LasHeR／RGBT234 评测结论。

详见 [rgbt_ss_cls.yaml](SEATrack-main/experiments/seatrack/rgbt_ss_cls.yaml)、[semantic_alignment.py](SEATrack-main/lib/models/layers/semantic_alignment.py)与[当前交接](项目交接.md)。

## 3. 已归档的主要跟踪结果

下表单位为百分比，SR 与 MSR 属于不同数据集，不能横向当作同一指标。数值展示保留两位小数，原始精度及协议见证据文件。

| 实验 | LasHeR SR ↑ | RGBT234 MSR ↑ | 证据／状态 |
|---|---:|---:|---|
| 未加 SS 基线 | 57.51 | 63.73 | [基线身份说明](汇报/结果/LasHeR_旧基线_20261104/README.md)、[对照表](汇报/结果/RGBT_SS_AB_ep60/20261112_ss_target-aware/full/comparison.md) |
| 初版 SS | 56.71 | 64.67 | 同上对照表 |
| template-only | 57.31 | 64.03 | 同上对照表 |
| target-aware | 57.29 | 64.06 | 同上对照表 |
| search-only 多层 ep60 | 56.70 | 63.60 | [两套全量评测记录](汇报/结果/SS_search_ep60_20261119/评测记录.md) |
| half-weight ep60 | 56.95 | 待核验 | [归档结果](汇报/结果/SS_half_ep60_20261123)；11月23日11:44核验时 RGBT234 为 89/234 条 |
| 寄存器 ep60，w=0 | 56.28 | 63.56 | [全量比较](汇报/结果/Register_ep60_20261125/全量结果分析.md) |
| 寄存器＋RG ep60，w=1 | 55.82 | 63.88 | 同一寄存器权重，预设指导系数 |
| 频域融合 | — | — | 尚无已核实的全量结果 |
| Patch-to-CLS SS (`rgbt_ss_cls`) | 运行中 | 运行中 | 60 轮正式训练中（2026-12-14 20:59 核验至第 7 轮），全量评测待做 |

search-only 全量覆盖 LasHeR 245 条、220703 帧和 RGBT234 234 条、116649 帧，沿用 Python 评测协议，尚未与官方 MATLAB 交叉验证。旧 A/B 每轮 937 次更新，search-only 每轮 1875 次更新，训练预算并未完全对齐，不能把差异全部归因于 SS 区域选择。

历史跨模态复现中，基线→初版 SS：VisEvent SR 60.26→59.63，DepthTrack F 63.23→60.97，VOT22RGBD EAO 0.73760→0.72659。详见[阶段实验日志](seatrack/实验日志.md)及[复现日志](seatrack/复现日志.md)；其中部分历史权重来源仍需追溯，不统一称为“官方基线”。

**报告结论时区分三层证据：** 训练／验证 IoU 描述采样批次表现；单帧与短片段回放用于诊断；完整测试集 SR／MSR 才用于比较对应协议下的跟踪性能。SS 损失下降、代码测试通过、任务启动成功均不等于精度提升。

## 4. 代码与配置入口

```text
thesis/
├── README.md / PROJECT_GUIDE.md     项目总览 / 专题资料索引
├── 项目交接.md / AGENTS.md           当前任务与证据 / 协作约定
├── 师兄想法.md / diary.md            原始研究要求 / 逐日实验记录
├── SEATrack-main/                   模型、训练、评测与专项 README
│   ├── experiments/seatrack/        各方向 YAML 配置
│   ├── lib/models/                  主干、融合与辅助模块
│   ├── lib/train/                   数据、损失、优化器与训练器
│   ├── lib/test/                    跟踪器、参数与评测支持
│   └── tests/                      SS、频域、寄存器测试
├── server_setup/                    独立部署、诊断与监控脚本
├── seatrack/                        历史复现日志、阶段日志与日记存档
└── 汇报/
    ├── 结果/                       原始指标、诊断数据、图片与说明
    ├── 项目梳理/                   带日期的项目解释材料
    └── PPT/                        演示文稿、讲稿与制作工作区
```

| 代码入口（相对 `SEATrack-main/`） | 作用 |
|---|---|
| [lib/models/seatrack/vit_ci.py](SEATrack-main/lib/models/seatrack/vit_ci.py) | 双模态 ViT、SS 取特征位置、寄存器、RG 与搜索特征融合 |
| [lib/models/seatrack/seatrack.py](SEATrack-main/lib/models/seatrack/seatrack.py) | 骨干与预测头组装、搜索特征到目标框的预测 |
| [lib/train/actors/seatrack.py](SEATrack-main/lib/train/actors/seatrack.py) | 跟踪损失、SS 加权与日志 |
| [lib/train/base_functions.py](SEATrack-main/lib/train/base_functions.py) | 数据加载、可训练参数及优化器 |
| [lib/test/parameter/seatrack.py](SEATrack-main/lib/test/parameter/seatrack.py) | 配置、checkpoint 与任务映射 |
| [lib/test/tracker/seatrack.py](SEATrack-main/lib/test/tracker/seatrack.py) | 逐帧裁剪、前向与预测框更新 |

[配置目录](SEATrack-main/experiments/seatrack)中的主要入口：

| 配置名 | 用途 |
|---|---|
| `rgbt` / `rgbd` / `rgbe` | 原基线与历史多模态复现 |
| `rgbt_ss` / `rgbd_ss` / `rgbe_ss` | 初版 SS |
| `rgbt_ss_search` / `rgbt_ss_search_l3,l5,l7,l9,l11` | 搜索区域多层／单层 SS；后者表示五个独立配置名 |
| `rgbt_ss_cls` | Patch-to-CLS SS（尾部可学习 `ss_cls_token`，`MODE=cls`） |
| `rgbt_freq_baseline` / `rgbt_freq_equal` | 无 SS 原始相加／等权频域对照 |
| `rgbt_freq_rgb_low` / `rgbt_freq_ir_low` | 无 SS 的两种低／高频互换 |
| `rgbt_register` / `rgbt_register_guidance` | 寄存器训练与 w=0 评测／同权重 RG 评测 |

template-only、target-aware、half-weight 的历史部署设置见 [A/B 结果说明](汇报/结果/RGBT_SS_AB_ep60/20261112_ss_target-aware/full/comparison.md)和[交接](项目交接.md)，不能仅用本地默认 YAML 代替服务器实际配置。

## 5. 环境、运行与核验

1. 按[上游 README](SEATrack-main/README.md)准备环境、预训练权重和数据；训练数据路径在 `lib/train/admin/local.py`，测试路径在 `lib/test/evaluation/local.py` 配置。数据划分见[说明](SEATrack-main/lib/train/data_specs/README.md)。本机主要用于开发和材料整理，正式训练在服务器进行。
2. 选择一个研究方向，核对实际配置、初始化权重、训练预算和输出目录。频域／寄存器评测按专项说明设置 `SEATRACK_CHECKPOINT`；核对 checkpoint 来源和 LoRA 合并状态。旧 RGB-T 评测脚本有硬编码路径，必须按实际数据位置配置。
3. 服务器在 `training_runs/<实验>/code` 中使用独立代码快照，数据共用 `datasets/`，评测产物保留在独立目录。本地代码修改不会自动进入正在运行的任务。共享 GPU 启动前检查占用，不重复启动已有任务。
4. 使用对应部署说明运行。寄存器当前入口为 [register_20261123](server_setup/register_20261123/README.md)；已有任务的日志、tmux、权重路径统一查[项目交接](项目交接.md)，不根据本 README 的旧快照重启。
5. 完成后同时核对进程退出、最终权重、完整轨迹、指标文件及序列／帧数。生成轨迹和计算指标是两个步骤，tmux 存在或 checkpoint 写出都不能单独证明全量评测完成。

服务器已确认的 Python 为 `/nas/liziyan103/anaconda3/envs/seatrack/bin/python`，项目根为 `/nas/liziyan103/seatrack`。本机可用已有 `nwpu-ssh` 脚本连接（先直连、后 VPN），或用 SSH 别名 `nwpu-server`。校外连接依赖 `nwpu-vpn` 容器和 EasyConnect 登录；容器启动不代表已登录。连接细节与故障判断见[交接](项目交接.md)，此处不存储凭据。

监控脚本本地检查：

```bash
python3 -m unittest discover -s server_setup/tests -p test_training_monitor.py
```

模型专项检查见各方向 README；本次总览整理未重新运行训练或模型测试。

## 6. 文档与证据如何使用

- **README：** 项目定位、方法、主要结果与入口。
- **[PROJECT_GUIDE](PROJECT_GUIDE.md)：** 按主题查找解释文档、诊断记录、部署包和汇报材料。
- **[项目交接](项目交接.md)：** 当前任务、最后核验时间、实际运行路径与下一步。
- **[diary](diary.md)及历史日志：** 保留当时过程；早期“未完成”可能被后续结果覆盖。
- **[汇报/结果](汇报/结果)：** 原始数字与协议；PPT 是带日期的表达材料，不替代实验产物。

遇到冲突，优先核查真实日志、实际加载的代码／配置／权重及原始结果，再参考带日期记录。原 SEATrack 的论文、引用、安装与公开结果保留在[上游说明](SEATrack-main/README.md)；上游宣称的性能不等于本项目改动后的实测性能。

文档整合日期：2026-11-25。本次仅核对本地代码与归档资料，服务器状态沿用各自注明的最后现场核验时间。

2026-11-26 结果更新：补入寄存器与 RG 两套全量评测，依据已归档 JSON 及当日09:59现场核验；本次文档编辑未重新查询服务器。
