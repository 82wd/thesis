# 基于 SEATrack 的 RGB-T 目标跟踪毕业设计

> 以 **SEATrack**（参数高效微调 ViT + AMG-LoRA + HMoE）为基线，围绕 **跨模态空间自相似约束（SS）** 开展方法演进、退化诊断与消融验证，同时归档频域融合与寄存器（Register Guidance）两条探索支线。

**快速导航：**
[项目交接与实时任务](项目交接.md) · [完整资料索引](PROJECT_GUIDE.md) · [实验日记](diary.md) · [师兄想法](师兄想法.md) · [上游 SEATrack](SEATrack-main/README.md)

> [!NOTE]
> 所有方向代码与资料已汇集于 `main` 分支（历史实验分支名不代表当前工作区）。**当前进行中：** 实验 3 `rgbt_ss_proto` 60 轮正式训练中（GPU 6，2026-12-21 14:05 现场核验至第 2 轮）。实时状态以服务器日志与 [项目交接](项目交接.md) 为准。

---

## 1. 研究演进与核心结果

### 主线演进路线

```mermaid
flowchart LR
    B["SEATrack 基线 (SR 57.51)"] --> S1["初版 Pairwise SS (O(N²), SR 56.71)"]
    S1 --> SA["SS 消融与诊断 (背景噪声 / 漂移)"]
    SA --> C1["实验 1: Patch-to-CLS (w=0.1, SR 57.65)"]
    C1 --> C2["实验 2: w=5.0 消融 (SR 56.79)"]
    C2 --> D["96 帧热图/PiB 诊断 (塌缩与背景反转)"]
    D --> P["实验 3: Prototype-KL (零参数, 5/7/9 层, 训练中)"]
```

### 全量跟踪结果总览

下表单位为百分比（%），括号内为相对同协议基线的百分点（pp）差值。SR（LasHeR，245 序列 / 220,703 帧）与 MSR（RGBT234，234 序列 / 116,649 帧，`rounded_reference_protocol`）属不同数据集，不作横向对比。

| 类别 | 实验方案 | LasHeR SR ↑ | RGBT234 MSR ↑ | 状态与证据 |
|---|---|---:|---:|---|
| 基线 | 未加 SS 基线 | 57.51 | 63.73 | [基线说明](汇报/结果/LasHeR_旧基线_20261104/README.md) · [对照表](汇报/结果/RGBT_SS_AB_ep60/20261112_ss_target-aware/full/comparison.md) |
| **SS 主线** | 初版 Pairwise SS | 56.71 (−0.80) | **64.67** (+0.94) | 同上对照表 |
| | ↳ template-only / target-aware | 57.31 / 57.29 | 64.03 / 64.06 | 同上对照表 |
| | ↳ search-only 多层 ep60 | 56.70 (−0.81) | 63.60 (−0.13) | [评测记录](汇报/结果/SS_search_ep60_20261119/评测记录.md) |
| | ↳ half-weight ep60 | 56.95 (−0.56) | 待核验 | [归档结果](汇报/结果/SS_half_ep60_20261123)（11.23 核验 RGBT234 为 89/234） |
| | **实验 1：Patch-to-CLS（`w=0.1`）** | **57.65** (+0.14) | 63.48 (−0.25) | [全量结果说明](汇报/结果/SS_cls_ep60_20261217/结果说明.md)（LasHeR 三项均超基线） |
| | 实验 2：Patch-to-CLS（`w=5.0`） | 56.79 (−0.73) | 63.54 (−0.19) | [归档 JSON](汇报/结果/SS_cls_w5_ep60_20261220) · [96 帧热图诊断](汇报/结果/SS_cls_热图诊断_20261220) |
| | **实验 3：Prototype-KL（`rgbt_ss_proto`）** | 运行中 | 运行中 | 60 轮正式训练中（2026-12-21 14:05 核验至 ep2，GPU 6） |
| **探索支线** | 寄存器 ep60（`w=0`） | 56.28 (−1.23) | 63.56 (−0.17) | [全量结果分析](汇报/结果/Register_ep60_20261125/全量结果分析.md) |
| | 寄存器 + RG ep60（`w=1`） | 55.82 (−1.69) | 63.88 (+0.15) | 同权重预设指导系数 |
| | 频域融合（无 SS） | — | — | 仅局部回放诊断，尚无全量结果 |

> [!IMPORTANT]
> **三层证据边界：** 训练/验证 IoU 仅反映采样批次表现；单帧回放与热图用于机理诊断；完整测试集 SR/MSR 才用于评估跟踪性能。SS 损失下降或任务启动成功不等于精度提升。

---

## 2. 主线方法：跨模态空间自相似（SS）演进

### 2.1 基线架构与初版 Pairwise SS

SEATrack 将 RGB 与热红外分别切分为 64 个模板 token（128×128）+ 256 个搜索 token（256×256），经 12 层 ViT（冻结主干，PEFT 仅微调 `lora/moe/scaling`）做 AMG-LoRA 注意力引导与 HMoE 交互，末层相加后送入 CENTER 预测头。本项目各方向为独立探索，非默认同时开启的一套模型。

- **初版 Pairwise SS（10.18）：** 在 block `3, 5, 7, 9, 11` 输入处，计算区域内所有 token 两两余弦相似度矩阵 $S = U U^\top$，最小化两模态矩阵的 MSE（`SS_WEIGHT=0.1`，模板/搜索各 `0.5`，有效系数 `0.05`）。不引入额外参数，推理阶段不计算损失，但训练后权重仍受 SS 影响——关闭 SS 开关不能将一份 SS 权重变回独立基线。
- **结果与问题：** RGBT234 提升至 `64.67%`，但 LasHeR 下降至 `56.71%`（−0.80 pp）。后续消融（template-only、target-aware、half-weight、search-only）均未能让 LasHeR 超过基线。

<details>
<summary>展开查看：SS 消融诊断细节与早期跨模态复现记录</summary>

- **搜索区域交叉回放（[实验记录](汇报/结果/搜索区域对照/实验记录.md)）：** 在 5 个失败案例中固定模板、交换上一帧预测框，确认搜索区域漂移可解释部分退化（单步回放，非闭环恢复率）。
- **训练动态与梯度诊断（[读图说明](汇报/结果/SS_search_训练动态_20261118/Python版/读图说明.md) · [梯度数据](汇报/结果/SS_优化动态_20261121)）：** SS 持续下降但验证 IoU 约第 25 轮趋平；ep60 的 48 批局部诊断中，加权 SS/跟踪梯度范数比中位数仅 `0.04257%`，梯度余弦中位数 `0.01155`（20/48 批为负）。
- **协议与预算差异：** 旧 A/B 每轮 937 次更新，search-only 及之后实验每轮 1875 次更新；Python 评测尚未与官方 MATLAB 交叉验证。
- **历史跨模态复现（基线 → 初版 SS）：** VisEvent SR `60.26 → 59.63`、DepthTrack F `63.23 → 60.97`、VOT22RGBD EAO `0.73760 → 0.72659`（见 [实验日志](seatrack/实验日志.md) · [复现日志](seatrack/复现日志.md)）。
- 详细实现与配置见 [SS 实现说明](SEATrack-main/README_SS.md) 与 [SS 消融说明](SEATrack-main/README_SS_ABLATION.md)。

</details>

---

### 2.2 实验 1 & 2：Patch-to-CLS SS 与退化诊断

**核心思路：** 针对全量 Pairwise SS 强行对齐大量“背景—背景”关系引入噪声的问题，在双模态尾部各拼 1 个可学习 `ss_cls_token`（新增 `768` 参数），用一维 patch-to-CLS 余弦相似度向量的 MSE 替代两两矩阵，将单层复杂度从 $O(N^2)$ 降至 $O(N)$。

| 方案（同协议 Python 全量评测） | LasHeR PR | LasHeR NPR | LasHeR SR | RGBT234 MPR | RGBT234 MSR |
|---|---:|---:|---:|---:|---:|
| 同协议基线 | 71.57 | 67.83 | 57.51 | 86.14 | 63.73 |
| 实验 1（`w=0.1`，2026-12-17 核验） | **71.88** (+0.30) | **68.10** (+0.27) | **57.65** (+0.14) | 86.38 (+0.23) | 63.48 (−0.25) |
| 实验 2（`w=5.0`，2026-12-20 核验） | 70.84 (−0.74) | 67.07 (−0.76) | 56.79 (−0.73) | **86.53** (+0.39) | 63.54 (−0.19) |

- **结论与诊断：** 实验 1 在 LasHeR 三项指标全超基线，但 `Loss/ss_weighted` 仅占总损失 `0.028%`；实验 2 放大权重 50 倍后 LasHeR SR 反降 `−0.73 pp`。后续 96 帧热图与 Point-in-Box（PiB）诊断定位出三大失效根因：**① 无锚点 `[CLS]` + MSE 诱发方差塌缩与背景反转**（L11 PiB 暴跌至 `4.17% / 5.21%`）；**② 层级分化**（L5/L7/L9 为前景聚焦黄金层，L11 与回归头冲突）；**③ 第 0 层插入额外 token 扰动冻结主干冷启动**。

> 完整原理、逐层 96 帧诊断数据与三大根因详解见专题文档：**[实验 1 & 2 详细说明（README_SS_CLS.md）](SEATrack-main/README_SS_CLS.md)**。

---

### 2.3 实验 3（训练中）：Prototype-KL SS

**核心思路：** 直接回应实验 2 的三大根因，实现 **零新增参数、零推理开销** 的跨模态对齐：
1. **模板中心 `4×4` 前景原型**：利用 `TEMPLATE_FACTOR = 2.0` 的几何先验，直接对 `8×8` 模板中心 `4×4` 区域取均值归一化作为各模态目标原型，取消可学习 `[CLS]`、不改序列长度。
2. **温度 Softmax（$\tau = 0.1$）+ 对称 KL 散度**：对齐搜索区 256 个 patch 到原型的空间概率分布，聚焦高响应前景峰值，克服 MSE 的常数塌缩与背景淹没。
3. **仅约束黄金层 `[5, 7, 9]` 的搜索区**（`TEMPLATE_WEIGHT=0, SEARCH_WEIGHT=1.0, SS_WEIGHT=0.1`）。

- **当前状态（2026-12-21 14:05 核验）：** 11/11 单元测试与 2 轮 GPU 短测（峰值 `2397.91 MiB`，`Loss/ss_weighted` 占 `1.04%`）通过；60 轮正式训练于 GPU 6 运行中（`tmux ss_proto_20261220`，ep2 `250/15000`，冷启动 `IoU = 0.66672` 高于实验 1 的 `0.6327`），全量评测待 60 轮完成后进行。

> 完整公式推导、与实验 2 根因对照及实时验证记录见专题文档：**[实验 3 详细说明（README_SS_PROTO.md）](SEATrack-main/README_SS_PROTO.md)**。

---

## 3. 其他探索支线

### 3.1 寄存器 token 与 Register Guidance

在无 SS、无频域基线上，于 block 9 输入处插入 4 个可学习寄存器（新增 3,072 参数，最终 LayerNorm 前移除）；推理时支持同权重有/无寄存器特征外推 $F_{\text{RG}} = F_{\text{reg}} + w (F_{\text{reg}} - F_{\text{no\_reg}})$（同权重的无寄存器前向不是独立训练基线）。

| 方案（2026-11-26 09:59 核验） | LasHeR PR | LasHeR NPR | LasHeR SR | RGBT234 MPR | RGBT234 MSR |
|---|---:|---:|---:|---:|---:|
| 历史基线 | 71.57 | 67.83 | 57.51 | 86.14 | 63.73 |
| 寄存器（`w=0`） | 70.28 | 66.36 | 56.28 (−1.23) | 86.55 | 63.56 (−0.17) |
| 寄存器 + RG（预设 `w=1`） | 69.72 | 65.88 | 55.82 (−1.69) | 87.06 | 63.88 (+0.15) |

- **结论：** 未获得跨数据集一致收益，且末轮验证寄存器平均范数（`279.32`）低于 patch（`487.20`），不支持“高范数离群吸收”解释。详见 [寄存器实现说明](SEATrack-main/README_REGISTER_GUIDANCE.md) · [部署说明](server_setup/register_20261123/README.md) · [全量结果分析](汇报/结果/Register_ep60_20261125/全量结果分析.md)。

### 3.2 频域融合

在末层归一化后的搜索特征上做 2D FFT（径向截止频率 `0.25`），分离低/高频复数频谱并混合逆变换，提供原始相加、等权、RGB 低+IR 高、IR 低+RGB 高四组无 SS 对照（零新增参数）。

- **已有证据与边界：** 仅在冻结初版 SS 上完成局部诊断——8 片段 88 帧频段互换可救回失败帧（`whitesuvturn` IoU `0 → 0.8111`）但损伤稳定片段（`0.8016 → 0.7713`）；可学习决策图融合在 384/128 帧上验证交叉熵 `2.72052 → 2.69162`。尚无无 SS 全量评测结论。详见 [频域模块说明](SEATrack-main/README_FREQUENCY_FUSION.md) · [历史观察](汇报/结果/RGBT频段互换观察/实验记录.md)。

---

## 4. 仓库结构与配置速查

```text
thesis/
├── README.md / PROJECT_GUIDE.md     项目总览 / 专题资料索引
├── 项目交接.md / AGENTS.md           实时任务与核验快照 / 协作约定
├── 师兄想法.md / diary.md            原始研究思路 / 逐日实验记录
├── SEATrack-main/                   模型、训练、评测代码与各方向 YAML 配置
├── server_setup/                    服务器独立部署、诊断与监控脚本
├── 论文/                            参考论文及中文翻译（含 LAST-ViT）
└── 汇报/                            原始评测结果（结果/）、项目梳理与 PPT
```

<details>
<summary>展开查看：核心代码入口与实验配置清单</summary>

**核心代码（相对 `SEATrack-main/`）：**

| 文件 | 作用 |
|---|---|
| [lib/models/layers/semantic_alignment.py](SEATrack-main/lib/models/layers/semantic_alignment.py) | `pairwise` / `cls` / `prototype` 三种 SS 对齐损失 |
| [lib/models/seatrack/vit_ci.py](SEATrack-main/lib/models/seatrack/vit_ci.py) | 双模态 ViT、SS 特征提取、`ss_cls_token`、寄存器与频域融合 |
| [lib/models/seatrack/seatrack.py](SEATrack-main/lib/models/seatrack/seatrack.py) | 骨干与 CENTER 预测头组装 |
| [lib/train/actors/seatrack.py](SEATrack-main/lib/train/actors/seatrack.py) | 跟踪损失、SS 加权与分项日志 |
| [lib/train/base_functions.py](SEATrack-main/lib/train/base_functions.py) | 数据加载、PEFT 参数白名单与优化器 |
| [lib/test/parameter/seatrack.py](SEATrack-main/lib/test/parameter/seatrack.py) | 配置、checkpoint 严格加载与评测映射 |

**主要 YAML 配置（[SEATrack-main/experiments/seatrack](SEATrack-main/experiments/seatrack)）：**

| 配置名 | 用途 |
|---|---|
| `rgbt` / `rgbd` / `rgbe` | 原基线与历史多模态复现 |
| `rgbt_ss` / `rgbt_ss_search` / `rgbt_ss_search_l3..l11` | 初版 Pairwise SS 与搜索区多层/单层消融 |
| `rgbt_ss_cls` | 实验 1/2：Patch-to-CLS SS（`MODE=cls`） |
| `rgbt_ss_proto` | 实验 3：Prototype-KL SS（`MODE=prototype`，层 `[5,7,9]`） |
| `rgbt_register` / `rgbt_register_guidance` | 寄存器训练（`w=0`）与同权重 RG（`w=1`）评测 |
| `rgbt_freq_baseline` / `equal` / `rgb_low` / `ir_low` | 无 SS 频域融合四组对照 |

</details>

---

## 5. 环境、运行与核验约定

- **服务器环境：** Python `/nas/liziyan103/anaconda3/envs/seatrack/bin/python`，项目根 `/nas/liziyan103/seatrack`（本机通过 `nwpu-ssh` / `nwpu-server` 连接，校外需 `nwpu-vpn` 登录）；每次训练在独立 `training_runs/<实验>/code` 快照中运行，本地修改不会自动同步到运行中任务。当前 tmux/PID 见 [项目交接](项目交接.md)。
- **路径与权重配置：** 训练/测试数据路径分别配置于 `lib/train/admin/local.py` 与 `lib/test/evaluation/local.py`（划分见 [data_specs](SEATrack-main/lib/train/data_specs/README.md)）；`rgbt_ss_cls`、频域及寄存器评测通过 `SEATRACK_CHECKPOINT` 严格加载指定权重，并核对旧评测脚本路径与 LoRA 合并状态。
- **核验原则：** 共享 GPU 启动前先查占用，不重复启动已有任务；评测完成须同时核对最终权重、轨迹文件、序列/帧数与指标 JSON。文档与日志冲突时，以真实日志和原始结果为准。
- **监控脚本本地测试：**
  ```bash
  python3 -m unittest discover -s server_setup/tests -p test_training_monitor.py
  ```

---

<sub>文档最后更新：2026-12-21（结构重组，补入实验 1/2 全量结果、96 帧热图诊断及实验 3 `rgbt_ss_proto` 设计与当日 14:05 现场核验状态）。</sub>
