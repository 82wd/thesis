# 频段融合实验：SEATrack（无 SS）

> 对应 [师兄想法](../师兄想法.md) 的第二个方向：在关闭 SS（`MODEL.SS.ENABLED = False`、`TRAIN.SS_WEIGHT = 0`）的独立设置下，先验证**非学习、即插即用**的末层搜索特征二维频段融合，再回答“为什么需要分频段”。原有 SS 实现与配置均保留，便于后续追溯或组合。

**相关文档：**
[动机与协议草案](../汇报/项目梳理/频段融合_动机与论据_PPT内容草案_20261208.md) · [独立诊断实验入口](../server_setup/frequency_diagnosis_20261209/README.md) · [历史频段互换记录](../汇报/结果/RGBT频段互换观察/实验记录.md) · [项目交接](../项目交接.md#频域融合)

> [!NOTE]
> 本文档分为两部分：**§1–§2、§4–§5** 为模型内频段融合模块与四组固定配置的实现说明（2026-11-16 完成代码与本地单测）；**§3** 为 2026-12-09 制定的三步诊断实验路线。实时运行状态以服务器日志和 [项目交接](../项目交接.md#频域融合) 为准，不以提交或实现视作完成。

---

## 1. 融合位置与计算机制

### 插入位置与公式
- **作用位置：** `lib/models/seatrack/vit_ci.py` 中两路最后一层归一化、恢复空间顺序后的 **search tokens**，替换原 `x_rgb + x_dte`。模板不直接参与融合；两条分支已经过 backbone 跨模态交互，不代表完全独立的原始模态特征。
- **二维复数 FFT 融合（`lib/models/layers/frequency_fusion.py`）：** 将 `[B, H*W, C]` 还原为 `[B, C, H, W]`，在 FP32 下逐通道做二维实数 FFT（结果转回输入 dtype）。以径向频率 $\sqrt{f_x^2 + f_y^2} \le \text{cutoff}$（单位：每 token 网格周期数，默认 `0.25`）划分低频，补集为高频，**保留完整复数谱（幅值与相位）**：
  ```text
  A = FFT2(F_rgb),  B = FFT2(F_ir)
  w = low_rgb_weight（低频）或 high_rgb_weight（高频）
  F_fused = gain × IFFT2(w × A + (1 - w) × B)
  ```

### 实现边界与约束
| 维度 | 当前约束 |
|---|---|
| 输出与预测头 | 输出形状、预测头、Hann 窗与框解码均不变；空间尺寸由搜索图与 patch stride 动态推导，不写死 `16×16` |
| 序列前提 | 仅允许直接 token 布局、无 CLS、CE 保留率为 `1`，避免对缺失空间位置作频谱解释 |
| 参数与梯度 | **零可学习参数**，不增加 checkpoint 的 `state_dict` 键；梯度仍可经 FFT 回传至已有可训练参数 |
| 未实现项 | 当前模块**未实现**可学习频段权重或决策图融合 |

---

## 2. 四组模型对照配置

位于 `experiments/seatrack/`，均复制原 `rgbt.yaml` 训练设置并关闭 SS：

| 配置名 | 融合方式 | RGB 低/高频权重 | `gain` | 说明 |
|---|---|---:|---:|---|
| `rgbt_freq_baseline` | 关闭频段模块，原始相加 | — | — | 基线对照 |
| `rgbt_freq_equal` | 等权对照 | `0.5 / 0.5` | `2` | 走直连两路相加，与 `baseline` 逐元素一致 |
| `rgbt_freq_rgb_low` | RGB 低频 + 红外高频 | `1.0 / 0.0` | `2` | 频段互换组 A |
| `rgbt_freq_ir_low` | 红外低频 + RGB 高频 | `0.0 / 1.0` | `2` | 频段互换组 B |

> [!WARNING]
> **幅值与振铃边界：** 默认 `gain = 2` 用于对齐原“相加”而非“平均”的系数约定，但**不保证硬频段选择后的 RMS 与原相加一致**，因此结果同时包含频段选择与幅值变化。一般频域路径存在浮点舍入误差，硬截止也可能引入振铃。可复制配置设 `gain = 1` 做幅值敏感性对照，但不得只报有利设置或用测试集挑选 `cutoff / gain`。

---

## 3. 诊断实验路线（2026-12-09 三步协议）

当前优先回答“为什么需要分频段”，不以学习权重为前提：相加算子在各频率采用相同系数，不代表两模态有效信息始终等量；历史固定搜索区干预仅支持局部定位受影响，尚未证明频段噪声机制或全量收益。

| 阶段 | 实验内容 | 条件规模 | 实现位置与状态 |
|---|---|---|---|
| **Step 1：四分量衰减诊断** | 固定无 SS 权重与搜索裁剪，缓存末层特征，分别将 RGB 低/高、TIR 低/高衰减为 `1 / 0.75 / 0.5 / 0` | 13 条件 | 独立脚本实现（因两路互补权重无法表达四分量独立衰减，不改模型模块） |
| **Step 2：统一 vs 分频段加权对照** | 固定 `gain = 2`，低/高频 RGB 比例各取 `{0, 0.25, 0.5, 0.75, 1}`（含 5 组对角线统一加权） | 25 组 | 已实现于 [frequency_diagnosis_20261209](../server_setup/frequency_diagnosis_20261209/README.md)，服务器已提交 smoke→formal 接续 |
| **Step 3：固定方案闭环验证** | 在开发集分别选定统一/分频段方案并冻结参数，再在独立序列上做闭环评测 | 独立验证集 | 待执行；局部与闭环结果须分别报告 |

<details>
<summary>展开查看：诊断协议细则</summary>

- **记录指标：** 同时保存乘 Hann 窗前后响应、`size / offset` 与最终 IoU；直接版本与 RMS 匹配版本成对报告。
- **固定规则：** GT 掩膜、微小目标 fallback 与背景排除区按协议固定；采用序列级划分与汇总，严禁在验证集重选最优。
- **敏感性与候选：** 主截止频率 `cutoff = 0.25`，`0.15 / 0.35` 仅作开发集敏感性检查；平滑掩膜与振铃检查属后续候选，不是已实现或已证实机制。

</details>

---

## 4. 运行指南

### 4.1 固定无 SS 基线权重评测（优先）

> [!IMPORTANT]
> 关闭 SS **不能**撤销 checkpoint 中已学到的 SS 影响。四组评测必须加载同一份确认未加 SS 的 RGB-T 权重，并记录其 **SHA-256、epoch、配置与数据名单**（代码只检查路径存在，不会自动判定权重是否经 SS 训练）。

- `lib/test/parameter/seatrack.py` 已支持上述 4 个配置名：通过环境变量 `SEATRACK_CHECKPOINT` 显式读取权重（缺失即报错），任务保持 `rgbt` 并沿用 LoRA 加载约定；每次读取使用独立配置副本，避免同进程跨配置污染。
- 运行前先配置 `lib/test/evaluation/local.py` 的项目路径，并检查 `RGBT_workspace/test_rgbt_mgpus.py` 的数据集路径。从 `SEATrack-main` 执行：

```bash
export SEATRACK_CHECKPOINT=/absolute/path/to/non_ss/SEATrack_ep0060.pth.tar
CUDA_VISIBLE_DEVICES=0 python RGBT_workspace/test_rgbt_mgpus.py \
  --script_name seatrack --yaml_name rgbt_freq_baseline \
  --dataset_name LasHeR --mode sequential --num_gpus 1 \
  --variants freq_baseline
```

- **注意事项：**
  1. 依次替换 `--yaml_name` 与 `--variants` 跑完四组；**每组必须使用独立 `--variants` 目录**（原评测器会跳过同名已有轨迹）。
  2. 上述命令仅生成轨迹，最终指标需用同一评测脚本计分；须先核对 `baseline` 与 `equal` 完整轨迹一致，再解释频段选择组结果。
  3. 不要直接运行默认 `train.sh`（仍为上游多任务入口）。

### 4.2 可选：重新训练

建议先完成 §4.1 固定权重试验。若后续重训，原版与频段组必须严格对齐初始化权重、seed、有效 batch size、采样量与更新次数，**不可与训练预算不同的历史 SS 实验直接比较**。运行前配置训练数据路径和 OSTrack 初始化文件，并使用全新输出目录（训练器会自动从已有目录恢复 checkpoint）：

```bash
CUDA_VISIBLE_DEVICES=0 LOCAL_RANK=-1 python lib/train/run_training.py \
  --script seatrack --config rgbt_freq_rgb_low \
  --save_dir ./output/freq_rgb_low_seed0 --seed 0
```

> 无参数频段模块本身不参与优化器更新，仅训练现有白名单参数；代码保留 SS 开关能力，但这四组配置均不启用。

---

## 5. 单元测试与验证记录

```bash
python -m unittest discover -s tests -v
```

- **覆盖范围（`tests/test_frequency_fusion.py`）：** 等权与原始相加精确一致、常数/棋盘信号频段选择、奇数非方形网格与完整复数 FFT 参考值一致、梯度有限且非零、AMP dtype、参数校验、骨干 checkpoint 严格加载、关闭 SS 及评测配置隔离。
- **已核验结果（2026-11-16）：** 本地隔离环境（Python 3.9 / PyTorch 2.8.0 / CPU）运行全部测试 **15 项通过**（6 项频段融合 + 9 项原有 SS）；语法、Git 差异空白与链接检查通过。
- **未覆盖边界：** 骨干兼容检查基于测试构建的同结构 `state_dict`，未加载服务器真实基线权重；当时尚未执行 CUDA 试跑、真实轨迹一致性检查或完整 benchmark 评测。单元测试通过不代表跟踪精度提升。
