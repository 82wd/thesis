# 实验 3：模板前景原型 + 对称 KL 分布对齐（Prototype-KL SS）

> 本说明对应 `MODEL.SS.MODE = 'prototype'` 方向。它直接针对 [实验 1 & 2 退化诊断](README_SS_CLS.md#4-实验-2-为什么失败96-帧热图与-pib-诊断深度拆解) 暴露的三大根因进行结构性重构，实现 **零新增参数、零推理开销、显式前景锚定** 的跨模态空间分布对齐。

**相关文件：**
[配置文件 rgbt_ss_proto.yaml](experiments/seatrack/rgbt_ss_proto.yaml) · [核心损失 semantic_alignment.py](lib/models/layers/semantic_alignment.py) · [训练启动脚本 train_ss_proto.py](../server_setup/ss_proto_20261220/train_ss_proto.py) · [项目交接](../项目交接.md) · [项目总览](../README.md)

---

## 1. 设计动机：一一回应实验 2 的三大失效根因

实验 2（`Patch-to-CLS, w=5.0`）的 96 帧热图诊断证明，单纯调大权重无法解决跨模态对齐退化，必须先从方法结构上做 refine：

| 实验 2 诊断出的根因 | 实验 3 的针对性改进 | 预期效果 |
|---|---|---|
| **① 无锚点 `[CLS]` 容易走捷径、跑去对齐背景** | 取消可学习 `[CLS]`，直接取 **模板中心 `4×4` 均值** 作为模态专属目标前景原型 | 锚点被几何先验锁死在目标主体上，无需额外标注，不可能漂移到背景 |
| **② MSE 对全图均匀加权，诱发方差腰斩与惰性塌缩** | 改用 **温度缩放 Softmax（$\tau=0.1$）+ 对称 KL 散度** 对齐空间响应概率分布 | Softmax 平移不变、温度锐化将梯度集中在高响应前景峰值，抑制大面积背景噪声 |
| **③ L11 与预测头冲突；第 0 层插 token 扰动冻结主干** | **不插任何额外 token**，仅在诊断出的黄金层 **`[5, 7, 9]`** 的搜索区施加约束 | 零新增参数、零推理开销、不破坏预训练 OSTrack 序列分布与末层回归自由度 |

---

## 2. 核心方法与数学公式

### 2.1 模板中心 `4×4` 目标前景原型（零参数、无需标注）
- SEATrack 模板裁剪比例为 `TEMPLATE_FACTOR = 2.0`（模板边长为目标框边长的 2 倍），经 patch embedding 后得到 $8 \times 8 = 64$ 个模板 token。
- 因此，$8 \times 8$ 网格的正中心 $4 \times 4$ 区域（行列索引 `2:6, 2:6`，共 16 个 token）在几何上天然对应目标主体前景。
- 在每个约束层输入处，对 RGB 与热红外各自的模板中心 $4 \times 4$ 特征取空间均值并 L2 归一化，得到两个模态各自的前景原型 $p^{\text{RGB}}, p^{\text{TIR}} \in \mathbb{R}^{B \times 768}$：
  $$p^m = \text{Normalize}\!\left(\frac{1}{16}\sum_{(r,c)\in[2,5]^2} t_{r,c}^m\right), \quad m \in \{\text{RGB}, \text{TIR}\}$$
- **不引入可学习参数，不改变序列长度（保持 320 token）**，推理阶段完全跳过损失计算，**零额外推理延迟**。

### 2.2 温度缩放 Softmax + 对称 KL 散度（抗塌缩、聚焦前景峰值）
- 在搜索区（256 个 patch）内，计算每个搜索 patch $f_i^m$ 与本模态前景原型 $p^m$ 的余弦相似度：
  $$s_i^m = \cos(f_i^m,\ p^m), \quad i = 1, \dots, 256$$
- 经温度系数 $\tau = 0.1$（`MODEL.SS.TEMPERATURE`）缩放后做 Softmax，得到该模态在搜索区上的空间目标响应分布：
  $$P^m = \text{softmax}(s^m / \tau) \in \Delta^{255}$$
- 用两模态概率分布的对称 KL 散度作为单层对齐损失：
  $$\mathcal{L}_{\text{proto}}^{(l)} = \frac{1}{2}\Big(\text{KL}(P^{\text{RGB}} \| P^{\text{TIR}}) + \text{KL}(P^{\text{TIR}} \| P^{\text{RGB}})\Big)$$

**为什么比 MSE 更合理？**
1. **抗常数塌缩与背景稀释**：Softmax 具有平移不变性（所有 patch 同加一个常数不改变分布）；配合 $\tau = 0.1$ 锐化后，低响应的大片背景在概率分布中接近 0，反向传播梯度主要集中在前景高响应候选峰值附近。
2. **保留跨模态特征互补性**：相似度先在 RGB、TIR 各自特征空间内部计算，再对齐一维空间响应分布，不强迫两模态特征向量在数值上重合（对正交变换不变）。
3. **梯度量级健康**：无需人为把权重拉大到 `5.0`，在默认 `SS_WEIGHT = 0.1` 下，加权 SS 损失自然落在总损失的 `~0.8%–1.1%` 区间（实验 1 为 `0.028%`）。

### 2.3 黄金层与区域选择
- **作用层**：依据 96 帧热图诊断结果，移除语义较弱的 L3 与易发生背景反转的 L11，仅在前景聚焦度最高的 **`LAYERS = [5, 7, 9]`** 施加约束。
- **区域权重**：模板已被用来提取前景原型，不再对模板区重复加 SS；配置 `TEMPLATE_WEIGHT = 0.0`、`SEARCH_WEIGHT = 1.0`、`SS_WEIGHT = 0.1`、`TEMPERATURE = 0.1`。

---

## 3. 代码改动与前置验证

### 代码清单（已合并至 `main` `a32bddd`）
- `lib/config/seatrack/config.py`：新增 `MODEL.SS.TEMPERATURE = 0.1`。
- `lib/models/layers/semantic_alignment.py`：新增 `template_center_prototype` 与 `prototype_kl`，支持 `mode='prototype'`。
- `lib/models/seatrack/vit_ci.py`：`prototype` 模式走常规 320-token 前向，不拼接额外 token。
- `experiments/seatrack/rgbt_ss_proto.yaml`：实验 3 独立配置文件。
- `tests/test_semantic_alignment.py`：新增原型提取、对称 KL、温度缩放、零新增参数及梯度回传单元测试。
- `server_setup/ss_proto_20261220/train_ss_proto.py`：服务器独立短测与正式训练入口。

### 验证结果（均已通过）
- **单元测试**：服务器 `seatrack` 环境运行 `test_semantic_alignment.py` **11/11 全部通过**；确认可训练参数总数为 `636,324`（相对基线新增 **0** 参数）。
- **2 轮 GPU 短测**：64 训练 / 16 验证样本通过，峰值显存 `2397.91 MiB`（低于实验 1 的 `2555.09 MiB`），`Loss/ss_weighted = 0.01511`（占总损失约 `1.04%`）。

---

## 4. 正式训练进度（2026-12-21 14:05 北京时间核验，运行中）

- **服务器目录**：`/nas/liziyan103/seatrack/training_runs/20261220_ss_proto`
- **运行状态**：GPU 6、`tmux` `ss_proto_20261220`、PID `2071532`（60 轮正式训练，每轮 60,000 样本、1,875 次更新）。
- **最近一次核验快照（2026-12-21 14:05）**：
  - 进度：第 **2/60 轮**，`250 / 15000` microbatch（第 1 轮因共享 `/nas` IO 拥堵耗时 `12:45:06`，当前 `DataTime = 16.433s`、`ForwardTime = 0.603s`，已配置 `timeout=1800`，进程正常推进，勿重启）。
  - 训练指标：`Loss/total = 1.28466`、`IoU = 0.71889`、`Loss/ss = 0.10756`（L5 / L7 / L9 分别为 `0.1234 / 0.1053 / 0.0939`）、`Loss/ss_weighted = 0.01076`（占总损失 `0.84%`）。
  - 冷启动对比：第 1 轮第 50 批 `IoU = 0.66672`，明显高于第 0 层插入 `[CLS]` 的实验 1（`0.6327`），验证了“不插额外 token 避免冷启动扰动”的预期。
- **下一步**：待 60 轮训练完成后，按同协议执行 LasHeR（245 序列）与 RGBT234（234 序列）全量评测，并与基线及实验 1/2 对比。
