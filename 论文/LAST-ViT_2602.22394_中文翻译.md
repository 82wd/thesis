# 视觉 Transformer 需要的不仅仅是寄存器（Vision Transformers Need More Than Registers）

**作者：** Cheng Shi¹，Yizhou Yu¹†，Sibei Yang²†  
¹ 香港大学计算与数据科学学院（School of Computing and Data Science, The University of Hong Kong）  
² 中山大学（Sun Yat-sen University）  
† 通讯作者  
邮箱：`shicheng2025@connect.hku.hk`, `yizhouy@acm.org`, `yangsb3@mail.sysu.edu.cn`  
项目代码：<https://github.com/ChengShiest/LAST-ViT>  
arXiv 编号：`arXiv:2602.22394v2 [cs.CV]`（2026 年 4 月 14 日）

---

> **图 1（Figure 1）：** LazyStrike 提供了一个统一的框架，用于分析并缓解不同监督范式下视觉 Transformer（ViT）中的多种伪影（artifacts）。图中展示了全监督（中）与自监督（右）设置下的 **Patch Score**（定义为 CLS–patch 相似度），以及全监督设置下特征的主成分分析（PCA）投影可视化（左）。对比对象包括输入图像、ConvNet [1, 11]、标准 Transformer [1, 7] 以及加入 LazyStrike 后的 Transformer（Ours）。

---

## 摘要（Abstract）

在大规模数据上预训练的视觉 Transformer（Vision Transformers, ViTs）能够为多种下游任务提供通用表征。然而，人们在不同监督范式与下游任务中普遍观察到 ViT 存在各类伪影（artifacts）。通过对 ViT 伪影的系统性分析，我们发现其底层机制尚未得到充分阐明。本文通过系统性研究得出结论：这些伪影源于一种**“惰性聚合”（lazy aggregation）行为**——在全局注意力（global attention）与粗粒度语义监督（coarse-grained semantic supervision）的共同驱动下，ViT 将语义无关的背景 patch 当作捷径来表达全局语义。我们的解决方案选择性地将 patch 特征整合进 CLS token，从而削弱以背景为主导的捷径影响，并在标签监督、文本监督与自监督三种范式下的 **12 个基准测试**上实现了一致的性能提升。我们希望这项工作能为理解 ViT 的内部行为提供新的视角。

---

## 1. 引言（Introduction）

视觉 Transformer（ViTs）[7] 已成为图像识别领域的事实标准 [6, 13, 22–24, 40]。更重要的是，凭借其在数据与模型规模上的可扩展性，ViT 作为在大规模数据上预训练的冻结基础模型（frozen foundation model），被广泛用作各类具体视觉任务的通用特征提取器 [4, 9, 12, 33, 45]，将图像映射为特征表征。更广义地说，这种通用 ViT 特征提取器在预训练阶段可以适配不同的监督方式，不同方法呈现出适合不同下游任务的特性：具体而言，监督方法——例如使用全监督分类标签，或使用文本监督的图文对（如 CLIP [27]）训练 ViT——能够产生用于开放词汇（open-vocabulary）任务的稠密特征，并可作为大型视觉语言模型（LVLMs）[20] 的视觉编码器；另一方面，自监督方法 [1, 2, 25]（尤其是仅在图像上训练的 DINO [1]）展现出目标与部件发现（object and part discovery）的潜力，使其适用于无监督分割任务 [31]。

然而，近期研究揭示，当 ViT 被应用于需要稠密特征（dense features）的下游任务时，会出现令人困惑的稠密特征伪影。例如，DINO [43] 指出标签监督 ViT 存在“注意力缺陷”（attention deficit）[26]；CLIPSelf [37] 观察到文本监督 ViT 在开放词汇任务中无法生成与文本提示精确对齐的稠密图像特征；同时，Register [5] 揭示自监督 ViT 会在注意力图中产生伪影（通常被称为高范数 token，high-norm tokens），对目标定位任务 [31] 产生负面影响。这些现象表明 ViT 存在一个共同的底层问题，只是在不同监督范式下呈现出不同表现形式 [1, 14, 34]。在初步探索中，我们发现没有任何单一现有方法 [5, 36, 44] 能全面解决这些现象。这表明尽管 ViT 已被研究了大约五年 [7]，我们对它的理解仍然不够完整。既然诸多问题可能源于同一套共享机制，一个统一的解决方案便十分值得追求。本文展开了一项**第一性原理（first-principles）研究**——从头开始系统性地定义、分析并解决 ViT 中观察到的各类伪影。

为了在不同范式下为这些现象建立统一定义，我们引入了 **Patch Score（图块得分）**——即每个 patch 特征与编码图像全局语义的 CLS token 之间的相似度——从而独立于训练范式地评估局部语义与全局表征之间的一致性。Patch Score 背后的直觉是：对于不同监督下的 ViT，训练目标都是将 CLS 特征与监督信号（如类别标签或文本）对齐；稠密特征中的任何不对齐都会导致非前景区域出现异常偏高的 Patch Score（见图 1）。为了定量评估 Patch Score 中的伪影，我们提出了 **Point-in-Box（PiB）指标**，用于衡量得分最高的 patch 是否落在标注的前景目标框内。如图 1 和表 1 所示，我们发现在不同监督设置下，与卷积网络（ConvNets）[11] 相比，ViT 会给背景 patch 分配更高的 Patch Score，且 PiB 显著更低（详细实验设置见第 4.1 节）。为简洁起见，除非另有说明，后文中“伪影（artifacts）”一词特指错误获得高 Patch Score 的语义无关背景 token。

| 方法（Method） | 是否存在高范数（High Norm） | Point-in-Box (PiB) ↑ |
|---|:---:|---:|
| ResNet [11] | ✗ | 68.4 |
| ViT [7] | ✓ | 42.7 |
| +Register [5] | ✗ | 41.5 |
| DINO-ResNet [1] | ✗ | 71.1 |
| DINO-ViT [1] | ✗ | 45.3 |
| OpenCLIP-ResNet [27] | ✗ | 53.9 |
| OpenCLIP-ViT [27] | ✓ | 39.8 |
| +Register [5] | ✗ | 37.6 |

> **表 1（Table 1）：** 不同监督方法下的 Point-in-Box（PiB）得分。我们发现 Register 确实减少了高范数 token，但高范数并非伪影的根本原因（加入 Register 后 PiB 甚至略有下降）。

基于 Patch Score 与 PiB，我们对 ViT 的行为进行了深入分析，并提出以下假设以更好地解释这些伪影：

- **自然图像中固有地包含大量与主要目标无关的背景 patch。** 当仅有图像级监督时，模型缺乏空间引导，因此倾向于通过背景证据来编码全局语义（即**惰性聚合，lazy aggregation**）。实验表明，在预训练 ViT 中移除得分最高的 50% patch 对 ImageNet 分类准确率几乎没有影响（见图 2），印证了这种依赖。
- **全局依赖机制使 ViT 能够利用这些多余的背景 patch 作为捷径来表达全局语义。** 在缺乏 patch 级标注的情况下，ViT 可能在训练初期就通过将少量前景语义扩散到背景中来采取惰性聚合策略（见图 3）。我们通过实验验证，减弱全局依赖确实可以缓解伪影现象（见表 2）。

基于这一解释，我们进一步通过一个直接的解决方案来验证假设并消除这些伪影：通过在预训练期间调节背景 patch 的影响，鼓励 ViT 聚焦于前景语义。具体而言，模型学习估计每个 token 的贡献（第 5.1 节），并选择性地将富含信息的 patch 特征整合到 CLS token 中以增强前景表征。如图 5 所示，当适当提高筛选比例时，ViT 会自动将注意力转移到前景目标，使高分 patch 与前景对齐。一旦惰性聚合得到缓解，我们的方法——命名为 **LaSt-ViT（LazyStrike ViT）**——在所有监督类型下都消除了 Patch Score 伪影，同时有效解决了高范数 token 问题与特征不对齐问题。值得注意的是，应用我们的方法后，ViT 在不同预训练范式下均一致展现出更强的**涌现式语义分割特性（emergent semantic segmentation properties）**[43]。

**本文主要贡献：**
1. 通过 Patch Score 与 Point-in-Box（PiB）系统性地分析了 ViT 伪影的根本原因，揭示了一种在训练早期即出现并持续存在的背景主导偏置。
2. 提出将**粗粒度语义监督**与**全局依赖**联系起来的假设，解释了“惰性聚合”——即 ViT 依赖背景 patch 编码全局语义而非关注真实前景区域的捷径行为。
3. 提出了 **LaSt-ViT**，一种简洁的、频域感知的选择性聚合方案，可将 CLS token 锚定至前景区域。
4. 在涵盖目标发现、语义/实例分割及开放词汇检测在内的 **12 个基准测试**上证明了一致的性能提升。

---

## 2. 相关工作（Related Work）

**文本监督 ViT 中的伪影（CLIP 类模型 [27]）。** 视觉–语言对比预训练 [18, 27] 的最新进展使 CLIP 模型能够在图像级分类之外生成稠密预测。MaskCLIP [44] 首次表明，CLIP 特征可通过像素–文本对齐实现零样本语义分割。然而，后续研究 [10, 17, 19, 36, 37, 42] 发现，尽管 ViT 在模型容量与分类准确率上超越了 ResNet，但在稠密对齐任务上表现却更差。为缓解这种不对齐，现有工作通常采用三类策略：（1）修改最后几层注意力机制 [10, 17, 19, 36, 38, 42]；（2）引入额外的对齐训练 [3, 37]；或（3）采用测试时激活编辑（test-time activation editing），例如在推理时将高范数离群激活动态转移至未经训练的寄存器 token 中 [15]。相比之下，我们的方法直接在预训练阶段解决问题，避免了结构修改、事后微调与测试时干预，从根本上阻止了文本监督 ViT 中惰性行为的产生。

**自监督 ViT 中的伪影（DINO 类模型 [1]）。** Register [5] 发现，DINOv2 [25] 虽然在单目深度估计和语义分割上表现出色，但由于特征图上出现了伪影，它丧失了 DINO [1] 的目标检测能力。为解决该问题，Register 引入了额外的 token 来存储全局特征并减轻伪影影响。然而，在我们对高范数现象的深入分析中发现，**高范数仅仅是惰性行为在后期阶段的一种表象**。仅仅把高范数 token 从特征图挪到寄存器 token 里，并不能彻底解决下游任务中的底层缺陷。因此，视觉 Transformer 需要的不仅仅是寄存器（Vision Transformers need more than registers）。

---

## 3. 预备知识（Preliminary）

### 3.1 网络架构：视觉 Transformer（Vision Transformer）

给定输入图像 $\mathbf{x} \in \mathbb{R}^{H \times W \times 3}$，ViT [7] 将其划分为互不重叠的 $P \times P$ 图像块（patches），并通过 patch embedding 模块 $\mathcal{P}_{\text{emb}}(\cdot)$ 将其线性投影为 $\mathbf{x}_{\text{emb}} \in \mathbb{R}^{N \times D}$，其中 $N = \frac{HW}{P^2}$。由多层 Transformer 块堆叠而成的编码器 $\mathcal{P}_{\text{enc}}(\cdot)$ 通过自注意力更新这些 token。编码器输出随后采用两种标准形式之一进行全局聚合：

$$\mathbf{x}_{\text{patch}} = \mathcal{P}_{\text{enc}}\big(\mathcal{P}_{\text{emb}}(\mathbf{x})\big), \qquad \mathcal{Q}_{\text{CLS}} = \text{Pooling}(\mathbf{x}_{\text{patch}}) \tag{1}$$

或者：

$$\mathbf{x}_{\text{patch}},\, \mathcal{Q}_{\text{CLS}} = \mathcal{P}_{\text{enc}}\big(\mathcal{P}_{\text{emb}}(\mathbf{x}),\, \mathcal{O}_{\text{CLS}}\big) \tag{2}$$

其中，式 (1) 中的 $\text{Pooling}$ 表示对所有 patch token 做全局平均池化（GAP）；式 (2) 中的 $\mathcal{O}_{\text{CLS}}$ 是在编码前拼接的可学习查询向量（learnable query），其输出 token $\mathcal{Q}_{\text{CLS}}$ 作为全局表征。

---

## 4. 分析与假设（Analysis and Hypothesis）

我们引入两种探针——**Patch Score（CLS–patch 相似度）**与 **Point-in-Box**——来分析 ViT 中伪影在何处、何时出现（第 4.1 节）。从空间与时间两个维度出发（第 4.2 节），我们发现高 Patch Score 集中在背景区域，并且这种偏置从训练一开始就存在并贯穿整个训练过程。这些发现表明：在**粗粒度语义监督**（图像级目标而非 patch 级目标）和**强全局依赖**（长程注意力）共同作用下，ViT 倾向于采用惰性聚合捷径——将前景语义扩散至背景 token。为验证这一假设，我们分别隔离每个因素：在嵌入层增大 patch 尺寸以减少背景 token 比例（第 4.3 节），以及采用窗口注意力（window-based attention）限制注意力范围（第 4.4 节）。两种干预都能提升 Point-in-Box 得分，但都会轻微降低分类准确率，说明减弱全局依赖有助于抑制背景偏置，但会以整体识别性能为代价。所有分析均在 ImageNet-1k [6, 34] 上进行，且在文本监督与自监督预训练 [1, 14, 28] 下观察到一致趋势。关于高范数 token [5] 的作用及 DINO-v1 的独特行为等更多观察见原文附录。

### 4.1 新指标：Patch Score 与 Point-in-Box

**Patch Score。** 为了在不同架构和预训练设置之间进行统一比较，我们将 Patch Score 定义为每个 patch 与全局表征之间的余弦相似度。对于 ViT，全局表征是 CLS token $\mathcal{Q}_{\text{CLS}}$；对于 ConvNet，则是全局平均池化后的特征 $\mathcal{Q}_{\text{GAP}}$（充当隐式 CLS token）。形式化定义为：

$$\mathcal{S}_{\text{p}} = \frac{\mathbf{x}_{\text{patch}} \cdot \mathcal{Q}_{\text{CLS}}}{\|\mathbf{x}_{\text{patch}}\|_2 \, \|\mathcal{Q}_{\text{CLS}}\|_2} \tag{3}$$

Patch Score 越高，表明该 patch 与图像级语义的对齐程度越强。

**Point-in-Box（PiB）基准。** 基于 Patch Score，我们通过判断最高得分区域是否对应前景目标来评估伪影。我们选用 ImageNet [6] 验证集中仅包含单个目标标注的图像以消除歧义，将 **Point-in-Box 得分**定义为：**最高 Patch Score 落在前景标注边界框内的图像所占比例**。

### 4.2 Patch Score 中的伪影

#### 问题 1：CLS token 到底在“看”哪里？

- **实验设置：** 研究在 ImageNet-1k [6] 上全监督训练的 ViT-B/16。我们可视化归一化后的 Patch Score 分布，并执行遮挡探针实验（masking probe）：在重新评估前，直接在输入图像上遮挡得分最高的 top-$k$ 或最低的 bottom-$k$ 个 patch。
- **实验结果（见图 2）：**
  - **分布特征：** 前景 patch 集中在较低的 Patch Score 区间，而背景 patch 主导了高分尾部（图 2a）。
  - **遮挡探针：** 遮挡高分 patch 不会损害分类准确率，甚至可能轻微提升准确率（例如 ViT-B/16 提升 +1.2%），即便遮挡超过 50% 的 patch 也是如此（甚至遮挡高达 70% 时准确率依然维持高位）；相反，遮挡低分 patch 会导致准确率急剧暴跌（遮挡 70% 时下降高达 60%，从 81.1% 跌至 22.3%，图 2b）。
- **结论：** 在输入图像中遮挡背景 patch 几乎不影响分类性能，但这些背景区域在特征层面却与编码类别语义的 CLS token 高度相关。这表明**前景信息在训练过程中被传播（扩散）到了背景中**——这一行为很可能是由自然图像中背景 token 数量远超前景 token 所驱动（如图 2b 所示，超过一半的 patch 对分类并无实质贡献）。

> **图 2（Figure 2）：** ImageNet-1k 上的 Patch Score 分布与遮挡探针。(a) 前景与背景的归一化 Patch Score 密度分布；(b) 按高分优先、随机顺序、低分优先遮挡 patch 时的分类准确率变化曲线（最高遮挡 196 个 patch；遮挡 70% 高分 patch 仍保持高准确率，而低分优先则暴跌至 22.3%）。

#### 问题 2：这种现象从什么时候开始？

- **实验设置：** 使用完全相同的超参数和 batch size 在 ImageNet-1k [6] 上训练 ViT-B/16 [7] 与 ResNet-50 [11]，并在整个训练过程中跟踪 Top-1 准确率与 Point-in-Box 得分。
- **实验结果（见图 3）：**
  - **Point-in-Box 动态：** 反映伪影程度的 ViT Point-in-Box 得分（越低说明背景偏置越强）在整个训练过程中始终保持低位且几乎不变（约 0.42 → 0.44），即便分类准确率稳步上升。
  - **与 ResNet 对比：** 尽管图像级分类准确率相近，ViT 的 Point-in-Box 得分在整个训练过程中始终明显低于 ResNet，暴露出更严重的背景偏置。
- **结论：** 前景信息向背景的扩散**从训练一开始就发生了**。即使在极早期迭代中，CLS token 也已经主要关注背景 patch 而非前景区域，且这种偏置贯穿整个训练过程——最终产生准确的图像级预测，但 patch 级对齐很差。

这种早期涌现表明，伪影并非训练后期的副产品，而是 ViT 训练过程中的固有现象。我们假设：在训练伊始，CLS token 寻求最小化图像级损失的最省力路径，迅速学会聚合与图像级标签相关的背景 token。结果，图像级语义通过背景区域被“短路（short-circuited）”，带来高分类准确率但糟糕的 patch 级对齐——这正是模型**惰性聚合行为**的典型标志。我们进一步假设该行为源自两个相互作用的因素：（1）**粗粒度语义监督**（图像级标签无法提供精确的 patch 级监督）；（2）**全局依赖**（基于注意力的 token 混合允许背景 token 吸收前景信息）。第 4.3 节和第 4.4 节将进一步隔离并量化各自的影响。

### 4.3 粗粒度语义监督（Coarse-grained Semantic Supervision）

- **验证实验设置：** 为评估粗粒度语义监督的影响，我们通过增大嵌入模块 $\mathcal{P}_{\text{emb}}(\cdot)$ 中的 patch 尺寸来降低背景 token 的占比。patch 尺寸越大，生成的 token 总数越少，许多小块背景被合并进更大的 patch，从而降低背景 token 的相对比例。具体而言，我们在 ImageNet-1k [6] 上用 $28 \times 28$ 的 patch 尺寸（默认为 $16 \times 16$）训练 ViT-Base，使背景 token 比例降低约 10%。
- **验证实验结果（见图 4）：** 增大 patch 尺寸使背景 token 减少约 10% 后，Point-in-Box 从 **0.44 提升至 0.52**，Patch Score 热图显示高分区域从背景向目标转移。然而，Top-1 分类准确率从 **62% 降至 55%**，揭示了分类与定位准确率之间的权衡：粗粒度语义监督确实促成了伪影，但简单粗暴地增大 patch 会损害识别性能。

### 4.4 来自 ViT 全局依赖的惰性行为

- **验证实验设置：** 进一步检验 ViT 的全局注意力是否通过将前景语义扩散至背景区域而加剧了惰性聚合行为。我们在不同层用窗口注意力（window-based attention）[21] 替换全局自注意力，逐步限制长程依赖。

| 替换的层（Replaced Layer） | 窗口大小（Window Size） | Top-1 (IN1K) ↑ | Point-in-Box ↑ |
|---|:---:|---:|---:|
| None（无替换） | None | 72.3 | 50.1 |
| 1, 5, 9, 11 | 4 | 71.7 | 52.1 |
| All（全部层） | 4 | 63.9 | 59.8 |

> **表 2（Table 2）：** ViT-Small 上的窗口注意力消融实验。限制全局依赖提高了 Point-in-Box，但降低了 Top-1 准确率。这表明无限制的全局注意力放大了惰性行为，因为粗粒度语义监督允许背景 token 吸收从前景扩散出的语义。

- **验证实验结果：** 如表 2 所示，随着全局注意力受限程度加深，Point-in-Box 得分逐步提高，所有层均改用窗口注意力时达到最高（59.8）。但分类准确率相应下降（72.3 → 63.9），说明全局上下文虽然有利于分类，但同时也助长了语义向背景 patch 的扩散。

> **核心结论（Takeaway）：** 当视觉 Transformer 在粗粒度语义监督下训练且具备无限制的全局依赖时，它们倾向于走最省力的优化路径——将前景语义扩散到数量庞大的背景 token 中。这条捷径带来了高图像级准确率，却导致表征被背景信息主导，表明单纯优化全局分类目标会损害 ViT 的 patch 级语义一致性。

---

## 5. 方法（Method）

**概述与基本原理。** 为了缓解惰性聚合，我们将 CLS token 的聚合重新构造为一个**频域感知（frequency-aware）的选择性过程**，以区分前景 patch 与背景 patch。在自然图像中，前景信号具有更一致（homogeneous）的语义含义，因此在深层特征图中沿**通道维度（channel dimension）**的变化较小；而背景往往具有更高的语义多样性。因此，选择在通道维度低通滤波下表现**稳定（stable）**的 token，有望将 CLS token 锚定至前景区域。

### 5.1 LaSt-ViT

**稳定性得分（Stability Score）。** 令 $\mathbf{x}_{\text{patch}} \in \mathbb{R}^{N \times D}$ 表示 ViT 编码器输出的全部 patch 表征（去掉 `[CLS]` 后），令 $\mathbf{g} \in [0, 1]^D$ 表示复制到所有 patch 上的归一化高斯权重向量：

$$\begin{aligned}
\mathbf{x}_{\mathrm{FFT}} &= \mathrm{FFT1D}(\mathbf{x}_{\mathrm{patch}}), \\
\mathbf{x}_{\mathrm{LP}} &= \mathbf{x}_{\mathrm{FFT}} \odot \mathbf{g}, \\
\hat{\mathbf{x}}_{\mathrm{patch}} &= \Re\{\mathrm{IFFT1D}(\mathbf{x}_{\mathrm{LP}})\},
\end{aligned} \tag{4}$$

其中，$\mathrm{FFT1D}$ 与 $\mathrm{IFFT1D}$ 分别表示在每个 patch 的**通道维度**上执行一维傅里叶变换和一维逆傅里叶变换，$\odot$ 表示逐元素相乘，$\Re\{\cdot\}$ 取实部。逐通道稳定性得分通过比较原始 patch 表征与低通滤波后表征在各通道上的差异来定义：

$$\mathbf{S}_{i, j} = \frac{\hat{\mathbf{x}}_{\mathrm{patch}}[i, j]}{\bigl|\hat{\mathbf{x}}_{\mathrm{patch}}[i, j] - \mathbf{x}_{\mathrm{patch}}[i, j]\bigr| + \varepsilon} \tag{5}$$

其中 $i$ 为 patch 索引，$j$ 为通道索引，$\varepsilon$ 为防止除零的小常数。

**逐通道 Top-K 池化（Channel-wise Top-K Pooling）。** 利用逐通道稳定性得分，我们为每个通道选出最稳定的 $K$ 个 patch（token）并取平均，将其聚合为 CLS token：

$$\mathcal{I}_K(j) = \operatorname{TopK}\!\big(\{\mathbf{S}_{i, j}\}_{i=1}^{N},\, K\big), \qquad j = 1, \dots, D \tag{6}$$

$$\mathcal{Q}_{\text{CLS}}[j] = \operatorname{Pool}_K\!\big(\mathbf{x}_{\text{patch}}[:, j];\, \mathbf{S}_{:, j}\big) \triangleq \frac{1}{K} \sum_{i \in \mathcal{I}_K(j)} \mathbf{x}_{\text{patch}}[i, j], \qquad j = 1, \dots, D \tag{7}$$

其中 $\mathcal{I}_K(j)$ 表示在第 $j$ 个通道上稳定性得分最高的 $K$ 个 patch 的索引集合。

**投票计数（Vote Count）。** 我们定义第 $i$ 个 token（patch）的投票计数为：

$$v_i \triangleq \sum_{j=1}^{D} \mathbf{1}\!\big\{\, i \in \mathcal{I}_K(j) \,\big\}, \qquad i = 1, \dots, N \tag{8}$$

其中 $\mathbf{1}\{\cdot\}$ 为指示函数。$v_i$ 越大，表明 patch $i$ 在所有通道中被选中的次数越多、在全部 patch 中的重要性越高。

**LaSt-ViT 中的 CLS token 在“看”哪里？** 应用 LaSt-ViT 后，高投票 patch 与前景区域的对齐程度显著提高，且高投票 patch 的数量会随着前景区域的大小自适应增减（见图 5），表明模型已经学会将 CLS token 锚定到前景 patch 上，而非背景。

> **图 5（Figure 5）：** LaSt-ViT 中 CLS token 的关注区域可视化。对每张图像，从左到右分别将投票数超过图内最大投票数 50%、30%、20% 的 patch 标红。应用 LaSt-ViT 后，高投票 patch 始终对应前景目标区域，表明 CLS token 主要聚合前景 token 而非背景 token。

### 5.2 迁移到下游任务（Transfer to Downstream Tasks）

- **无监督目标发现（Unsupervised Object Discovery）：** 由于 LazyStrike 引导 CLS token 聚焦于前景目标，我们可以直接利用 Patch Score 实现无监督目标定位。这种能力不再局限于以往自监督方法（如 DINO）的“特权”，而是独立于训练方式，使任何训练目标都能具备该能力。具体做法是设置阈值为**平均得分加上一个标准差**，高于该阈值的 patch 即被划分为前景。
- **零样本开放词汇任务（Zero-shot Open-Vocabulary Tasks）：** 由于 LazyStrike 确保了 CLS 特征从正确的前景 patch 特征中聚合信息，且 CLS 特征本身直接受监督信号约束，这在实际上促成了 patch 特征与监督信号之间的隐式对齐。对于文本监督 ViT，只需计算 patch 特征与任意文本特征的相似度，即可直接获得零样本语义分割结果，从而赋能各类开放词汇任务。

---

## 6. 实验（Experiment）

### 6.1 实验设置

我们首先验证 Patch Score 与特征范数中伪影的消除效果（第 6.2 节），然后在三种训练范式下验证所提方法：全监督（第 6.3 节）、文本监督（第 6.4 节）和自监督（第 6.5 节），覆盖多种下游任务，包括目标发现 [1, 31]、零样本语义分割 [27, 32, 39]、开放词汇目标检测 [16, 30]、实例分割 [29, 37] 和粗粒度分割 [1]。

### 6.2 伪影消除（Artifact Elimination）

**消除特征范数与 Patch Score 中的伪影。** 表 3 展示了不同训练方法下的结果，表明 LazyStrike 不仅消除了高范数现象，还大幅提升了 Point-in-Box 得分，使 ViT 的 Point-in-Box 逼近 ResNet [11]。图 6 进一步展示了全监督训练 [34] 下的特征范数分布，表明 LazyStrike 降低了最大特征范数值，从而从根源上缓解了高范数现象。

| 方法（Method） | 是否存在高范数（High Norm） | Point-in-Box ↑ |
|---|:---:|---:|
| ResNet [11] | ✗ | 68.4 |
| ViT [7] | ✓ | 42.7 |
| **ViT (+LazyStrike)** | **✗** | **55.1 (+12.4)** |
| DINO-ResNet [1] | ✗ | 71.1 |
| DINO-v1 [1] | ✗ | 44.5 |
| **DINO-v1 (+LazyStrike)** | **✗** | **69.7 (+25.2)** |
| CLIP-ResNet [27] | ✗ | 53.9 |
| CLIP [27] | ✓ | 39.8 |
| **CLIP (+LazyStrike)** | **✗** | **50.1 (+10.3)** |

> **表 3（Table 3）：** LazyStrike 在 Point-in-Box 指标与高范数伪影消除上的评估结果。

### 6.3 全监督对比（Fully-Supervised Comparison）

**粗粒度分割的涌现（Emergence of Coarse Segmentation）。** 遵循 [1, 41]，我们在 VOC12 验证集上评估此前仅在自监督训练中出现的涌现分割特性。如表 6 所示，我们的方法在不同模型规模与训练方式下均一致提升涌现性能；值得注意的是，在纯标签全监督设置下，ViT-S/16 (+LazyStrike) 取得了接近自监督 DINO 的性能（**41.9% vs. 47.7%**），表明 LazyStrike 能够激发涌现特性，且这种特性并非自监督独有。

| 模型（Model） | 训练方式（Train） | mIoU (%) ↑ |
|---|---|---:|
| ViT-B/16 | Supervised | 22.3 |
| **ViT-B/16 (+LazyStrike)** | **Supervised** | **32.8 (+10.5)** |
| ViT-S/16 | Supervised | 29.5 |
| **ViT-S/16 (+LazyStrike)** | **Supervised** | **41.9 (+12.4)** |
| ViT-S/16 | DINO | 47.7 |
| **ViT-S/16 (+LazyStrike)** | **DINO** | **55.1 (+7.4)** |

> **表 6（Table 6）：** 基于 Patch Score 的 VOC12 粗粒度分割结果。加入 LazyStrike 后，标签监督下的 ViT 也呈现出明显的分割涌现特性。

**PCA 结构的涌现（Emergence of PCA）。** 如图 7 所示，对 LaSt-ViT 的 patch 特征做 PCA 并可视化前景的前三个主成分，可见 LazyStrike 净化了原先纠缠混乱的 PCA 特征，有效区分前景与背景并分离出目标的不同部件。

### 6.4 弱监督（文本监督）对比（Weakly-Supervised Comparison）

**零样本语义分割基准。** 表 4 展示了在 6 个语义分割基准上的对比结果。无论是 CLIP、MetaCLIP 还是 EVACLIP，也不论是 ViT-B/16 还是 ViT-L/14，加入 LazyStrike 后在全部基准上均取得大幅一致提升（例如 CLIP ViT-B/16 在 VOC20 上从 49.0% 跃升至 75.0%，CLIP ViT-L/14 在 VOC20 上从 17.1% 跃升至 72.4%、在 Cityscapes 上从 2.7% 升至 12.3%）。

| 模型（Model） | 主干（Backbone） | COCO-Obj. | ADE20K | City. | VOC20 | Context59 | COCO-Stf. |
|---|---|---:|---:|---:|---:|---:|---:|
| CLIP [27] | ViT-B/16 | 8.8 | 3.1 | 6.5 | 49.0 | 11.2 | 7.2 |
| **CLIP (+LazyStrike)** | **ViT-B/16** | **13.3 (+4.5)** | **8.3 (+5.2)** | **12.1 (+5.6)** | **75.0 (+26.0)** | **15.2 (+4.0)** | **11.8 (+4.6)** |
| MetaCLIP [39] | ViT-B/16 | 4.8 | 2.9 | 5.8 | 39.6 | 9.3 | 6.2 |
| **MetaCLIP (+LazyStrike)** | **ViT-B/16** | **14.1 (+9.3)** | **7.9 (+5.0)** | **11.1 (+5.3)** | **72.8 (+33.2)** | **15.5 (+6.2)** | **12.0 (+5.8)** |
| EVACLIP [32] | ViT-B/16 | 15.0 | 6.7 | 12.2 | 56.5 | 14.1 | 9.7 |
| **EVACLIP (+LazyStrike)** | **ViT-B/16** | **26.2 (+11.2)** | **14.8 (+8.1)** | **24.5 (+12.3)** | **79.6 (+23.1)** | **24.7 (+10.6)** | **18.3 (+8.6)** |
| CLIP [27] | ViT-L/14 | 3.0 | 1.6 | 2.7 | 17.1 | 5.1 | 3.2 |
| **CLIP (+LazyStrike)** | **ViT-L/14** | **15.0 (+12.0)** | **8.4 (+6.8)** | **12.3 (+9.6)** | **72.4 (+55.3)** | **15.1 (+10.0)** | **11.9 (+8.7)** |
| MetaCLIP [39] | ViT-L/14 | 5.0 | 3.3 | 6.2 | 25.7 | 8.9 | 6.1 |
| **MetaCLIP (+LazyStrike)** | **ViT-L/14** | **13.9 (+8.9)** | **9.2 (+5.9)** | **13.9 (+7.7)** | **75.6 (+49.9)** | **16.0 (+7.1)** | **12.5 (+6.4)** |
| EVACLIP [32] | ViT-L/14 | 15.7 | 8.4 | 13.8 | 53.8 | 16.6 | 10.1 |
| **EVACLIP (+LazyStrike)** | **ViT-L/14** | **24.0 (+8.3)** | **11.3 (+2.9)** | **17.7 (+3.9)** | **76.4 (+22.6)** | **21.7 (+5.1)** | **14.8 (+4.7)** |

> **表 4（Table 4）：** 六个零样本语义分割基准上的评估结果（mIoU, %）。

**开放词汇目标检测与实例分割基准。** 如表 5 所示，我们以 F-VLM [16]（ConvNet 冻结 CLIP 主干）与 F-ViT [37]（ViT 冻结 CLIP 主干）为基线。在 OV-COCO 新类别（novel）上，LaSt-ViT 使 ViT-B 与 ViT-L 分别提升 **+15.8%** 和 **+14.4%**；在 OV-LVIS 稀有/新类别上也分别提升 **+11.3%** 和 **+6.6%**，证明冻结 ViT 也能达到与 ConvNet 相当甚至更优的开放词汇稠密任务表现。

| 方法（Method） | 主干 | COCO $\text{AP}_{50}^{\text{box}}$ | COCO $\text{AP}_{50,\text{base}}^{\text{box}}$ | COCO $\text{AP}_{50,\text{novel}}^{\text{box}}$ | LVIS $\text{AP}^{\text{mask}}$ | LVIS $\text{AP}_{\text{freq}}^{\text{mask}}$ | LVIS $\text{AP}_{\text{comm}}^{\text{mask}}$ | LVIS $\text{AP}_{\text{novel}}^{\text{mask}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F-VLM [16] | RN50 | 39.6 | / | 28.0 | 24.2 | 26.9 | 24.0 | 18.6 |
| F-VLM [16] | RN50x64 | / | / | / | 34.9 | / | / | 32.8 |
| F-ViT [37] | ViT-B/16 | 34.9 | 41.0 | 17.5 | 15.4 | 20.6 | 12.3 | 11.5 |
| **F-ViT (+LazyStrike)** | **ViT-B/16** | **45.7 (+10.8)** | **50.1 (+11.1)** | **33.3 (+15.8)** | **21.7 (+6.3)** | **25.2 (+4.6)** | **18.0 (+5.7)** | **22.8 (+11.3)** |
| F-ViT [37] | ViT-L/14 | 46.0 | 53.6 | 24.7 | 28.7 | 31.5 | 27.9 | 24.2 |
| **F-ViT (+LazyStrike)** | **ViT-L/14** | **53.2 (+7.2)** | **68.2 (+14.6)** | **39.1 (+14.4)** | **34.3 (+5.4)** | **35.1 (+3.6)** | **34.4 (+6.6)** | **32.1 (+6.6)** |

> **表 5（Table 5）：** 开放词汇目标检测（OV-COCO）与实例分割（OV-LVIS）基准结果。

### 6.5 自监督对比（Self-Supervised Comparison）

**无监督目标发现。** 采用 ViT-S [7] 作为主干，与 DINO-seg [1] 和 LOST [31] 对比（表 7）。DINO (+LazyStrike) 在 VOC07、VOC12、COCO 上分别达到 **64.4%、67.6%、51.6%** 的 CorLoc，超越最强基线 LOST（61.9%、64.0%、50.7%），且无需繁重的特征向量计算，吞吐量高达 **55.9 FPS**（约为 LOST 29.4 FPS 的近两倍）。

| 方法（Method） | FPS ↑ | VOC07 ↑ | VOC12 ↑ | COCO ↑ |
|---|---:|---:|---:|---:|
| SS [35] | - | 18.8 | 20.9 | 16.0 |
| EdgeBoxes [46] | - | 31.1 | 31.6 | 28.8 |
| DINO-seg [1] | 29.4 | 45.8 | 46.2 | 42.1 |
| LOST [31] | 29.4 | 61.9 | 64.0 | 50.7 |
| **DINO (+LazyStrike)** | **55.9** | **64.4** | **67.6** | **51.6** |

> **表 7（Table 7）：** 无监督目标发现 CorLoc 对比（均使用 ViT-S）。

### 6.6 消融实验（Ablation Study）

**其他缓解伪影的方法对比。** 在表 8 中，我们还报告了 Max-Pool 的结果（最大池化天然削弱背景激活）。尽管 Max-Pool 带来一定改进，但会损失分类准确率（55.8 → 53.1），而 LazyStrike 在分类和分割上均显著优于 Max-Pool，说明收益来自更有效的语义聚合而非简单的池化副作用。

**筛选 token 数量 $K$ 的影响。** 在表 8 中，我们在 OpenCLIP [14] ViT-B/16（共 196 个 patch）上测试了不同 $K$ 值：随着 LazyStrike 生效，性能大幅提升，并在选中约一半 token（$K=49 \sim 98$）时达到峰值；而取全部 $K=196$ 时退化回普通平均池化，分割性能暴跌。表 9 展示了在标签监督 ViT-B/32（共 49 个 patch）上的进一步消融，同样验证了这一规律。

| 方法（OpenCLIP ViT-B/16） | IN1K ↑ | VOC ↑ | COCO ↑ |
|---|---:|---:|---:|
| Attention-Pool | 55.8 | 10.7 | 3.3 |
| Max-Pool | 53.1 | 71.9 | 12.2 |
| w/ LazyStrike ($K = 1$) | 53.5 | 72.7 | 13.5 |
| **w/ LazyStrike ($K = 49$)** | **55.8** | **75.8** | **18.5** |
| **w/ LazyStrike ($K = 98$)** | **56.2** | **75.9** | **18.0** |
| w/ LazyStrike ($K = 196$, Full) | 55.3 | 13.5 | 4.8 |

> **表 8（Table 8）：** 文本监督 ViT [14] 上的消融实验（ImageNet 分类与下游语义分割）。

| 方法（标签监督 ViT-B/32） | IN1K ↑ | VOC07 ↑ | VOC12 ↑ |
|---|---:|---:|---:|
| Attention-Pool | 59.1 | 14.1 | 28.7 |
| Mean-Pool | 64.3 | 15.3 | 29.6 |
| w/ LazyStrike ($K = 1$) | 64.6 | 30.4 | 35.6 |
| **w/ LazyStrike ($K = 7$)** | **64.8** | **32.1** | **37.6** |
| w/ LazyStrike ($K = 49$, Full) | 64.9 | 15.8 | 30.3 |

> **表 9（Table 9）：** 标签监督 ViT [34] 上的消融实验（ImageNet 分类与下游目标定位）。

---

## 7. 结论（Conclusion）

本文揭示了视觉 Transformer 往往会采用一种**惰性聚合（lazy aggregation）**行为——由于背景区域在数量上压倒前景，模型倾向于依赖大量背景 patch 来编码全局语义。为应对这一问题，我们提出了 **LaSt-ViT**，一种由频域引导的选择性聚合方法，使 CLS token 聚焦于稳定且与前景相关的特征。该方法在不同监督类型下均有效消除了伪影，并在 12 个基准测试上实现了一致的性能提升，为理解 ViT 的内部机制提供了更清晰的视角，也为后续研究建立了坚实的基线。

## 8. 致谢（Acknowledgments）

本研究部分得到了香港研究资助局协作研究基金（项目号 HKUC7004-22G）和国家自然科学基金（项目号 62576365）的资助。

---

*注：原始参考文献列表 [1]–[46] 见原版英文 PDF [LAST-ViT_2602.22394.pdf](LAST-ViT_2602.22394.pdf) 第 9–10 页。*
