<!-- ppt-master-schema: design-spec/v1 -->
# PHReg Register 组会 - Design Spec

## I. Project Information

| Item | Value |
| --- | --- |
| Project Name | PHReg Register 组会 |
| Canvas Format | PPT 16:9, 1280 × 720 |
| Page Count | 12 |
| Primary Language | zh-CN |
| Target Audience | 视觉跟踪课题组 |
| Communication Intent | 先解释论文，再逐项联系当前register工作 |
| Desired Audience Outcome | 理解监督差异，判断已有证据与下一步控制实验 |
| Core Message / Ask / Action | register值得验证，但需区分监督、容量与推理RG的作用 |
| Delivery Context | 中文组会约15分钟 |
| Artifact Afterlife | 可编辑PPTX、PDF与逐页讲稿 |
| Reading Mode | balanced |
| Content Strategy | 仅据原文及核验项目记录，区分事实与建议 |
| Design Style | 白底深蓝、蓝绿强调的证据型editorial布局 |
| AI Image Acquisition Path | host-native |
| Generation Mode | continuous |
| Spec Refinement | disabled |
| Speaker Notes | enabled — final Stage-2 proactive policy |
| Custom Animations | disabled — final Stage-2 proactive policy |
| Narration Audio | disabled — final Stage-2 proactive policy |
| Created Date | 2026-12-02 |

## II. Canvas Specification

| Property | Value |
| --- | --- |
| Format | PPT 16:9 |
| Dimensions | 1280 × 720 |
| viewBox | `0 0 1280 720` |
| Margins | 56 px |
| Content Area | 56 56 1168 608 |

## III. Visual Theme

### Theme Style

- **Mode**: custom
- **Mode References**: instructional
- **Mode Behavior**: 解释问题、机制与证据后逐项联系已有工作并提出控制实验。
- **Visual style**: custom
- **Visual Style References**: editorial
- **Visual Style Behavior**: 白底论文图版，深蓝标题、蓝绿重点、克制橙色边界提示；细线与留白组织证据。
- **Theme**: 可信科研阅读与实验归因
- **Tone**: 克制、清楚、可讨论

### Color Scheme

| Role | HEX | Purpose |
| --- | --- | --- |
| Background | #FFFFFF | 页面 |
| Secondary background | #F1F6F7 | 证据辅助区域 |
| Primary | #16324F | 标题 |
| Accent | #087F8C | 重点 |
| Secondary accent | #C87832 | 边界与待验证 |
| Body text | #263442 | 正文 |
| Secondary text | #667784 | 注释 |
| Divider | #D7E1E6 | 分隔线 |

### AI Image Strategy

- **Image Rendering**: custom
- **Image Rendering References**: editorial
- **Image Rendering Behavior**: 白底平面抽象学术配图，以深蓝、蓝绿与少量橙色点缀，不包含文字、数据或精确网络结构。
- **Visual**: register作为额外表征空间的抽象隐喻
- **Mood**: 冷静、简洁、开放探索

## IV. Typography System

### Font Plan

| Role | Character (Reference) | Primary | English if non-English | Fallback tail |
| --- | --- | --- | --- | --- |
| Title | 宋体 | SimSun | Cambria | serif |
| Body | 黑体 | Microsoft YaHei | Arial | sans-serif |

- **Title stack**: SimSun, Cambria
- **Body stack**: Microsoft YaHei, Arial

### Font Size Hierarchy

| Purpose | Anchor Size (px) |
| --- | ---: |
| Body | 24 |
| Title | 40 |
| Cover | 52 |
| Subtitle | 28 |
| Lead | 26 |
| Annotation | 18 |
| Footer | 16 |
| Data | 24 |

## V. Layout Principles

### Deck-wide Direction

- **Hierarchy direction**: 结论标题→原图或对照证据→适用边界。
- **Composition tendency**: 非对称图文与宽图版交替，表格保持清楚的行列关系。
- **Cross-page continuity**: 白底、深蓝标题、蓝绿强调、细线来源脚注。
- **Spacing posture**: 数据页紧凑，概念页留白。
- **Spacing anchors**: page margin 56px; block gap 24px; column gutter 32px; corner radius 0px; body leading 36px.

## VI. Icon Usage Specification

- **Primary bundled library**: none

| Icon Path | Suitable Scenarios |
| --- | --- |

## VII. Visualization Reference List

| Page | Family | Template | Usage |
| --- | --- | --- | --- |
| P06 | table | metric_table | ablation-table完整对照关系 |
| P09 | table | comparison_matrix | method-comparison完整对照关系 |
| P10 | table | metric_table | tracking-results完整对照关系 |
| P11 | table | record_table | training-record完整对照关系 |
| P12 | table | comparison_matrix | next-controls完整对照关系 |

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Image pattern | Crop Policy | Acquire Via | Status | Reference | text_policy | page_role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cover_concept.jpg | 1536x1024 | 3:2 | 封面抽象学术配图 | Illustration | 右侧独立配图，标题原生 | adaptive | ai | Generated | 抽象token表征空间，白底、深蓝蓝绿少量橙，无文字和精确拓扑 | none | local |
| phreg_fig1.jpg | 1209x552 | 403:184 | 局部语义伪影 | Paper figure | 完整图版与中文解释并列 | no-crop | user | Existing | 原PDF第2页Fig1 | none | local |
| phreg_fig2.jpg | 1212x621 | 404:207 | PHReg框架 | Paper figure | 完整宽图居中，下方原生解释 | no-crop | user | Existing | 原PDF第3页Fig2 | none | local |
| phreg_fig3.jpg | 1209x327 | 403:109 | 去噪特征证据 | Paper figure | 顶部图版，下方步骤与公式 | no-crop | user | Existing | 原PDF第4页Fig3 | none | local |
| phreg_fig5.jpg | 1212x330 | 404:110 | 数量与解冻消融 | Paper figure | 宽图版与原文边界 | no-crop | user | Existing | 原PDF第8页Fig5 | none | local |
| phreg_fig6.jpg | 1209x636 | 403:212 | 不同范数伪影 | Paper figure | 双图版与结论 | no-crop | user | Existing | 原PDF第9页Fig6 | none | local |
| phreg_fig7.jpg | 1041x309 | 347:103 | 不同范数补充证据 | Paper figure | 下方补充完整图 | no-crop | user | Existing | 原PDF第10页Fig7 | none | local |

## IX. Content Outline

#### Slide 01 - 从 PH-Reg 阅读到 Register 跟踪实验

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 阅读问题先于方法与实验的展开。
- **Title**: 从 PH-Reg 阅读到 Register 跟踪实验
- **Core message**: 论文：Vision Transformers with Self-Distilled Registers，NeurIPS 2025。
- **Content**: 论文：Vision Transformers with Self-Distilled Registers，NeurIPS 2025；问题：预训练跟踪器怎样有效使用 register；路线：论文机制→当前实现→实验与下一步。
- **Images**: cover_concept.jpg.

#### Slide 02 - 伪影破坏局部语义，register 只是解法的一部分

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 伪影与局部语义损害相关；register是候选机制。
- **Title**: 伪影破坏局部语义，register 只是解法的一部分
- **Core message**: 论文图1展示伪影与局部语义受损。
- **Content**: 论文图1展示伪影与局部语义受损；register提供额外表征位置；预训练模型需要合适监督使它发挥作用。
- **Images**: phreg_fig1.jpg.

#### Slide 03 - PH-Reg：先得到干净目标，再训练带 register 的学生

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 冻结教师产生目标，学生学习目标。
- **Title**: PH-Reg：先得到干净目标，再训练带 register 的学生
- **Core message**: 教师冻结。
- **Content**: 教师冻结；增强并对齐后生成去噪特征；学生加入16个register；CLIP教师NACLIP，学生MaskCLIP输出；推理仅运行学生一次。
- **Images**: phreg_fig2.jpg.

#### Slide 04 - 去噪监督来自增强后的对齐与平均

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 增强视图逆变换对齐后聚合，目标监督学生。
- **Title**: 去噪监督来自增强后的对齐与平均
- **Core message**: 10个增强视图（含原图）。
- **Content**: 10个增强视图（含原图）；平移±0.15、翻转概率0.5；逆变换回原坐标；按有效覆盖次数平均；余弦与MSE联合监督；Fig3仅作去噪效果证据。
- **Images**: phreg_fig3.jpg.
- **Mathematical content**: L = 1 - \cos(F_t,F_s) + \operatorname{MSE}(F_t,F_s)

#### Slide 05 - 16 个 register 与选择性解冻，是原文的实验选择

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 数量与训练范围分别构成实验选择。
- **Title**: 16 个 register 与选择性解冻，是原文的实验选择
- **Core message**: 原文选择16个register，4→8→16收益递减。
- **Content**: 原文选择16个register，4→8→16收益递减；正文明确位置嵌入、卷积patch嵌入、最后attention层；附录表述为含attention的最后Transformer层，精确复现需核代码；不直接支持解冻后6层。
- **Images**: phreg_fig5.jpg.

#### Slide 06 - 表 3：register 的增益取决于监督条件

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 去噪与register两个条件共同构成对照。
- **Title**: 表 3：register 的增益取决于监督条件
- **Core message**: 蒸馏条件固定：无reg无去噪40.68。
- **Content**: 蒸馏条件固定：无reg无去噪40.68；有reg无去噪40.66；无reg有去噪41.48；完整41.85；register边际为−0.02/+0.37pp；完整相对40.68提升1.17pp；32.21→41.85不能全部归因register。
- **Visualization**: ablation-table为完整语义行列表格。
- **Native-ready**: ablation-table=yes

#### Slide 07 - 伪影不一定高范数，图更干净也不等于跟踪更准

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 范数证据、空间证据与任务证据分别回答不同问题。
- **Title**: 伪影不一定高范数，图更干净也不等于跟踪更准
- **Core message**: OpenAI CLIP/OpenCLIP可出现低范数伪影，DFNCLIP/DINOv2可出现高范数。
- **Content**: OpenAI CLIP/OpenCLIP可出现低范数伪影，DFNCLIP/DINOv2可出现高范数；分别检查范数分布、空间特征与下游SR/MSR；平均register范数小于patch不是无伪影证明。
- **Images**: phreg_fig6.jpg, phreg_fig7.jpg.

#### Slide 08 - 我的实现：双流中插入 4 个 register，再移除后预测

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 共享初始token分别进入RGB与IR，剩余层后移除并预测。
- **Title**: 我的实现：双流中插入 4 个 register，再移除后预测
- **Core message**: RGB-T SEATrack。
- **Content**: RGB-T SEATrack；4×768共享初始register，双流独立演化；tokens=[template;search;register]；在12层中第9或第6层后插入；参与剩余attention、AMG与逐tokenMLP，不进入template/search HMoE分组；最后LayerNorm前移除；search[B,256,768]，原融合/CENTER头。

#### Slide 09 - 关键差别在监督信号，其次是训练范围

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 两种方法按共同维度逐项比较。
- **Title**: 关键差别在监督信号，其次是训练范围
- **Core message**: 对比任务、教师、损失、register数量、插入方式、解冻范围、推理。
- **Content**: 对比任务、教师、损失、register数量、插入方式、解冻范围、推理；当前仅跟踪分类/回归损失，无教师；PHReg无RG；当前RG同权重两分支，w0一次，w大于0两次骨干，不能等同独立baseline。
- **Visualization**: method-comparison为完整语义行列表格。
- **Native-ready**: method-comparison=yes
- **Mathematical content**: F_{RG}=F_{reg}+w(F_{reg}-F_{no\ reg})

#### Slide 10 - 原 L9 方案：未观察到一致的成功率提升

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 同一数据集比较历史baseline、register与RG。
- **Title**: 原 L9 方案：未观察到一致的成功率提升
- **Core message**: 历史baseline/Reg w0/Reg+RG w1：LasHeR SR=57.51247/56.28338/55.81855。
- **Content**: 历史baseline/Reg w0/Reg+RG w1：LasHeR SR=57.51247/56.28338/55.81855；RGBT234 MSR=63.73321/63.56206/63.87794；pp差值；历史预算未完全匹配、单seed、w1未调优；不能推断register普遍无效；空间平滑度和精确FPS未测。
- **Visualization**: tracking-results为完整语义行列表格。
- **Native-ready**: tracking-results=yes

#### Slide 11 - 近期实验分别检验插入深度和 attention 训练范围

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 插入深度与解冻范围分别对应两项检验。
- **Title**: 近期实验分别检验插入深度和 attention 训练范围
- **Core message**: L9→L6：3个后续block→6个。
- **Content**: L9→L6：3个后续block→6个；L6 PEFT639396参数；L6 attention新增blocks6..11 QKV/proj/norm1，新增14183424、合计14822820；LR4e-4与新增4e-5；冻结MLP/norm2/patch/head/前6层原权重；最后核验2026-12-02 17:49北京：PEFT epoch16 3200/15000，attention epoch1 3200/15000；smoke与恢复通过，未有新全量结果，不比训练IoU。
- **Visualization**: training-record为完整语义行列表格。
- **Native-ready**: training-record=yes

#### Slide 12 - 下一步：先补可归因对照，再考虑去噪蒸馏

- **Audience move**: 从问题进入证据，理解本页对register工作提供的约束。
- **Relationships**: 控制实验先于归因，诊断决定是否引入新监督。
- **Title**: 下一步：先补可归因对照，再考虑去噪蒸馏
- **Core message**: 待做：同训练预算/seed/范围无register对照。
- **Content**: 待做：同训练预算/seed/范围无register对照；同一checkpoint的w=0与RG分离比较；范数分布/空间图/任务指标联合诊断；通过控制再考虑同模态增强去噪蒸馏，保持RGB-T互补，不强制两模态相同。
- **Visualization**: next-controls为完整语义行列表格。
- **Native-ready**: next-controls=yes

## X. Speaker Notes Requirements

- **Generation**: enabled
- **Filename**: match each SVG filename under notes/
- **Content**: 覆盖最终页面信息，解释原文与当前工作间的推理；陈述证据与局限；来源信息保留在页面与材料清单。
- **Total duration**: 约15分钟
- **Notes style**: 中文自然组会叙述
- **Presentation purpose**: 解释论文并据此设计可归因实验。
