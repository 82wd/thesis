<!-- ppt-master-schema: design-spec/v1 -->
# 频段融合观察实验 - Design Spec

## I. Project Information

| Item | Value |
| --- | --- |
| Project Name | 频段融合观察实验 |
| Canvas Format | ppt169, 1280x720 |
| Page Count | 5 |
| Primary Language | zh-CN |
| Target Audience | 导师、师兄及组内同学，了解RGB-T跟踪 |
| Communication Intent | 说明频段融合研究动机，以论文与自身观察建立证据链，讨论下一步验证 |
| Desired Audience Outcome | 理解已经观察到什么以及尚不能推出什么，并对可学习分解对照提出意见 |
| Core Message / Ask / Action | 频段差异与局部干预有证据，固定方案尚无稳定整体收益 |
| Delivery Context | 组会现场讲解，约6分钟，投影展示 |
| Artifact Afterlife | 供会后阅读、追溯证据与后续编辑 |
| Reading Mode | balanced |
| Content Strategy | 保留用户已有研究逻辑，用真实图和确切数值组织五页 |
| Design Style | 白底、深蓝标题、青绿色重点，学术证据优先 |
| AI Image Acquisition Path | not applicable |
| Generation Mode | continuous |
| Spec Refinement | disabled |
| Speaker Notes | enabled — 用户接受配简短讲稿 |
| Custom Animations | disabled — workflow default |
| Narration Audio | disabled — workflow default |
| Created Date | 2026-12-09 |

## II. Canvas Specification

| Property | Value |
| --- | --- |
| Format | ppt169 |
| Dimensions | 1280x720 |
| viewBox | `0 0 1280 720` |
| Margins | 48px |
| Content Area | 48,140 to 1232,640 |

## III. Visual Theme

### Theme Style

- **Mode**: custom
- **Mode References**: pyramid
- **Mode Behavior**: 开篇明确研究问题，论文提供依据，两页真实观察分层支撑，最后限定结论并说明验证方向。
- **Visual style**: swiss-minimal
- **Theme**: 原图与可编辑数值并列，少量细线建立证据层级，不使用装饰性插图。
- **Tone**: 克制、具体、适合科研讨论。

### Color Scheme

| Role | HEX | Purpose |
| --- | --- | --- |
| Background | #FFFFFF | 页面底色 |
| Secondary background | #F2F6F8 | 表格弱分区 |
| Primary | #16384A | 标题与主信息 |
| Accent | #007F78 | 已观察的正向现象 |
| Secondary accent | #B46B32 | 局限与待验证问题 |
| Body text | #243744 | 正文 |
| Secondary text | #627683 | 说明和来源 |
| Divider | #D4DFE5 | 数据与内容分隔 |

## IV. Typography System

### Font Plan

| Role | Character (Reference) | Primary | English if non-English | Fallback tail |
| --- | --- | --- | --- | --- |
| Title | 中性无衬线，粗体 | Microsoft YaHei | Arial | sans-serif |
| Body | 中性无衬线，常规 | Microsoft YaHei | Arial | sans-serif |

- **Title stack**: Microsoft YaHei, Arial
- **Body stack**: Microsoft YaHei, Arial

### Font Size Hierarchy

| Purpose | Anchor Size (px) |
| --- | ---: |
| Body | 26 |
| Title | 44 |
| Subtitle | 30 |
| Annotation | 22 |
| Caption | 20 |
| Footer | 16 |
| Display | 72 |

## V. Layout Principles

### Deck-wide Direction

- **Hierarchy direction**: 先看研究判断，再看证据图和关键数值，最后读适用边界。
- **Composition tendency**: 开篇问题与症状对照，论文双证据，特征图配统计，局部案例配预测，结尾综合判断。
- **Cross-page continuity**: 深蓝标题与青绿证据重点一致，证据类型随页变化。
- **Spacing posture**: 证据页较密但主图足够大，结尾留出讨论空间。
- **Spacing anchors**: page margin 48; block gap 24; column gutter 32; corner radius 0; body leading 40。

## VI. Icon Usage Specification

- **Primary bundled library**: none

| Icon Path | Suitable Scenarios |
| --- | --- |

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Image pattern | Crop Policy | Acquire Via | Status | Reference | text_policy | page_role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case_raw_after.jpg | 398x398 | 1.000 | 后验机制案例的输入或预测响应 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| case_raw_before.jpg | 398x398 | 1.000 | 后验机制案例的输入或预测响应 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| case_rgb.jpg | 398x398 | 1.000 | 后验机制案例的输入或预测响应 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| case_tir.jpg | 398x398 | 1.000 | 后验机制案例的输入或预测响应 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_rgb_crop.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_rgb_full.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_rgb_high.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_rgb_low.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_tir_crop.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_tir_full.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_tir_high.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| fft_tir_low.jpg | 420x420 | 1.000 | 固定预选样本的特征观察 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| paper_cddfuse_fig5_firstrow.jpg | 947x178 | 5.320 | 论文原图证据 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |
| paper_freqfusion_fig1.jpg | 1020x1108 | 0.921 | 论文原图证据 | Evidence | 对照中保持原图完整 | no-crop | user | Existing | 见analysis/resource_provenance.json | embedded | local |

## IX. Content Outline

### Part 1: 动机与已有证据

#### Slide 01 - 相加未显式区分频段贡献，baseline存在局部背景竞争

- **Audience move**: 从想尝试频域模块，转为明确需要检查的baseline现象。
- **Relationships**: contrast: 原始统一相加与分频段检查；link: 背景竞争症状与后续观察问题。
- **Composition**: 问题与四分量表达为左主区，右侧用真实背景竞争计数建立症状。
- **Title**: 为什么研究频段融合？
- **Core message**: 相加算子没有频段选择规则，值得检查不同频段的任务作用。
- **Content**: 原始两路相加可展开为四个频段分量；384帧中原始背景峰高于目标38帧，Hann后18帧；等系数不等于有效信息贡献相同。
- **Mathematical content**: F=R_L+R_H+T_L+T_H
- **Cover impact**: 38/384个原始背景竞争样本引出问题，而非宣称相加必然有害。

#### Slide 02 - 论文证据：共享信息与模态细节可以分开建模

- **Audience move**: 理解论文支持的是何种设计依据，以及与当前FFT诊断的区别。
- **Relationships**: contrast: CDDFuse共享/特有分解与FreqFusion空间选择性滤波；link: 两者共同支持按信息性质分别处理。
- **Composition**: 两篇论文的原图与各自结论并列，CDDFuse占更大解释空间。
- **Title**: 论文支持“区分信息类型，再分别处理”
- **Core message**: 学习式分解和位置相关滤波均支持研究选择性处理，不能当作本模型收益证明。
- **Content**: CDDFuse以相关性约束推动基础/细节分工，Fig.5为训练后特征；FreqFusion从IntraSim与预测观察内部扰动高频和边界细节不足，说明高频并非一律增强。
- **Mathematical content**: L_{dec}=\frac{CC(D_R,D_T)^2}{CC(B_R,B_T)+1.01}
- **Images**: paper_cddfuse_fig5_firstrow.jpg, paper_freqfusion_fig1.jpg；均明确标为论文原图局部。

#### Slide 03 - 观察一：不同频段呈现不同的跨模态相关性

- **Audience move**: 从文献假设转到自身baseline的具体观察与量化。
- **Relationships**: contrast: 两模态完整/低/高频空间激活；contrast: 低频共性较强与高频目标背景对比较强。
- **Composition**: 左侧八张选定样本原图/特征图，右侧统计和主要结论。
- **Title**: 低频共性更强，高频目标与背景对比更强
- **Core message**: 分频揭示已有特征的不同性质，不创造新信息，也未直接证明有效互补。
- **Content**: 48序列384帧，末层LayerNorm后融合前特征768x16x16，cutoff0.25；CC低0.506、高0.274，48/48序列方向一致；RGB低/高T/B1.234/2.843，TIR1.060/2.083；六图共享RMS色标。
- **Images**: fft_rgb_crop.jpg, fft_rgb_full.jpg, fft_rgb_low.jpg, fft_rgb_high.jpg, fft_tir_crop.jpg, fft_tir_full.jpg, fft_tir_low.jpg, fft_tir_high.jpg；固定预选1strowright2ndgirl第126帧。
- **Visualization**: band-metrics：指标与低/高频的3x2数值比较。
- **Native-ready**: band-metrics=yes

#### Slide 04 - 观察二：单频段干预能够改善部分目标竞争

- **Audience move**: 从特征差异进入预测响应，看到局部干预与定位变化的对应。
- **Relationships**: contrast: 固定输入下baseline与红外低频乘0.75；link: 目标峰、背景峰与定位变化。
- **Composition**: 一行输入/响应图，下面用可编辑数值表解释变化，右下强调幅值匹配对照。
- **Title**: 局部案例：减弱红外低频后目标竞争改善
- **Core message**: 2boysup59帧提供局部干预证据，但raw背景峰仍略高于目标。
- **Content**: 后验机制案例2boysup59帧；目标峰0.392→0.409，背景峰0.433→0.416；IoU0.447→0.598，RMS匹配0.600；原始响应保持0..1同色标，Hann峰格点有变化；不能由此推广总体有效。
- **Images**: case_rgb.jpg, case_tir.jpg, case_raw_before.jpg, case_raw_after.jpg。
- **Visualization**: intervention-metrics：目标峰、背景峰、IoU在两条件下对照。
- **Native-ready**: intervention-metrics=yes

#### Slide 05 - 结论：频段区分有依据，稳定收益仍需验证

- **Audience move**: 分清已支持与待验证内容，对下一步受控学习分解给出意见。
- **Relationships**: contrast: 局部干预证据与固定方案的总体不确定性；order: 观察依据、受控分解对照、后续独立验证。
- **Composition**: 固定方案总体结果为主证据，其下用两段清楚限定结论并提出下一步。
- **Title**: 频段区分有依据，稳定融合收益尚待验证
- **Core message**: 当前证明不同表示性质和局部作用，尚未证明更强任务互补或整体提升。
- **Content**: TL×0.75在48序列direct ΔIoU+0.002763，CI[-0.000360,0.007626]，24改善24退化；RMS+0.001480，CI[-0.003692,0.007373]，26改善22退化；训练集固定GT裁剪诊断非闭环。下一步等容量ordinary/split/correlation对照，只检验约束额外价值。
- **Visualization**: overall-metrics：direct/RMS总体变化和置信区间。
- **Native-ready**: overall-metrics=yes
- **Closing impact**: 以“局部证据支持研究价值，整体收益仍需验证”作为讨论落点。

## X. Speaker Notes Requirements

- **Generation**: enabled
- **Filename**: match each SVG filename under notes/
- **Content**: 每页150至250字中文讲稿，解释图和证据限制，记录原论文URL及本地数据来源。
- **Total duration**: 约6分钟
- **Notes style**: 清楚、克制，适合组会口头表达。
- **Presentation purpose**: 汇报研究动机、文献依据和观察证据，并讨论下一步。
