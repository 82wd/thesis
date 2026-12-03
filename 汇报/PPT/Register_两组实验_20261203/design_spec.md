<!-- ppt-master-schema: design-spec/v1 -->
# Register 两组实验 - Design Spec

## I. Project Information

| Item | Value |
| --- | --- |
| Project Name | Register_两组实验_20261203 |
| Canvas Format | ppt169 1280×720 |
| Page Count | 1 |
| Primary Language | zh-CN |
| Target Audience | 导师与课题组 |
| Communication Intent | 汇报两个register对照实验的目的、设置及评测状态 |
| Desired Audience Outcome | 区分插入深度与训练范围两个变量 |
| Core Message / Ask / Action | 分别检验交互深度与参数适应能力 |
| Delivery Context | 组会现场讲解 |
| Artifact Afterlife | 作为已有汇报的补充页 |
| Reading Mode | balanced |
| Content Strategy | 依据项目证据概括，未得到全量评测结果 |
| Design Style | 左右实验对照 |
| AI Image Acquisition Path | not applicable |
| Generation Mode | continuous |
| Spec Refinement | disabled |
| Speaker Notes | enabled — workflow default |
| Custom Animations | disabled — delegated decision |
| Narration Audio | disabled — delegated decision |
| Created Date | 2026-12-03 |

## II. Canvas Specification

| Property | Value |
| --- | --- |
| Format | ppt169 |
| Dimensions | 1280 × 720 |
| viewBox | `0 0 1280 720` |
| Margins | 48 px |
| Content Area | 48 40 1184 640 |

## III. Visual Theme

### Theme Style
- **Mode**: custom
- **Mode Behavior**: 先呈现两项研究问题，再平行说明改动和训练代价，底部陈述共同控制及结果边界。
- **Visual style**: custom
- **Visual Style Behavior**: 白底双栏，以深蓝承载标题和原设置，以青色标识扩大训练范围；用细分隔线和充足行距形成层级。
- **Theme**: 实验设置对照
- **Tone**: 准确、平实

### Color Scheme
| Role | HEX | Purpose |
| --- | --- | --- |
| Background | #FFFFFF | 页面 |
| Secondary background | #F2F5F8 | 共同设置 |
| Primary | #20334D | 主标题 |
| Accent | #168A86 | 扩大训练范围 |
| Secondary accent | #446A9A | 插入位置实验 |
| Body text | #263445 | 正文 |
| Secondary text | #637286 | 注释 |
| Divider | #DCE3EB | 分隔 |

## IV. Typography System

### Font Plan
| Role | Character (Reference) | Primary | English if non-English | Fallback tail |
| --- | --- | --- | --- | --- |
| Title | 清晰无衬线粗体 | Microsoft YaHei | Arial | sans-serif |
| Body | 中性无衬线 | Microsoft YaHei | Arial | sans-serif |

- **Title stack**: Microsoft YaHei, Arial
- **Body stack**: Microsoft YaHei, Arial

### Font Size Hierarchy
| Purpose | Anchor Size (px) |
| --- | ---: |
| Body | 24 |
| Title | 40 |
| Subtitle | 28 |
| Lead | 24 |
| Annotation | 20 |
| Footnote | 16 |

## V. Layout Principles

### Deck-wide Direction
- **Hierarchy direction**: 标题、实验问题、具体改动、训练规模、共同设置及评测边界
- **Composition tendency**: 两栏等权对照，底部共享设置带
- **Cross-page continuity**: 单页独立补充
- **Spacing posture**: 均衡
- **Spacing anchors**: page margin 48; block gap 24; column gutter 48; corner radius 0; body leading 36

## VI. Icon Usage Specification
- **Primary bundled library**: none

| Icon Path | Suitable Scenarios |
| --- | --- |

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Image pattern | Crop Policy | Acquire Via | Status | Reference | text_policy | page_role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## IX. Content Outline

### Part 1: 实验对照

#### Slide 01 - Register改进实验
- **Audience move**: 知道进行了两个实验 → 理解各自研究问题与变量
- **Relationships**: 两实验contrast；扩大范围实验在第六层插入设置基础上额外开放attention和norm1训练。
- **Composition**: 左右平行叙述，底部共同设置。
- **Title**: Register 改进实验：插入位置与训练范围
- **Core message**: 分别检验交互深度和参数适应能力，尚无新增全量评测结果。
- **Content**:
  - 实验一：前9层后改为前6层后插入；4个register；训练register、LoRA、HMoE、AMG；639396个参数，学习率4×10⁻⁴。
  - 实验二：在实验一基础上额外训练block 6–11的原QKV、attention输出投影、norm1；其余原权重冻结；总14822820个参数，新增部分学习率4×10⁻⁵。
  - 共同设置：同一OSTrack初始化、seed0、有效batch32、计划60轮；SS/频域关闭，训练RG=0。
  - 最后核验2026-12-02；尚无这两组全量评测结果。

## X. Speaker Notes Requirements
- **Generation**: enabled
- **Filename**: match each SVG filename under notes/
- **Content**: 解释两项实验，说明编号口径及评测边界；来源为本地实验README、参数核验及恢复记录。
- **Total duration**: 约1分钟
- **Notes style**: conversational
- **Presentation purpose**: 对照说明实验目的与设置
