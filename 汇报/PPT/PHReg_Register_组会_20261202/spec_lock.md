<!-- ppt-master-schema: spec-lock/v1 -->
# Execution Lock

## canvas
- viewBox: 0 0 1280 720
- format: PPT 16:9

## communication
- primary_language: zh-CN
- audience: 视觉跟踪课题组
- objective: 理解PH-Reg机制及与当前register工作的差异，讨论下一步控制实验
- core_message: 区分register、训练容量、去噪监督与RG的作用
- consumption_mode: balanced

## mode
- mode: custom
- mode_references: instructional
- mode_behavior: 问题、机制与证据先解释，再逐项联系当前工作与控制实验

## visual_style
- visual_style: custom
- visual_style_references: editorial
- visual_style_behavior: 白底论文证据，深蓝标题蓝绿强调，细线与留白组织信息，橙色标记边界

## colors
- background: #FFFFFF
- secondary_background: #F1F6F7
- primary: #16324F
- accent: #087F8C
- secondary_accent: #C87832
- body_text: #263442
- secondary_text: #667784
- divider: #D7E1E6
- image_rendering: custom
- image_rendering_references: editorial
- image_rendering_behavior: 白底抽象学术配图，深蓝蓝绿少量橙，不承载文字数据和精确结构

## typography
- font_family: Microsoft YaHei, Arial
- title_family: SimSun, Cambria
- body_family: Microsoft YaHei, Arial
- body: 24
- title: 40
- cover: 52
- subtitle: 28
- lead: 26
- annotation: 18
- footer: 16
- data: 24

## icons
- library: none
- inventory: none

## page_rhythm
- P01: anchor
- P02: breathing
- P03: anchor
- P04: breathing
- P05: breathing
- P06: dense
- P07: breathing
- P08: anchor
- P09: dense
- P10: dense
- P11: dense
- P12: anchor

## pptx_structure
- mode: flat

## images
- cover_concept: images/cover_concept.jpg | source=ai | crop=adaptive
- phreg_fig1: images/phreg_fig1.jpg | source=user | crop=no-crop
- phreg_fig2: images/phreg_fig2.jpg | source=user | crop=no-crop
- phreg_fig3: images/phreg_fig3.jpg | source=user | crop=no-crop
- phreg_fig5: images/phreg_fig5.jpg | source=user | crop=no-crop
- phreg_fig6: images/phreg_fig6.jpg | source=user | crop=no-crop
- phreg_fig7: images/phreg_fig7.jpg | source=user | crop=no-crop

## page_visualizations
- P06: table/metric_table
- P09: table/comparison_matrix
- P10: table/metric_table
- P11: table/record_table
- P12: table/comparison_matrix

## forbidden
- `mask`, `<style>`, `class`, external CSS, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<set>`, `<script>` / event attributes, `<iframe>`
- HTML named entities in text; write typography as raw Unicode and escape XML reserved characters
