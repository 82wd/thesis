# JVT寄存器机制_论文原图与跟踪适配

- Source: `JVT寄存器机制_论文原图与跟踪适配.pptx`
- Total slides: 1

## Slide 1

参考论文 · JVT / Figure 2

寄存器：增加计算位置，再用特征差进行推理指导

论文原图：中间插入 → 共同计算 → 输出前移除

① 论文机制：额外的计算槽位

前 L₁ 层后，在视觉序列前端插入寄存器；

![Slide 1 Image 1](readback_files/image_8ba18e0f0e1e9320.png)

与视觉 token 共同经过后 L₂ 层，再移除。

训练始终保留；推理对照时才移除。

② Register Guidance：放大变化

同一输入、同一权重，分别带／不带寄存器。

v_RG = v_r + w_RG × (v_r − v_nr)

原论文外推速度预测；本项目外推搜索特征。

③ 本项目：映射到 SEATrack

前9层后追加4个 token，参与最后3层；

RGB / IR 共享初值，随后分别演化。

灰色 token 为寄存器；右侧虚线框展示插入与移除位置。

移除后保留原融合与预测头，SS 关闭。

原任务：含噪视频 → 干净视频预测；并非目标跟踪。

F_RG = F_reg + w × (F_reg − F_no_reg)

研究动机：为信息交互提供非空间位置；“分担信息压力、改善 patch 结构”仍需在跟踪模型中验证。

论文 §4.2：无 RG 时，有／无寄存器的中间特征平滑度大体相近；RG 收益也依赖数据集。

来源：Zhou, Geng & Guo. JVT: Just Video Transformer Makes Pixel-Space Video Diffusion Simple. arXiv:2611.18549v1，图2 / §3.3 / §4.2。
