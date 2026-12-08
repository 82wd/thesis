# Register 原理与 Baseline 诊断（2页）

第1页：Darcet et al., Vision Transformers Need Registers, ICLR 2024，arXiv:2309.16588v2，图3、图15、表4及§2.1–2.2。原始图3来自项目论文，文字、机制说明可编辑。

第2页：复用2026-12-03实际baseline范数诊断，不启动新推理。原始文件为 `汇报/结果/Baseline_token范数_20261203/token_norms.npz` 和对应summary/sample清单。分布图由search token按每帧自身中位数归一化后分箱统计，bin宽0.05，纵轴为每bin token百分比；两张原生可编辑散点连线图，分别为末层LayerNorm前/后。图表百分比保留8位小数以适配Excel数据精度，原始范数不变。图表工作簿为该分箱数据的新快照，未替换原始实验数据。

结论限定：当前baseline没有观察到论文所针对的极端高范数群体，不适合以消除该异常为目标引入register。未证明其他机制下register必然无效，未外推全部闭环失败输入。采样是24序列×8帧GT前框裁剪，非闭环精度评测。

编辑源：build/build.mjs，数据：build/chart_data.json；输出：output/Register_原理与Baseline诊断.pptx。来源与关键数值也记录在各页讲者备注中。

原文增强版：第一页增加原文第5页§2.2两处英文逐字节选，配论文图6（模型结构）与图15（范数行为转移）；第二页诊断内容保留。增强版编辑源build/build_enriched.mjs，输出output/Register_原理与Baseline诊断_原文增强版.pptx。

论文证据版按用户澄清重排第一页：p.2大模型/充分训练原文、p.4常见均匀背景原文与局部探测图5b、p.5表1全局信息原文与Aircraft数据，配图4c。明确不支持“与目标无关/总在背景/与规模严格单调正相关”的泛化。输出output/Register_原理与Baseline诊断_论文证据版.pptx。第二页未改。
