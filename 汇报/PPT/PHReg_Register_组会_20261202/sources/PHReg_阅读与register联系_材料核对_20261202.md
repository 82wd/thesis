# PH-Reg 阅读与近期 register 工作：材料核对

整理日期：2026-12-02。此文件为汇报来源核对，不代表新增训练或评测结果。

## 论文来源

`../../论文/2505.21501v3.pdf`，25页，Vision Transformers with Self-Distilled Registers，NeurIPS 2025。重点证据：§3.1–3.3、§4.3–4.4、表3、图5–7、附录B.1/B.3。

- 教师与学生从同一预训练ViT初始化；教师冻结，学生加入16个register。CLIP教师采用NACLIP输出机制，学生使用MaskCLIP的v输出，并非两个完全相同的输出算子。
- 教师输入做10次平移/翻转增强，第一幅保持原图；逆变换到原坐标，按有效覆盖次数平均。训练学生匹配去噪教师特征。
- 损失为 `1-cosine(target,predicted)+MSE(target,predicted)`；不是跟踪框监督。
- §4.3明确选择解冻位置嵌入、卷积patch embedding及最后一层attention。附录B.3用“包含self-attention的最后Transformer层”表述；若要精确复现参数范围，还需核对作者代码。
- 4→8→16个register的边际改善较小，作者后续使用16；这不是“16个对所有任务最优”的证据。
- 伪影在不同backbone中可为高范数或低范数；不能用register/patch平均范数单独判定机制成立或失败。

### 表3的可比子集（八基准平均mIoU，%）

| 蒸馏 | Register | 教师去噪 | 平均mIoU |
|---|---|---|---:|
| 有 | 无 | 无 |40.68|
| 有 | 有 | 无 |40.66|
| 有 | 无 | 有 |41.48|
| 有 | 有 | 有 |41.85|

同一表中相邻控制比较：无去噪时加入register为−0.02个百分点；有去噪时加入register为+0.37个百分点；完整流程相对蒸馏/无register/无去噪为+1.17个百分点。以上是表内算术比较，不构成跨模型、跨任务的因果保证。32.21→41.85同时改变了教师、蒸馏、去噪与结构，不能全部归因register。作者“约一半改善来自register”的文字不作为本汇报的独立归因结论。

## 本地方案与训练范围

来源：`../SEATrack-main/README_REGISTER_GUIDANCE.md`、`../SEATrack-main/experiments/seatrack/rgbt_register*.yaml`、`../SEATrack-main/lib/train/base_functions.py`。

- SEATrack RGB-T双流；共享4×768初始register，随后分别演化，新增3072个参数。
- 顺序为 `[template;search;registers]`；register参加后续self-attention、AMG、逐token MLP，不进入模板/搜索HMoE分组；最后LayerNorm前移除。
- 原方案在完成前9层后插入，12层主干只剩3层；新方案完成前6层后插入，参与后6层。
- 原PEFT保留register/LoRA/HMoE/AMG等可训练参数639396个，LR=4e-4。
- 扩大组额外解冻block6..11原QKV、attention输出投影、norm1，新增14183424个可训练参数，LR=4e-5；合计14822820个。原MLP、norm2、patch embedding、预测头与前六层原权重冻结。
- 当前仅用跟踪损失，尚无PH-Reg式去噪教师和特征蒸馏；扩大attention范围不是PH-Reg复现，也不能由该论文推出“应解冻后六层”。
- RG来源为JVT等扩散工作，当前适配为特征外推 `F_reg+w*(F_reg-F_no_reg)`；PH-Reg没有这一推理机制。无register分支与有register分支来自同一训练后权重，不是独立训练基线。

## 已有全量结果与结论边界

来源：`结果/Register_ep60_20261125/全量结果分析.md`。同一ep60寄存器权重，LasHeR245条/220703帧，RGBT234234条/116649帧，2026-11-26核验。

|方案|LasHeR SR（%）|RGBT234 MSR（%）|
|---|---:|---:|
|历史基线|57.51247|63.73321|
|Register w=0|56.28338|63.56206|
|Register+RG w=1|55.81855|63.87794|

当前没有一致的成功率收益。历史基线预算未完全匹配、单种子、w=1未调优，不能宣布寄存器普遍无效。平均范数register=279.31620、patch=487.19638，空间平滑度与统一速度测试未补齐。

## 最近两组实验：最后现场核验快照

来源：`../server_setup/register_recovery_20261202/runtime_verified.json`、`../项目交接.md`。最后现场核验为2026-12-02 17:49北京时间；本次没有新连服务器，不把快照当作当前实时状态。

- 原第六层PEFT从ep15恢复，最后记录为第16轮3200/15000批；扩大attention组重新初始化，最后记录为第1轮3200/15000批。
- 两组短测与checkpoint恢复检查通过；新增方案尚无训练完成或全量评测证据。
- 两组训练阶段不同，不以训练IoU高低比较方法优劣。汇报主线放在研究问题、控制变量与方法差异；NAS清理及运维过程不进入科研主线。

## 后续可检验的问题（建议，尚未实施）

1. 固定训练预算与初始化，先比较无RG的L9/L6，再比较L6下的PEFT/attention解冻；不要同时改变插入点与训练范围后直接归因。
2. 增补同训练范围的无register对照，判断收益来自register还是额外训练容量。
3. 先做固定样本、对齐坐标的特征/范数/前景背景与定位诊断，再决定是否引入单模态教师自蒸馏；不直接强制RGB与IR特征相等。
4. 若引入去噪蒸馏，用小规模验证选择层、权重与训练范围，并保留无蒸馏对照；不能预告性能提升。
