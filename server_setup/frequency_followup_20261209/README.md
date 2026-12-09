# 频段诊断后续：缓存输出交换与受控搜索偏移

2026-12-09。用户授权继续实验后启动；延续冻结基线，不训练新参数、不调测试集、不预设频域方案有效。

**完成更新（2026-12-09 10:38北京时间）**：A缓存384帧分析完成，存档框重建误差0；B的smoke/formal均COMPLETE，24序列/576裁剪/5760预测，无跳过。主候选偏移相对收益变化区间跨0，仍无稳定分频段优势。详见[完成报告](../../汇报/结果/频段后续诊断_20261209/搜索偏移完成报告.md)。勿重复启动。runtime_evidence.json为初期快照，最新完成核验见结果目录shift_completion_evidence.json。

## A：上一轮缓存的响应/回归交换（回顾性诊断）

入口 `cache_analysis.py`，CPU运行，读取上一轮formal完整maps、metrics及samples，不重跑骨干。固定三个候选：`mix_0.75_0.5/direct`、`attenuate_TL_0.75/direct`、`attenuate_TL_0.5/rms`，均来自上一轮开发集选择。

对原始头输出(C0,R0)与候选(C1,R1)，计算四种框：原始C0R0、仅换分类响应C1R0、仅换size/offset C0R1、完整候选C1R1。每种组合在所选分类响应的峰位置取回归输出。原始/候选重建框都必须与存档框误差小于0.0002像素，否则停止；同时报告乘窗前后目标峰与背景峰各自变化。使用每帧真实图像尺寸进行同样margin=10裁剪。

逐序列汇总，分原dev/validation展示，2000次序列bootstrap。此为已看结果上的机制分析，不是新独立验证。人工交换输出不是训练得到的方法，也不能将两个单独变化简单相加当作因果贡献。

## B：固定方案在搜索偏移下的新序列确认

入口 `run.py`，由 `launch.py` 检查共享显存、运行4项测试，随后依次运行4序列×1帧×3裁剪smoke、24序列×8帧×3裁剪formal。服务器根目录`/nas/liziyan103/seatrack/evaluation_runs/frequency_followup_20261209`，tmux同名；A另有`frequency_cache_20261209`。独占锁和新输出目录保护，无自动重试；任一步失败停止，不重复启动。

- seed=20261210，从LasHeR训练集选新序列，排除上一轮smoke/formal抽样名单及历史白车/人脸名字。全部序列均为confirmation，无开发集选择；`protocol.json`在推理前固定名单。
- 首帧GT模板。搜索框保持上一帧GT尺寸，中心沿水平方向分别移动原搜索裁剪边长的-15%、0、+15%；不改变比例或尺度。三种条件共享当前帧及GT。原来使用上一帧GT仍可能含目标真实运动，因此“0”是无附加偏移，而非保证当前GT严格居中。
- 固定5条件：原始、低/高频RGB比例0.75/0.5、全频统一RGB比例0.75/0.75、TIR低频×0.75、TIR低频×0.5；direct/RMS两套，各10次头预测/裁剪。cutoff固定0.25，不尝试新频率或平滑窗。统一0.75是参照前一轮验证扫描后的新确认对照，不能描述为原先开发集最佳。
- 主要预设检验：direct的0.75/0.5相对原始，在左右偏移下的平均优势是否比0偏移更大。其他条件与RMS是次要诊断，不用其中最好结果替换主分析。
- 目标落在搜索裁剪之外的条件记录跳过；配对统计仅使用三裁剪均有效的完整帧三元组。先在每序列内对帧平均，再对序列平均；左右偏移先序列内平均，区间按序列bootstrap，避免把三种裁剪当独立重复。
- 预计24条新序列、192帧、576个裁剪样本、5760次头预测，实际以跳过清单为准。保存原始/乘窗响应、size/offset、GT掩膜/fallback、特征缓存和框IoU。
- 使用同一旧baseline manifest、SHA严格校验和已合并LoRA处理，代码引用服务器原恢复l6/code，不改原快照。每裁剪检查两路之和与骨干一致、原始头一致。

这是人工搜索中心扰动，不能当成自然跟偏、模态退化或闭环恢复能力；新序列来自训练集，基线可能已经见过，只是相对上轮融合实验独立。若结果仍无稳定优势，就记录不支持该假设，不继续按结果改扰动幅度或权重。

## 查询与产物

测试先看tests.log（完成前可能尚无launch_status.json）；`launch_status.json`给出短测/正式阶段，真实日志为tests.log、smoke.log、formal.log、launcher.log；每阶段status.json、protocol.json、summary.json。正式完成须status=COMPLETE且日志含FREQUENCY_FOLLOWUP_COMPLETE。

A日志cache.log，完成产物cache_analysis/summary.json和rows.json，日志含CACHE_ANALYSIS_COMPLETE。A失败不会自动修改或重启B，反之亦然。代码与运行证据、结果应保持可追溯。
