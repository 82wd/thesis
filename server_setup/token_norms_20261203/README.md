# Baseline patch token 范数诊断

目的：先验证独立 baseline 是否存在明显偏离主体分布的高范数 patch，再判断 register 机制解释是否适用。没有预设异常必然存在。

入口：`analyze.py`。通过 forward hook 只读提取 12 个 block 的输出，分别统计 RGB/TIR 和模板64/search256个 token。另记录最终 LayerNorm 后两模态输出。无 CLS、register、SS、频域融合、token 裁剪，无参数更新。

历史基线：读取旧评测 `checkpoint_used.json`，严格匹配 SHA256 并严格加载 state_dict。历史 RGB-T ep60 是验证后 LoRA 已合并权重，模型 eval 前将 MergedLinear 标记 merged，避免再次添加 LoRA。

采样：seed=20261203，从 LasHeR testingset 目录排序后随机选24条序列，每条随机选8个有效相邻GT帧对。首帧固定模板，搜索区域由上一帧GT裁剪，无随机增强。无效首帧序列记录并跳过，不补选。因此是 GT 居中输入诊断，不是闭环跟踪评测，不报告SR/MSR；相邻帧相关性也不等于192张独立图像。

运行示例（服务器）：

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 /nas/liziyan103/anaconda3/envs/seatrack/bin/python -u analyze.py \
  --code /nas/liziyan103/seatrack/training_runs/20261202_register_recovery/l6/code \
  --manifest /nas/liziyan103/seatrack/SEATrack/RGBT_workspace/self_rgbt_ep0060/checkpoint_used.json \
  --data /nas/liziyan103/seatrack/datasets/lasher/testingset \
  --output /nas/liziyan103/seatrack/evaluation_runs/token_norms_20261203/results
```

输出目录必须不存在，避免覆盖旧结果。重新运行使用新的目录。GPU编号只是首次启动选择，重跑前重新检查共享显存。

输出：
- `token_norms.npz`：pre_ln[sample,layer,modality,token]；post_ln[sample,modality,token]。
- `samples.json`：序列名、1起始帧号、上一帧GT框。
- `summary.json`：权重身份、协议、样本数、分位数、逐样本max/median及相对中位数倍数统计。
- `norm_distribution.png`：末层归一化前后范数分布，分模态与区域，纵轴对数。
- `norm_by_layer.png`：逐层原始范数中位数、逐样本max/median的中位数。
- `extreme_search_maps.png`：按末层搜索max/median选取每模态最极端两例，展示原始搜索crop及第4/8/12层范数。色标独立，跨层比较须看数字；这是有意挑选的极端例，不是随机示例。

`ratio > 2/3/5/10` 仅为描述性阈值，不是异常检测的既定判据。主体尺度高不等于少数token异常。分布尾部、热力图及跨样本一致性需要联合判断；范数异常本身也不能证明有害或承担全局计算。
