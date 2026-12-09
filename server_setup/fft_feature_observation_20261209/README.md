# 冻结 baseline 的 FFT 特征图观察

读取既有 `frequency_diagnosis_20261209/formal` 的融合前末层 LayerNorm 搜索特征缓存，无新推理、训练或融合干预。两路特征已经在骨干内发生交互，不能当成独立单模态编码器。

- 48 条 LasHeR 训练序列、384 帧，复用旧固定 GT 搜索区域；不是新确认集或官方跟踪测试。
- 每通道 16×16 二维 FFT，保留复数相位，径向 cutoff=0.25 周期/格；高频为原特征减低频。
- 数值检查：低+高重建原特征，低高正交。图中原图按原裁剪代码的边界补零规则重建。
- 以通道 RMS 生成空间热力图，每帧六图共享线性色标，nearest 显示，不独立拉伸。绿色框为 GT。
- 预选按序列名字排序均匀取 12 条，各取最早缓存帧，不依据效果挑图。
- 目标掩膜使用格点中心，过小目标采用最近中心；背景排除 GT 外扩一格区域。
- 指标：各对应通道的空间 Pearson 相关系数再平均；能量比例；目标平均 RMS / 背景平均 RMS。先按序列平均，再等权汇总。
- RMS 不等于目标概率；低相关不等于互补或统计独立；能量高不等于有用。硬截止/周期边界可能产生振铃。不同通道坐标不对齐也可影响相关性解释。

运行环境：服务器 seatrack Python，CPU NumPy/Matplotlib/OpenCV；不占 GPU。输出 protocol、逐帧/逐序列数据、summary、12 张图和总览。

```bash
python run.py --source /nas/liziyan103/seatrack/evaluation_runs/frequency_diagnosis_20261209/formal --output /nas/liziyan103/seatrack/evaluation_runs/fft_feature_observation_20261209/final
```

该输出目录已经使用，禁止直接重复运行覆盖。正式归档见 `汇报/结果/FFT特征图观察_20261209/`。
