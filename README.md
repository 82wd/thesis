# SEATrack 频段融合实验（不使用 SS）

分支：`experiment/frequency-fusion`。

本分支验证师兄的第二个想法：**在未加 SS 的 SEATrack 基线上，用 RGB 与红外的不同频段组合替代最终特征相加，观察是否改善跟踪。** 第一步采用固定权重、无需训练的即插即用融合。

**完整实现、公式、配置参数与运行说明：[README_FREQUENCY_FUSION.md](SEATrack-main/README_FREQUENCY_FUSION.md)。**

## 本分支做了什么

- 在两路最后的搜索特征上做二维 FFT，按径向频率分为低频和高频，组合后逆变换回空间域，再送入原预测头。
- 新增四组频段实验配置，均设置 `MODEL.SS.ENABLED: false` 和 `TRAIN.SS_WEIGHT: 0`。
- 保留原始相加及等权对照，支持两种相反的模态频段组合。
- 无新增可学习参数，默认截止频率为 0.25 周期/token；频段组合的输出倍率为 2，幅值影响需单独分析。
- 评测时显式指定 checkpoint，避免默认加载其他实验权重。

旧 SS 代码和配置保留用于历史追溯；本分支的四组频段配置不启用 SS。关闭 SS 配置并不能消除已训练权重中的 SS 影响，**必须使用确认未加 SS 的基线权重**。

## 实验分组

| 配置 | 用途 |
|---|---|
| `rgbt_freq_baseline` | 原始 SEATrack 特征相加，基线 |
| `rgbt_freq_equal` | 等权对照，与原始相加精确一致 |
| `rgbt_freq_rgb_low` | RGB 低频＋红外高频 |
| `rgbt_freq_ir_low` | 红外低频＋RGB 高频 |

四组应先使用同一份无 SS 权重、相同数据及计分协议评测。先核验 baseline/equal 的轨迹一致性，再比较两种频段组合。

## 开始运行

环境安装见 [原项目说明](SEATrack-main/README.md)。先配置本机项目路径和评测器中的数据集路径，然后从仓库根目录执行：

```bash
cd SEATrack-main
export SEATRACK_CHECKPOINT=/absolute/path/to/non_ss/SEATrack_ep0060.pth.tar
CUDA_VISIBLE_DEVICES=0 python RGBT_workspace/test_rgbt_mgpus.py \
  --script_name seatrack --yaml_name rgbt_freq_baseline \
  --dataset_name LasHeR --mode sequential --num_gpus 1 \
  --variants freq_baseline
```

其他组同时更换 `--yaml_name` 与 `--variants`，使用独立的新输出目录。该命令生成跟踪轨迹，指标还需按统一协议计分。参数说明、训练入口与注意事项见 [频段融合实验 README](SEATrack-main/README_FREQUENCY_FUSION.md)。

## 验证状态

2026-11-16：15 项 CPU 测试通过，覆盖频段选择、FFT 梯度、等权一致性、骨干权重兼容及原 SS 回归。**尚未进行本分支的 CUDA 试跑和完整 benchmark 评测，暂无精度提升结论。**

```bash
# 在 SEATrack-main 目录执行
python -m unittest discover -s tests -v
```

## 代码与文档入口

- [频段融合模块](SEATrack-main/lib/models/layers/frequency_fusion.py)
- [模型接入位置](SEATrack-main/lib/models/seatrack/vit_ci.py)
- [实验配置目录](SEATrack-main/experiments/seatrack/)
- [频段融合测试](SEATrack-main/tests/test_frequency_fusion.py)
- [项目文档与历史实验导航](PROJECT_GUIDE.md)：原总 README 的文档索引与历史进展。
- [实验日志](seatrack/实验日志.md)：历史实验记录；此前频段观察不等于本分支新实现的评测结果。


## 实验动机

### 简述
baseline在末层混合的时候使用的是rgb和红外的特征直接相加的方式，也就是默认高低频的权重都是1，但是rgb和红外实际上在频段特征上可能存在不同，而高低频的比重更改可能对此有所帮助，原先忽视了这一特征
周飞师兄说的是空域上面的模态差异太大，直接融合会有很多干扰

### 依据
 [分别提取低频全局和高频局部，通过损失促进低频相关 高频保留差异，并分别融合,证明不同频率成分可以承担不同共享/互补关系](论文/2211.14461v2.pdf)
 [观察到目标内部不必要的高频波动和边界高频不足。分别用自适应低通、高通等操作改善特征，证明选择性处理频率特征可能改善判别和定位](论文/2408.12879v1.pdf)

 ### 验证实验
 1. 四分量
  在baseline中，$F_R=R_L+R_H,F_T=T_L+T_H$，分别指代rgb高低频，红外高低频
  baseline将这两种直接相加，而我选择了两类干预方式
  1. 分别将其中一个分量✖️1 0.75 0.5 0，共计4*4-3=13种情况
    然后观察目标附近响应与背景最强响应的差值，预测框IoU，整体 RMS 匹配后，变化是否仍存在（因为改变这四项之中任意一项都有可能导致整体变小，这里就是乘上一个系数，然后整体保持不变）
    **结果：**减弱RGB高频损失最大；减弱RGB低频、红外高频总体也会退步；只有适度减弱红外低频出现小幅改善
    | 被减弱的分量 | 保留75% | 保留50% | 完全删除 |
    |---|---:|---:|---:|
    | RGB低频 | 0.75201 | 0.74996 | 0.73175 |
    | RGB高频 | 0.75003 | 0.74237 | **0.70778** |
    | 红外低频 | 0.75462 | **0.75579** | 0.75235 |
    | 红外高频 | 0.75199 | 0.75075 | 0.74651 |
    原始相加是0.75275
    **这说明：**RGB高频对实验很重要，低频也有作用 但是目前只能得出这些东西是有影响的，还不能得出是正面还是负面影响

### 观察实验
- 特征图level
参考论文：[CDDFuse，CVPR 2023](论文/2211.14461v2.pdf)
对此论文的部分**解读**：
将两路特征分成共同特征B+各自细节D两部分，这两部分分开学习 分别融合
分为两个阶段：分解——分成B，D两部分，然后通过训练使得D的相关性趋于零（既然是独有的细节，那就最好不要太相似），依此得出特征图level
            融合


**实验：**


先做fft变化得到的特征图，也就是各自的总体特征、高频、低频特征。
目标：看看高低频特征是否能提供不同的目标线索

[结果说明](readme/基础fft特征图实验说明与观察.md)


[结果图](pictures/overview.jpg)


在当前 baseline 的末层特征中，我们观察到低频具有较高的跨模态相关性，而高频差异更明显、目标与背景的激活对比更强。这说明不同频段具有不同的表示性质，为分别分析和处理提供了依据；是否构成有效互补，还需要结合任务表现验证。
