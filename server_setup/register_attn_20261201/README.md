# 第六层 register 扩大 attention 训练范围对照

目的：检验原PEFT范围是否限制模型对新增register的适应。保留四个register、前六层之后插入、SS/频域关闭、训练RG=0，额外训练从0编号block 6..11的原QKV投影、attention输出投影和norm1权重/偏置。原MLP、norm2、patch embedding、预测头及前六层原权重继续冻结；现有LoRA/HMoE/AMG/register继续训练。

- 新配置 `rgbt_register_l6_attn`；`rgbt_register_l6_attn_guidance`仅预留同权重RG推理入口。
- `TRAIN.ATTENTION_FINETUNE`默认关闭，旧配置的优化器行为不变。开启时使用独立参数组：原PEFT参数4e-4，新增解冻权重4e-5；沿用同一调度器。
- LoRA构造器冻结的QKV基础权重会被明确重新开放。保持原验证后合并LoRA的checkpoint约定；专项测试验证预测往返与优化器恢复后继续更新。
- 服务器独立目录 `/nas/liziyan103/seatrack/training_runs/20261201_register_attn`，tmux `register_attn_20261201`；旧 `20261130_register_l6` 继续运行，不覆盖或恢复其训练权重。
- 克隆旧第六层实验的实际代码，只覆盖配置定义、优化器范围与测试；模型/数据/累积/Trainer实现保持一致。新旧实际YAML除新增训练范围及其学习率设置外完全一致。
- 正式训练重新使用同一OSTrack初始化、seed0、60轮；microbatch4×累积8，有效batch32，训练/验证各60000样本/轮，训练1875次更新/轮。训练workers2，验证workers0、timeout0，每5轮验证和保存。
- 允许共享GPU，要求空闲显存≥10000MiB，优先剩余最多者，10秒复查；本进程显存分配上限为整卡28%。不终止其他任务。
- 先真实入口导入预检和CPU回归，再GPU短测64训练/16验证样本、2次更新。确认register和解冻QKV/proj/norm1确实更新，代表性冻结参数保持不变，且保存非空权重；正式训练重新初始化，不加载短测权重。
- 异常立即停止，旧输出不覆盖、不无限重试。此轮不自动运行全量跟踪评测，训练IoU不代表全量SR/MSR。

首次部署：`python3 server_setup/register_attn_20261201/deploy.py`，仅可用于不存在的新实验目录。

查询：

```bash
/Users/lzy/.local/bin/nwpu-ssh -o BatchMode=yes 'cat /nas/liziyan103/seatrack/training_runs/20261201_register_attn/status; tail -n 4 /nas/liziyan103/seatrack/training_runs/20261201_register_attn/queue.log'
```

证据文件：`manifest.json`、`tests.log`、`smoke_parameter_scope.json`、`smoke_result.json`、`parameter_scope.json`、`train.log`。正式checkpoint位于 `full/checkpoints/rgbt_register_l6_attn/`。`WAITING_GPU`、`SMOKE`、`TRAINING`及`TRAIN_COMPLETE`分别表示等待、短测、正式训练、训练完成；各阶段须结合日志和进程核验。

## 现场快照（2026-12-01 14:21 北京时间）

24项CPU测试通过（42.026秒），真实入口导入检查通过。实际参数组：PEFT共639396个、LR4e-4；新解冻attention/norm1共14183424个、LR4e-5，总可训练14822820个。默认开关关闭时原PEFT范围保持不变。

GPU1短测64训练/16验证样本及2次更新通过。register最大更新0.0008005537；抽查基础QKV/proj/norm1权重变化约8.005e-5，代表性冻结参数变化0；峰值分配2649.29MiB、保留2720MiB。检查前先解除验证时的LoRA合并；冻结QKV抽查使用无LoRA的block4，避免浮点合并往返误差。

14:19开始正式60轮训练，从原OSTrack初始化独立开始，日志确认无匹配恢复checkpoint。14:21核验GPU1环境、PID551814存活，实际日志连续推进400→480→560/15000微批次（第1轮），状态 `TRAINING GPU=1`。原第六层PEFT任务仍在GPU3进行第15轮验证。当前没有正式训练完成/全量跟踪精度结果。

完整快照、实际参数名、短测更新、初始化和日志证据见 [training_evidence.json](training_evidence.json)。tmux `register_attn_20261201`窗口0训练、窗口1 `progress`监控。此为带时间快照，后续实时查询，不根据时间流逝推断任务完成。
