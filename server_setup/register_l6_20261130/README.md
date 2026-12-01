# Register 插入深度对照：2026-11-30

目的：检验 12 层 SEATrack 中，register 从前 9 层之后提前到前 6 层之后，是否改善跟踪。

唯一模型设置变化为 `REGISTER.INSERT_LAYER: 9 → 6`（从 0 编号的 block 6 输入处，即前 6 层完成后）。保留 4 个共享初始 register、原 PEFT 范围、SS/频域关闭、训练 RG=0。旧实验配置和结果不覆盖。

## 训练与部署

- 本地配置：`rgbt_register_l6.yaml`、`rgbt_register_l6_guidance.yaml`；后者只预留同权重 RG 评测入口，本次不自动启动 RG 评测。
- 服务器独立目录：`/nas/liziyan103/seatrack/training_runs/20261130_register_l6`。
- 复制已完成的 `20261123_register/code`，保留其已验证的数据帧索引、梯度累积和验证加载适配；模型和优化器实现不改。
- 从旧实验同一 OSTrack 初始化文件重新训练；核对 SHA256，不加载旧 register、smoke 或 SS 权重。
- seed=0；microbatch=4 × 累积8次，有效 batch=32；训练/验证各60000样本/轮；训练1875次更新/轮、60轮；训练workers=2，验证workers=0、timeout=0；每5轮验证和保存。
- `prepare.py` 断言实际部署配置仅改变插入位置，并记录来源、配置和关键代码哈希。
- CPU 回归测试通过后，`run_queue.py` 在 tmux `register_l6_20261130` 按可用显存选择GPU，允许与其他任务共享；要求空闲显存≥10000MiB，优先选剩余显存最多的卡，利用率仅用于排序，不作为排除条件；10秒复查后启动，不终止其他任务。
- 先独立 smoke：64训练/16验证样本、1轮、2次优化器更新，确认 register 更新及 checkpoint；之后正式训练重新初始化，不加载 smoke 权重。内存上限沿用旧实验的整卡28%。
- 遇错误停止，不自动无限重试。部署脚本拒绝覆盖已存在的实验目录；队列有排他锁，输出文件使用独占创建。

本机首次部署：`python3 server_setup/register_l6_20261130/deploy.py`。已经部署时不可重复运行；先读服务器状态。

## 验证与查询

新增 `tests/test_register_insertion.py` 验证真实12层路径：前6层无register、后6层有register；两模态长度一致；HMoE不混入register；预测头保持空间网格；关闭register时更换插入位置不改变结果。

```bash
/Users/lzy/.local/bin/nwpu-ssh -o BatchMode=yes 'cat /nas/liziyan103/seatrack/training_runs/20261130_register_l6/status; tail -n 5 /nas/liziyan103/seatrack/training_runs/20261130_register_l6/queue.log'
```

主要证据：`manifest.json`、`tests.log`、`queue.log`、`status`、`gpu.json`、`smoke_result.json`、`smoke.log`、`train.log`。正式权重位于 `full/checkpoints/rgbt_register_l6/`。

`WAITING_GPU` 是排队，不是训练中；`SMOKE` 是短测，不是正式训练；`TRAIN_COMPLETE` 还需结合训练完成日志和非空ep60 checkpoint确认，亦不代表全量跟踪评测完成。

## 现场快照（2026-11-30 14:10 北京时间）

上传、准备及配置/初始化一致性核对完成。服务器21项CPU回归测试通过（32.257秒）。tmux会话存在，队列PID4069500存活，状态为 `WAITING_GPU`；全部GPU有其他计算进程，GPU短测及正式训练尚未开始，未生成train.log。队列每30秒查询空闲资源，10秒复查后才启动。此为带时间快照，后续必须重新查询，不能据时间流逝认定训练已启动。

完整配置、关键文件哈希和核验结果见 [deployment_evidence.json](deployment_evidence.json)。

## 历史现场快照（2026-11-30 22:03 北京时间）

17:30获得GPU0，但短测尚未进入训练即失败：实验目录 `queue.py` 遮蔽标准库queue，导致PyTorch导入失败。CPU回归从code目录执行，未覆盖真实入口的sys.path。已修复为 `run_queue.py`，旧失败脚本/日志等保存在服务器 `attempt1_import_shadow/`，补充并通过 `train.py --preflight`（从实际入口确认标准库queue和PyTorch2.2.2可导入）。部署入口现会先运行此检查。

22:03核验恢复队列PID3332597存活，状态 `WAITING_GPU`。模型/优化器/训练配置和初始化未改，关键源码哈希一致；未额外解冻参数。GPU短测尚未完成，无smoke_result.json、无正式train.log/权重。证据：[recovery_evidence.json](recovery_evidence.json)。此条覆盖14:10的运行态快照。

`recover_import_shadow.py` 是本次一次性恢复脚本：归档失败证据、改名、导入预检、恢复tmux队列；拒绝重复归档，不可无检查重复执行。

## 最新现场快照（2026-11-30 22:16 北京时间）

用户明确允许共享GPU，已通过 `enable_shared_gpu.py` 切换为按可用显存选卡，不再等待完全空闲。要求空闲显存≥10000MiB，优先选剩余最多的卡，10秒复查；保留本进程28%整卡显存上限。旧等待脚本/日志/status归档于服务器 `policy_before_sharing/`，未停止其他任务。

GPU3在22:06开始短测，64训练/16验证样本通过；register最大参数更新0.0008005323，峰值分配2406.83MiB、保留2484MiB；短测ep1权重非空。22:08开始独立正式60轮训练；22:16核验PID3362709存活、GPU环境为3，实际日志连续推进80→160→240→320/15000微批次（第1轮），状态 `TRAINING GPU=3`。正式训练尚未完成，未开始全量跟踪评测。

tmux窗口0 `shared_launcher`、窗口1 `progress`。`tmux attach -t register_l6_20261130` 后按Ctrl+B再按1查看监控，Ctrl+B再按D离开。模型/优化器/数据源码哈希与来源一致，实际配置仍仅将插入位置9改为6，训练预算及初始化一致。

完整证据：[shared_gpu_training_evidence.json](shared_gpu_training_evidence.json)。本快照覆盖上方等待状态；后续必须重新查询日志，不按时间推断训练完成。
