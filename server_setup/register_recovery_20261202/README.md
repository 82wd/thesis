# 两组 register 训练恢复（2026-12-02）

两组旧任务均因DataLoader等待180秒超时退出。原日志和checkpoint保留，恢复使用独立目录 `/nas/liziyan103/seatrack/training_runs/20261202_register_recovery`。

| 子目录 | 模型/训练范围 | 正式初始化 |
|---|---|---|
| `l6` | 前六层后插入4个register，原PEFT | 旧正式ep15，接着训练第16轮至60轮 |
| `attn` | 同一插入点，额外训练后六层QKV/proj/norm1 | 原OSTrack，重新训练1～60轮；旧任务无正式断点 |

训练样本/验证样本各60000/轮，有效batch32（micro4×累积8）、学习率、模型和训练范围保持不变。原组未保存的第16轮需要重做；扩大组旧3轮无法恢复，不拿smoke权重冒充正式断点。

改动：

- 训练worker仍为2，但跨轮复用，保留帧索引和标注缓存，超时从180秒调整为1800秒；验证仍单进程、timeout0，验证周期仍每5轮。
- LasHeR标注按序列缓存，返回tensor克隆防止调用方修改缓存。图片缓存保存原始JPEG字节，路径按源路径哈希；两组共享服务器本地 `/tmp/seatrack_liziyan103_register_cache_20261202`，总预留上限8GiB，系统剩余空间低于32GiB时旁路。不删除旧数据或其他用户文件。数据集按只读使用，缓存不负责同步源文件修改。
- 图片缓存未命中仍从NAS读取；缓存不能保证消除共享存储拥堵，只有实际日志能证明加速。训练worker持久化改变其随机数连续方式，恢复不是旧任务逐位复现；采样策略、样本量和seed0保持一致。
- 每轮都保存，不再等第5轮。保存前切eval合并LoRA，原子写入后恢复原模式；checkpoint增加合并状态、调度器和主进程RNG信息，兼容原RGB-T预测加载约定。旧ep15无完整RNG状态，worker RNG亦不能逐位恢复。
- 每组先独立两轮短测：每轮64训练样本，第2轮验证16样本；确认第1轮无验证时也保存可恢复的合并checkpoint，且优化器恢复成功。正式训练不加载短测权重。
- 允许共享GPU，优先显存至少10000MiB且利用率较低的卡；尽可能两组使用不同卡，保留整卡28%进程分配上限。异常停止，不无限自动重试。

首次部署：`python3 server_setup/register_recovery_20261202/deploy.py`。拒绝覆盖已存在的恢复目录。

会话：`register_recovery_l6_20261202`、`register_recovery_attn_20261202`；各窗口0训练、窗口1监控。现场证据见 `manifest.json`、`tests.log`、各子目录的 `smoke_result.json`、`train.log`、`status` 和 `full/checkpoints`。训练IoU不代表全量SR/MSR；此入口不自动启动全量评测。

恢复接手注意（2026-12-02）：目录已准备，禁止再次运行首次deploy。初始prepare曾覆盖恢复快照的参考YAML，启动前须将其另存为`_recovery.yaml`，并从旧来源恢复参考YAML；实际train与monitor配置均使用`_recovery`后缀。最新runtime在首次迭代前启用persistent_workers，避免PyTorch构造后普通属性赋值报错。CPU回归预期29项，未实际通过前不可启动dispatcher。原始payload哈希保留，修正后的文件另记effective_payload_sha256。

当前接续入口为服务器tmux `register_recovery_continue_20261202`，读取 `continuation_status.json` 和 `continuation.log`。它等待本次CPU测试，最终OK且29项通过后才启动run_jobs；超时1800秒或失败停止。现场状态见 `recovery_evidence.json`；测试等待不代表正式训练已开始。
