# Stage 1 · 37.2 simulator-only PPO

English · [<kbd>简体中文</kbd>](#简体中文)

The learner plays seat 0 against seven native scripted seats. Every rollout starts with eight empty previous warbands and enables the regular Timewarped Tavern. The 310,000,000 target counts decisions actually admitted to PPO on this 37.2 branch, including the 3,000,000-decision checkpoint that passed the previous evaluation. The matching AdamW state was restored at update 300. Each update samples 10,000 decisions after computing advantages on complete episodes. Collected learner actions, admitted decisions and completed games are tracked separately. The original learning rate stays fixed at 0.00042073578595317726. [Protocol](protocol.json) · [Progress and measured throughput](progress.json) · [Supervisor state](supervision.json)

The two-stage startup test advanced to 3,010,000, exited, restored the model and optimizer tensors in a new process, and advanced to 3,020,000. The supervisor saves recovery checkpoints every 100,000 decisions and retains both policy and optimizer files at 10M, 30M, 100M and 310M. At each milestone a separate process compares the checkpoint with the original 3M policy and the native script on paired seeds. The native exam, the 11-source local exam and the separately held-out Firestone games use distinct seed ranges outside the full training schedule. These estimates describe simulated opponents. [Trainer](../../scripts/train_stage1_scale.py) · [Supervisor](../../scripts/run_stage1_scale.py) · [Evaluation](../../scripts/evaluate_stage1_scale.py)

## 简体中文

本轮对齐论文一个后期阶段的决策预算。沿用已验收的 37.2 纯脚本 300 万次模型、同一网络以及优化器一阶和二阶矩。基线阶段已采集 4,084,944 次学习席操作，其中 3,000,000 次用于 PPO。旧版 A1 和其他分支的决策单列。每个验收点观察完整对局名次、前四、尾部名次和第 7–9 回合成长。正式服争议卡的供牌规则仍有限制，本轮仅运行已经通过双构建核验的全员首局。论文使用了不同规模的网络、分阶段的目标和经真人校准的对手，本轮单独测量扩大纯脚本训练预算的收益。[原 300 万检查点](../diagnosis-37.2/promoted/model.json) · [首局规则核验](../diagnosis-37.2/cold-start/parity.json) · [论文训练阶段](https://arxiv.org/html/2610.33845v1#A3)

四局录像库的小对照在用户调整优先级后暂停。优化器与权重在 66 次更新后一并写入独立目录，该分支采集 762,185 次操作，其中 660,000 次用于 PPO，优化器已执行 198 步。恢复文件 SHA-256 为 `ed076461275e6d47ccf81daaad9f2a20079ae9f9eb24a7702cce83798d18964a`。已固定的 100 万次比较尚未完成。[来源与原实验设计](../diagnosis-37.2/opponents/intake-experiment.md)
