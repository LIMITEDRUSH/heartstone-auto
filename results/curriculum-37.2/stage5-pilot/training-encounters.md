# Opponents faced during training

[<kbd>简体中文</kbd>](#简体中文)

The observer records lanes 0–7 of the first fresh cohort in each PPO update. It reads the native combat pairing and the learner's turn-stamped scout record for rounds 6–12. A direct injection is attributed to the anonymous training source drawn for that seat and round. Ghost encounters have their own category, since they use a previously eliminated opponent's last board. All strengths are the sum of attack and health across the scouted minions. This describes the changing, stochastic training policy.

Across 1,440 sampled training lobbies, 8,980 of 9,123 reached rounds yielded an actual opponent snapshot. In round nine both B branches faced all 20 available sources. C faced 98 and 104 distinct sources for seeds 19001 and 29003, from 116 available. At round twelve the corresponding actual median opposing strength was 1,643 and 1,296 in B versus 1,836 and 2,406 in C. Each statistic conditions on survival and observed combat. [All arms and rounds](training-encounters.json)

## 简体中文

每支训练的每次更新都取第一个并行批次的前八个大厅。选取只依赖固定位置。每组 30 次更新，计划每支测量 240 个实际训练大厅。训练遇敌记录包含 PPO 剪裁或随机下采样之前完成的整局，逐回合的分母为其中到达该回合的学习席。后期的阵容强度统计受幸存者选择影响。

对每场已经实际发生的战斗，先从引擎读取学习席的配对，再从该回合留下的已侦察阵容读取对方座位和总攻血。脚本、带已知来源的录像注入及幽灵分别计数。每条注入可用训练起始种子、批内大厅编号、席位、实际回合、抽样回合与源库顺序复算。受手牌、英雄效果和战前操作影响，实际战斗阵容的总攻血可以与注入时不同。每回合独立给牌；相邻两回合抽中同一个席位并不保证属于同一源局。

学习席淘汰时，部分并行环境会先重置再返回终局奖励。对于可能结束招募的动作，保留原生状态副本，必要时仅在副本上重放最后一次动作与原生脚本步骤，核对学习席终局名次。若结算只保留了后来回合，或没有可核验的当回合侦察阵容，则把这次到达与缺失的战斗记录分开计数。真实战斗的总攻血只对成功取得的阵容计算。

独立 CPU 冒烟中，三组各八局。用相同种子分别运行带观察器及原始采集器，2,863 次学习席行动、每步待行动掩码、观测、动作、回报及 24 个学习席最终名次全部一致。[三组结构小测](training-encounter-smoke.json) · [轨迹逐步比对](training-encounter-observer-parity.json)

### 30 万次训练后的实采结果

六支各完成 1,920 个完整训练大厅，共 11,520 个。固定抽看的 1,440 局在第 6–12 回合共到达 9,123 次，恢复 8,980 份实际对方阵容，其中 352 次为幽灵。143 次缺少本回合战斗快照（A 为 140 次，B 为 2 次，C 为 1 次）。审计样本未观测到引擎停止、回合上限或战斗截断；A 有 3 局自动重置后缺最后一步完整保护计数。

| 训练对手 | 种子 | 第 7 回合攻血 | 第 8 回合攻血 | 第 9 回合攻血（实际对战数） | 第 12 回合攻血（实际对战数） | 第 9 回合实战来自多少源局 |
|---|---:|---:|---:|---:|---:|---:|
| A 脚本 | 19001 | 80 | 115 | 144（233） | 339.5（170） | — |
| A 脚本 | 29003 | 78.5 | 113.5 | 133（227） | 305.5（170） | — |
| B 原录像库 | 19001 | 88 | 165 | 284（238） | 1,643（124） | 20 / 20 |
| B 原录像库 | 29003 | 88 | 164 | 310（239） | 1,296（117） | 20 / 20 |
| C 合并录像库 | 19001 | 89.5 | 157 | 362（239） | 1,836（114） | 98 / 116 |
| C 合并录像库 | 29003 | 92 | 152 | 303（235） | 2,406（109） | 104 / 116 |

攻血均为实际对手场上随从总攻击力与总生命值之和的中位数。第 9 回合七个对手都收到注入的样本中，平均每桌不同源局数从 B 的 5.89／5.94 提高到 C 的 6.80／6.82，两组种子分别列出。两颗种子在 C 组的注入均覆盖了所有 116 个可抽的第 9 回合源局。该回合 C 的实际对手攻血中位数只在一颗种子上高于 B。到第 12 回合，C 两颗种子的实际对手攻血均高于 B，留在场上的受测模型及对手也更少。

审计样本的 37,317 次席位注入均用原种子、席位、回合和冻结源库独立重算匹配，第 6–12 回合零次使用相邻回合补位。能直接归属当回合源局的 5,711 次实际战斗中，4,255 次对方攻血与所抽快照相同、1,411 次更高、45 次更低。这些数字衡量真实训练遇敌对原始阵容分布的偏移。模型实力的比较见独立终点评估。[第 6–12 回合全表与训练早晚期分布](training-encounters.json)

### 重跑

在仓库根目录使用 Stage A Python。第一条命令重跑 CPU 冒烟及观察器轨迹一致性核验。第二条读取六支各 30 次更新的已提交记录，核验用于实际遇敌归属的抽样，并生成汇总。

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
& $py -B -X utf8 scripts/verify_stage5_pilot_encounters.py smoke
& $py -B -X utf8 scripts/verify_stage5_pilot_encounters.py report
```
