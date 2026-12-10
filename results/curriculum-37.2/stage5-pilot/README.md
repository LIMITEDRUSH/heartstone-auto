# Stage 5 pilot on patch 37.2

[<kbd>简体中文</kbd>](#简体中文)

The pilot asks whether switching from scripted opponents to recorded boards improves placement after 300,000 effective PPO decisions, and whether adding the December 5 training games changes that effect. Each of two Stage 2 policies has three descendants. All six run in fresh eight-player lobbies on build 258741, using the parent simulator fingerprint `6c2afe6701810e7c`. [Input checks](pilot-inputs.json) · [Preregistered evaluation](evaluation-protocol.json)

All six branches completed. On the recorded validation field, expanding the library changed mean placement by +0.266 for seed 19001 and −0.125 for seed 29003. Both paired 95% intervals included zero. One seed improved on the scripted field. The budget ends at this checkpoint, with both seeds and all held-out games retained. [All results and intervals](RESULTS.md)

## 简体中文

从两颗阶段 2 的 300 万次权重分别出发，每颗各训练三个分支。每支只新增 30 万次有效 PPO 决策，合计 180 万。所有席位的上一局阵容都为空，启用正常时空酒馆。此前一般跨局供牌、玩家视角及分段校准的正式验收继续保留在统一实验记录中。

| 分支 | 七席训练对手 | 希望检验的问题 |
|---|---|---|
| A | 引擎内置脚本 | 同样续训、使用本轮终局奖励时的对照 |
| B | 首批 Firestone 训练数据，47 局、391 份阵容 | 使用旧库时模型能学到多少 |
| C | 合并 Firestone 训练数据，232 局、2,014 份阵容 | 换成扩充库后模型能否进一步改善 |

六支均已按固定预算完成，各有 1,920 局完整训练轨迹、30 次采样更新和 120 步 AdamW。合计采集 3,082,634 个学习席决策，1,800,000 个用于 PPO。采样与优化累计约 72.1 分钟。按优化小批次加权的平均 KL 为 0.00158–0.00183，裁剪比例为 1.36%–1.70%。模型在本轮发生了可测的策略更新。首个 1 万次检查点已经历实际进程重启，各支最后两代完整存档以及可单独推理的最终权重位于本机 `.local/share/heartstone-37.2/runs/stage5-firestone-pilot-v1`。[完整权重对账](training-verification.json) · [跨进程恢复](restore-check.json) · [损坏回退测试](fallback-check.json)

跟随原生战斗配对抽查 1,440 个训练大厅，第 9 回合旧录像库的 20 个源局都被两个种子的学习席实际遇到。用合并库时，两个种子分别遇到 98 和 104 个源局，均覆盖了该回合可给牌的 116 个源局中的大部分。两颗模型在 C 组第 9 回合实际对手总攻血中位数为 362 和 303，A 组为 144 和 133。数据说明换库后模型确实面对不同的中期对手。训练中的均名则同时受对手和策略变化影响，需要用独立验证桌判定模型进步。[实际遇敌、幽灵与采样覆盖](training-encounters.md)

C 与 A 的差值衡量在本轮预算下换成合并录像对手的效果。C 与 B 共用七席抽样及注入方法，比较这次扩库的增量。扩库同时改变了样本多样性和对手强度，例如第 9 回合可抽源局从 20 增至 116，阵容总攻血中位数由 299 变为 323。这个比较不能单独确定增加源局数量的因果效应。[按回合的输入分布](pilot-inputs.json)

### 录像验证结果

合并库 C 相对旧库 B，种子 19001 在同一录像验证桌平均落后 0.266 名，种子 29003 平均领先 0.125 名。C 与脚本训练 A 的比较也一负一正，两颗种子共四个预登记比较的 95% 区间全部跨零。19001 的 C 分支在 128 局里有 20 次第八，A 为 6 次，B 为 8 次。C 对 A 的第八率增加 10.94 个百分点，配对 95% 区间为 +3.91 至 +18.75 个百分点。29003 的 C 与 A 同为 14 次第八。这个次要指标提示了一个种子上的尾部风险。[逐策略与成对结果](evaluation-validation.json)

六个子模型在第 7、8 回合均有 128 局进入招募，到达第 9 回合的均至少 127 局。第 7–9 回合招募结束时酒馆等级中位数都为一本。第 9 回合两颗种子的 C 分支攻血中位数分别为 187 和 200，A 分支分别为 179.5 和 157。限制到两模型同局均有快照后，C 减 A 的攻血差中位数分别为 −1 和 +39.5。两颗父模型、六个子模型和脚本在这桌均未夺冠。训练时两颗种子合计，脚本对手组的 3,840 局中有 747 次第一，旧录像组和合并录像组的相同局数中分别只有 7 次、8 次第一。争第一终奖的最高一档很少出现在录像对手训练中。要判定这是不是首要瓶颈，需要把对手难度或奖励作为单一因素另做对照。[训练名次与奖励样本](training-verification.json) · [中期生存及同局阵容差](evaluation-validation.json)

事后逐局核对 19001 的第八名风险。C 第八而 A 未第八的 20 个大厅中，18 个最后一次进入招募在第 9 或第 10 回合（分别为 7 局与 11 局）。反向的 A 第八而 C 未第八有 6 局。可以把下一轮运营诊断聚焦到这个窗口。单个回合的总攻血和升本时间都还不足以断定失败动作。[验证桌逐局文件](evaluation-games/validation/)

脚本桌有一项单种子收益。29003 的 C 分支平均 2.930 名，A、B 均为 3.383 名，各改善 0.453 名，配对 95% 区间为改善 0.047–0.859 名。19001 的 C 平均 3.273 名，对 A、B 的区间均跨零。实际训练中扩库提高了对手来源的多样性，这一变化在本轮尚未带来跨两种子的一致录像桌收益。按预登记方案，六个检查点均保留，未评分的分区继续封存。本轮实验到此结束。[两桌完整指标与区间图](RESULTS.md) · [2,304 次计分的独立复算](paired-verification.json)

主验证桌使用与训练隔离的 40 个 Firestone 源局、336 份阵容，另一桌使用内置脚本。在每桌相同的 128 个新大厅分别测试脚本、两颗父模型和六颗子模型。名次差采用整局配对重采样，负值表示排得更靠前。区间只反映固定对手库、权重与采样方式下的模拟大厅波动。原定正式晋级需要独立同版本考场，实测平均名次至少改善 0.2 名，按源局分组的 95% 区间也须支持改善。本轮保留两颗种子的全部结果。[配对方法及次要指标](evaluation-protocol.json)
