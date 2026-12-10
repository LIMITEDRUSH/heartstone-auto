# When does upgrading the tavern help?

[<kbd>简体中文</kbd>](#简体中文)

This frozen-policy experiment compares two legal actions from the same saved decision. One action upgrades the tavern. The other is the policy's highest-scoring legal alternative. Each branch is then played to its final placement. A second paired comparison gives each branch the same short shopping and board-management assistance. [Six-million-decision comparison](../direct-full-from-zero/EVALUATION.md) · [Statistical protocol](statistics-protocol.json)

The experiment completed 4,032 continuations from 336 decisions in 48 shared lobbies. Immediate upgrading cost seed 19001 an estimated 0.324 places across the three futures. For seed 29003, which normally upgraded for free on turn six, deferring that action changed mean placement by 0.000 in that window. Short shopping assistance increased deployment of newly available minions for 29003. Its placement benefit remains uncertain. [Results and examples](RESULTS.md) · [Independent verification](independent-verification.json)

## 简体中文

48 个共同大厅产生 336 个可升本局面，四种走法和三组后续随机性共得到 4,032 个终局。19001 在这些局面立即升本，平均名次落后 0.324 [0.097, 0.553]。只看两组重设的后续随机性，落后幅度降至 0.194 [−0.031, 0.410]。29003 在自己通常免费升本的第 6 回合先走另一手，144 条续局全部在当回合或下一回合完成升级，平均名次差为 0.000 [−0.160, +0.153]。买怪换阵辅助增加了它将新本数随从留在场上的次数，整局名次收益仍有不确定性。[完整结果和代表局面](RESULTS.zh-CN.md) · [独立复核](independent-verification.json) · [随从轨迹核验](recruit-trace-audit.json)

![两颗冻结模型在不同回合立即升本所产生的配对名次差及其区间](upgrade-by-window.png)

在同一套完整首局规则和等距终局名次奖励下使用两颗 600 万次权重。48 个新大厅均在训练与既有主考场之外，七席对手来自已隔离的 Firestone 验证库。每颗模型在自己的自然轨迹上产生决策点。先复制动作前的完整环境、对手抽样与动作过滤状态，再从同一局面走四条路线。[输入与大厅隔离核验](input-audit.json)

| 分叉第一步 | 随后仍由模型操作 | 开启短时辅助 |
|---|---|---|
| 现在升本 | 此后可以继续升本或做其他事 | 当回合剩余行动和下一回合可辅助买、卖、出牌 |
| 现在留本 | 执行模型评分最高的合法非升级动作，此后可随时升本 | 当回合剩余行动和下一回合使用相同辅助 |

在纯模型的两臂比较，问的是“按这颗模型后续实际会走的路线，现在点升本平均值多少名”。在相同分叉下再比较开启辅助前后的变化，可以检验这套买怪换阵方法是否对刚升本的局面特别有用。若两臂都受益，则提示辅助改善了共同的运营环节。若辅助未显示差异，要结合它实际改了哪些动作、估计区间有多宽来解释。

复测分别覆盖前 3 回合、第 4–5 回合付费、第 6–8 回合付费和第 4–8 回合免费的窗口。原 600 万主考场中，29003 在录像桌 256 局的首次主动升本全在第 6 回合。在 1–3 回合强制升本，检验的是这颗最终模型在早期**可以**按下按钮时提前升本的后果。曾经在 1–3 回合自然升本的是它的 300 万检查点。[各里程碑的升本行为](../direct-full-from-zero/README.md)

每个局面用三组共同后续随机性配对。汇总时先在局面内平均，再在原始模拟大厅内平均，以大厅为单位估计区间。每个大厅在不同回合可遇到多个录像来源，固定验证库共 40 个源局。所报告的区间限于这批模型、规则与对手库。[分析定义和示例选择原则](statistics-protocol.json)
