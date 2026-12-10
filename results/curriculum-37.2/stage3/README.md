# Stage 3 player-view verification

[简体中文](#简体中文)

On build 258741, two frozen 3M Stage 2 policies completed a common-view test against native scripted opponents. Both kept zero rejected and out-of-mask actions with reduced opponent memory. Raw client option menus and Mission text templates support part of the model input. Exact enemy tooltip values, pre-combat timing for the additional counters and full client action-mask parity remain open. [Paired verification](verification.json) · [Client fields](replay-fields.json) · [Client options](action-offers.json)

## 简体中文

### 训练分区的客户端证据

只解码已冻结的 47 个 Firestone 普通单排训练源。391 份已验收阵容全部重新匹配，包含 1,839 个随从实例。每份都能定位到第一次攻击前的对方阵容，并在更早的战斗触发前记录中匹配同序卡牌、金色、攻血和关键词。附着数、盾层数和使命数值不在这项早晚快照匹配的字段内。模拟器在招募结束时保存阵容，对阵双方在战后获得彼此的历史副本。[原始字段复核](replay-fields.json) · [原生视角干预](../visibility-audit.json)

| 字段 | 已核实 | 仍待验证 |
|---|---|---|
| 历史对手的使命状态和进度 | 161 个使命实例分属 19 种卡牌形态。每个实例的对手 PLAY 数据包都有脚本数值字段 1。13 种形态共 75 个实例的客户端英文卡面具有“剩余数”模板，其中 48 个实例的脚本数值 1 与卡牌默认值不同。官方卡表也列出了以剩余次数表示的使命。[版本卡表](https://hearthstone.blizzard.com/en-us/news/24316976/) · [按卡统计](replay-fields.json) | 敌方随从悬停画面的实时数值、完成状态和观察时点，以及各牌数值到引擎进度的映射。现有证据未覆盖客户端对敌方展示这些字段的精度。 |
| 生命、圣盾和附着效果 | 可见生命等于包内生命减已受伤害，1 个实例出现非零伤害。243 个实例明确具有圣盾关键词。原生附着计数包含磁力、黑暗之赐等效果脚本，`shield_hits` 还可表示多层护盾。[逐字段计数](replay-fields.json) | 对手场上能否显示或从玩家已见事件重建精确最大生命、盾层数、各类附着总数。 |
| 合法动作 | 47 局共 12,160 个客户端 Options 菜单，每个都有刷新和冻结按钮，结束招募的原始选项均为无错误状态。刷新无错误 9,562 次、有错误 2,598 次。发现等 Choices 单列 918 次，购买和出售的部分根选项还需指定目标。[原生菜单分类](action-offers.json) | 将同一可见招募状态、待选项与目标逐一映射到 245 个原生动作。现行模拟器每回合限 50 个动作，模型另有防循环过滤。原生掩码在测试中接受动作，只说明它和原生结算一致。 |

### 同一视角的成对复测

在相同的 16 个新全员首局大厅，由两颗 300 万权重各跑原视角和精简视角，另测同场脚本。精简视角只改历史对手阵容的五列。最大生命取可见当前生命，附着数、盾次数、使命进行中标志和进度置零。圣盾关键词、卡牌身份、攻血、自己可见的牌和原生合法掩码照常传入。用相同 CPU FP32 贪心推理，五组共 80 局，22,501 次待测动作均合法。逐局校对初始大厅并核验与阶段 1、2 训练大厅和上轮两个 256 局考场的种子无重合。[方案](protocol.json) · [逐项复核](verification.json)

| 训练种子 | 原视角均名 | 精简视角均名 | 精简减原视角及配对 95% 区间 | 原视角下至少一列受影响的决策 |
|---|---:|---:|---:|---:|
| 19001 | 3.375 | 3.3125 | −0.0625 [−0.250, +0.125] | 4,990 / 5,362 |
| 29003 | 3.375 | 3.250 | −0.125 [−0.375, 0.000] | 4,350 / 4,617 |

同场脚本均名为 4.625。两个视角的名次逐局相同的分别有 13/16、15/16。该诊断确认冻结策略能在共同的精简表示下完成整局。16 厅的差异区间仍容许多种效应，也未预设等效界值，因此无法判定两个视角的棋力等效。这轮没有更新权重。[逐局结果与区间](paired.json)

完整玩家视角验收仍需核实历史敌方字段与同状态动作掩码。优先拿已有开发来源中能看到敌方使命悬停和战斗开始时点的普通对局画面，对照同局客户端事件。如果字段无法由玩家获得，可以采用已跑通的删减表示，届时按课程约定进行输入适配短训及验收。独立考场的录像继续封存。

### 重跑

在仓库根目录使用现有训练环境。下面的命令将重新生成的记录写入临时目录，并在最后复核配对结果。

```powershell
$stage3Py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$stage3Out = Join-Path $env:TEMP 'heartstone-stage3-reproduction'
$stage3Xml = 'E:/Downloads/Firestone-37.2-68-XML'
& $stage3Py -B -X utf8 scripts/check_stage3_common_view.py --out $stage3Out
& $stage3Py -B -X utf8 scripts/check_stage3_replay_view.py --xml $stage3Xml --out "$stage3Out/replay-fields.json"
& $stage3Py -B -X utf8 scripts/check_stage3_action_offers.py --xml $stage3Xml --out "$stage3Out/action-offers.json"
& $stage3Py -B -X utf8 scripts/verify_stage3_common_view.py --directory $stage3Out
```
