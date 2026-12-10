# What the 128-game comparison measures

English · [<kbd>简体中文</kbd>](#简体中文)

The four tested policies occupy seat 0 with the same starting seeds, 32-game batches, release-build board library and keyed draws for the other seven seats. The two original scripted and random baselines came from the side-conversation rerun. The archived replication preserved that configuration. The comparison in this directory changes one simulator setting. It explicitly enables the scheduled Timewarped Tavern. All 128 G1 games observed a pending visit on turn 6, as did all 113 games that reached turn 9. The full serialized rules are in the summary. [Seasonal measurements](summary.json) · [Historical measurements](../../summary.json)

| Policy | Historical mean | With scheduled visits | Top four with visits | Eighth with visits |
|---|---:|---:|---:|---:|
| G1 | 7.297 | 7.180 | 1/128 | 57/128 |
| A1 | 7.438 | 7.172 | 0/128 | 54/128 |
| Native script | 7.422 | 7.094 | 4/128 | 58/128 |
| Uniform legal action | 8.000 | 7.992 | 0/128 | 127/128 |

The paired G1-minus-script placement difference was +0.086, with a seed-bootstrap 95% interval of [−0.141, +0.320]. Lower is better. All 128 seeds reuse the same 116 recorded boards. The interval measures uncertainty over simulation seeds conditional on that library.

## Recruitment and growth measurements

Each compressed JSONL file contains one line per game, in the same order as the placement array. A turn is reached when the learner receives at least one recruitment decision. Board size, tier, gold and attack plus health are read from the native state immediately before an explicit End Turn action. This excludes end-of-turn triggers. A player can leave the game during recruitment, so the summary reports separate counts for reaching the turn and producing an end-turn snapshot. The recorded library captures the end of the first visible combat setup block. Its by-turn medians summarize all available boards and can differ from the particular boards faced in a given game.

For G1, 128, 128 and 113 games reached turns 7, 8 and 9. Its end-turn median attack plus health was 77, 82.5 and 93, respectively. The library medians were 127, 218 and 571 from 10, 10 and 9 boards. Sixty-one G1 games reached turn 10. Effects, combat keywords, health and opponent matchups also affect survival.

Seven normal-pool minions with recurring printed stat gains were specified before running the comparison. Both regular and golden forms count. At tavern tier 3 or higher, the diagnostic records the card in the ordinary shop, whether the native mask permits buying it, whether the policy takes its Buy action, and whether it plays the card from hand. Counts below are games with at least one event. A card in hand may come from another acquisition route, and a hero, tribe or different card may provide growth outside this list. [Card IDs, names and printed effects](summary.json)

| Policy | Reached tier 3 | Saw an example | Legal buy available | Bought an example | Played an example |
|---|---:|---:|---:|---:|---:|
| G1 | 85 | 36 | 1 | 0 | 0 |
| A1 | 122 | 68 | 51 | 10 | 3 |
| Native script | 128 | 89 | 88 | 27 | 31 |
| Random | 72 | 14 | 11 | 3 | 3 |

Only one G1 game gave the policy a legal buy on any of the examples. Assessing its ability to choose a growth card requires a separate test with enough comparable legal choices. Source hero card IDs matched the simulated opponent's hero card ID in 72 of 8,394 checked opponent-seat/turn observations during G1 games. The library inserts boards into already-running simulator seats whose own heroes, health and ongoing effects persist. It supplies an empty hand and counter list for the replay seat at each new injection. The hero comparison uses exact card IDs, so alternate hero forms can also affect this measure.

## Reproduction

Run the following from the repository root with the stage-A Python interpreter and the 37.2 extension installed in its configured directory. For the original partial rules, omit the seasonal flag and choose a fresh output directory to keep the archive intact.

```powershell
& "$env:USERPROFILE/.local/share/heartstone-stage-a/.venv/Scripts/python.exe" -X utf8 scripts/diagnose_recorded_games.py --enable-timewarp --policies G1 A1 script random
```

## 简体中文

修正评测时，G1 在所有到达第 6、9 回合的对局中都实际看到了时空选择。它从历史设置的 7.297 名变成 7.180 名，脚本从 7.422 变成 7.094。两者在新设置上的名次差区间跨过零。这 128 局共用一个 116 阵容的录像库，区间只反映模拟种子的变化。

G1 有 85 局到过三本，36 局在普通商店看见过七张成长代表之一，只有 1 局得到可立即购买的合法选项，无一局买入或从手牌打出。脚本对应为 128、89、88、27、31 局。这个结果支持继续检查升本后还剩多少可支配资源、能否产生可购买的机会和如何使用成长组件。仅凭一次购买机会，无法估计 G1 在有得选时挑卡的能力。

对局指标均取待测席位。进入第 9 回合的 G1 有 113 局，进入第 10 回合的有 61 局。自己阵容在按下结束回合前采样，录像阵容取第一段可见战斗准备结束时的快照，两者存在时点差异。攻血合计也只覆盖战力的一部分。逐局记录、分母、卡表、有效规则和区间均可在本目录复核。[详细结果](summary.json)
