# TavernBench · Frozen policies versus the paper's TavernAgent

English · [<kbd>简体中文</kbd>](README.zh-CN.md)

On the paper's fixed evaluation split, **A1 with one-step combat lookahead scored 88.22% Play**, versus **91.44%** when the official grader rescored the released TavernAgent answers. The biggest gap was choosing the first action of a turn. A1 solved 20 of 56 strategic decisions and TavernAgent solved 42. All three local checkpoints were already frozen before this evaluation on December 1, 2026. [Official evaluation set](https://github.com/MCG-NJU/AutoTavern/tree/fb61201a557ddd36a411cf44aac51ce4d9b606ce/tavernbench/data/eval) · [Paper, section 7 and table 4](https://arxiv.org/html/2610.33845v1#S7)

## Category scores

| Metric | A1 | Released TavernAgent |
| --- | ---: | ---: |
| Play, equal weight per scenario | 88.22% | 91.44% |
| Play with a one-second deadline | 86.97% | 90.19% |
| Combat | 100.0% | 100.0% |
| Positioning | 100.0% | 97.5% |
| Action ordering | 92.5% | 100.0% |
| Target selection | 97.5% | 97.5% |
| Selection, D1–D5 | 65.0% | 63.75% |
| Strategy | **35.76%** | **74.71%** |
| Purchases, E3 | 100.0% | 100.0% |
| One-on-one combat, R2 | 100.0% | 100.0% |
| Ten rule-execution scenarios | Excluded | Omitted in table 4 |

Of 368 items, 288 belong to 30 play scenarios. A1 got 229 items right and TavernAgent got 256. The official metric averages the 30 scenario accuracies equally. The remaining 80 rule-execution questions have no policy interface in the paper. Following table 4, we exclude them, even though the released reference file also contains rule outputs. Warm A1 inference and its adapter took a median 0.018 s on this machine. The median among the 288 released play rows is 0.034 s (paper table 4 reports 0.03 s). Three A1 purchase questions exceeded one second. Timings depend on hardware and adapter implementation. [Scenario counts](scenarios.csv) · [Summary](summary.json)

## What generated the answers?

- **Five long-term scenarios, 88 items.** A1's value head ranks the hero starting states in D1. Its policy ranks the offered first actions in D2, D4, N1 and N2. A1 solved 33 and the released agent solved 58. This accounts for 25 of the 27 net additional correct answers in the reference.
- **Eighteen next-combat decisions, 144 items.** Execute each offered option on a copy and simulate 256 independently seeded combats per candidate, sharing the sampling stream across options. Pick the highest win probability. This yielded 140/144 versus 142/144 in the reference. A separate A1 network-only run on those same candidates solved 34/144, including 7/40 positioning and 0/8 purchase questions. This ablation uses the value head for arrangements and the policy for offered action sequences.
- **Seven combat-fact scenarios, 56 items.** Compute outcomes using the simulator and use the engine's board-count/tier precedence for first attacker. Both systems solved 56/56. The raw policy has no corresponding combat-fact outputs.

The simulator-based answers are shared across checkpoints. The reference uses the paper's released answers, since original policy weights and the complete adapter were not released. Near-tied options can switch under a finite combat budget. Labels and reference answers are read for grading after predictions are written. [Evaluator](../../scripts/evaluate_tavernbench.py) · [Pinned revisions, data and model hashes](protocol.json)

## What the strategic errors look like

Across N1 and N2, A1 upgraded 49 times and bought 7 times. It never refreshed or ended the turn. Official optimal first actions were 19 upgrades, 30 buys and 7 refreshes. A1 upgraded on 27 of the 30 buy-labeled questions and missed all 7 refresh-labeled questions. These are decisions among four offered actions in selected scenes. They do not measure unconditional upgrade frequency in full games. [Strategy choices and rollout labels](strategy.csv)

| Item | A1 chose | Paper agent and label | Official continuation mean placement for A1's choice → labeled choice |
| --- | --- | --- | ---: |
| N1-001, turn 4 | Upgrade for 5 gold | Buy Wandering Willbreaker | 2.844 → 2.156 |
| N1-007, turn 5 | Buy Bronze Warden | Upgrade for 7 gold | 2.281 → 1.883 |
| N2-006, turn 8 | Upgrade for 10 gold | Buy Charging Czarina | 7.453 → 4.227 |
| D4-005, turn 5 | Discover Tasty Lobster | Discover Treasure Parrot | 1.958 → 1.260 |

These continuation values come from the benchmark label rollouts using its continuation policy. No A1 full-game counterfactual was run. Most narrow scenarios have only eight items. One item changes the displayed accuracy by 12.5 percentage points.

## Correct answers in every play scenario

| Scenario | Decision | Items | A1 with simulator | Paper | A1 network only |
| --- | --- | ---: | ---: | ---: | ---: |
| N1 | Opening action, turns 4–7 | 29 | 10 | 24 | 10 |
| N2 | Opening action, turn 8 onward | 27 | 10 | 18 | 10 |
| D4 | Choice for final placement | 16 | 6 | 13 | 6 |
| D1 | Hero offer | 8 | 3 | 2 | 3 |
| D2 | Trinket offer | 8 | 4 | 1 | 4 |
| D3 | Discover for the next fight | 8 | 8 | 8 | 3 |
| D5 | Card from hand for next combat | 8 | 8 | 8 | 2 |
| E3 | Purchase sequence for next combat | 8 | 8 | 8 | 0 |
| P1 | Best board arrangement | 8 | 8 | 8 | 1 |
| P2 | Taunts and Divine Shields | 8 | 8 | 8 | 1 |
| P3 | Deathrattle and Reborn | 8 | 8 | 8 | 1 |
| P4 | Position against Venomous | 8 | 8 | 7 | 1 |
| P5 | Position against cleave | 8 | 8 | 8 | 3 |
| O1 | Sell timing | 8 | 8 | 8 | 3 |
| O2 | Play triggers | 8 | 8 | 8 | 1 |
| O3 | Spells and minions | 8 | 7 | 8 | 2 |
| O4 | Adjacent Battlecries | 8 | 6 | 8 | 0 |
| O5 | Mixed sequences | 8 | 8 | 8 | 0 |
| T1 | Spell target | 8 | 8 | 8 | 2 |
| T2 | Activate target | 8 | 8 | 8 | 3 |
| T3 | Hero Power target | 8 | 8 | 8 | 4 |
| T4 | Magnetic target | 8 | 8 | 8 | 1 |
| T5 | Minion to sell | 8 | 7 | 7 | 6 |
| R2 | One-on-one fight | 8 | 8 | 8 | — |
| B1 | First attacker | 8 | 8 | 8 | — |
| B2 | Deterministic combat outcome | 8 | 8 | 8 | — |
| B3 | Win/tie/loss probabilities | 8 | 8 | 8 | — |
| B4 | Expected incoming damage | 8 | 8 | 8 | — |
| B5 | Lethal risk | 8 | 8 | 8 | — |
| B6 | Start-of-combat effects and odds | 8 | 8 | 8 | — |

R1, R3–R7, E1, E2, E4 and E5 are the ten excluded rule scenarios. [All 368 item IDs, submitted choices and correctness](items.jsonl)

## Other frozen checkpoints

| Checkpoint | Play | Early strategy N1 | Late strategy N2 | Placement-based choice D4 |
| --- | ---: | ---: | ---: | ---: |
| A1 | 88.22% | 10/29 | 10/27 | 6/16 |
| Recorded-board continuation | 88.11% | 8/29 | 11/27 | 6/16 |
| Script-only continuation | 88.43% | 10/29 | 10/27 | 5/16 |

## Reproduce

After the [Windows environment setup](../../README.md), run the evaluator from the repository root. The argument selects a fresh output directory. The primary evaluation uses one CPU inference thread, a fixed independent combat seed salt and the original 36.6.3 simulator. To inspect raw responses open the four `answers-*.jsonl` files next to the results. Model loading, grading and file writing are outside the timed intervals.

```powershell
$stage = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a'
$py = Join-Path $stage '.venv/Scripts/python.exe'
$out = Join-Path $stage ('runs/tavernbench-' + [guid]::NewGuid().ToString('N'))
& $py -X utf8 scripts/evaluate_tavernbench.py --stage $stage --out $out
```
