# Stage C · Learning long-term tavern decisions

English · [<kbd>简体中文</kbd>](RESULTS.zh-CN.md)

**C1 improves some late-game and Discover choices. Early opening decisions regressed, and buying remains the largest gap to TavernAgent.** C1 now finds 3 of 7 correct refreshes and buys Brann in a position where A1 upgraded. It also gives up 5 of the 17 correct upgrades that A1 found, net. The frozen artifact is the last-layer variant at epoch 7. [C1 checkpoint](policy.pt) · [Training history and hashes](training.json)

## Official TavernBench retest

| Measure | A1 | C1 | Paper TavernAgent |
| --- | ---: | ---: | ---: |
| Play, 30 equally weighted scenarios | 88.22% | 88.41% | 91.44% |
| Play within one second | 86.97% | 87.16% | 90.19% |
| Correct Play answers, 288 items | 229 | 228 | 256 |
| Three targeted scenarios, equal weight | 36.34% | 34.13% | 76.89% |
| N1 · opening on turns 4–7 | 10/29 | 7/29 | 24/29 |
| N2 · opening from turn 8 | 10/27 | 11/27 | 18/27 |
| D4 · long-term choice | 6/16 | 6/16 | 13/16 |
| ↳ Actual Discover prompts within D4 | 3/8 | 4/8 | 6/8 |
| D1 · hero | 3/8 | 3/8 | 2/8 |
| D2 · trinket | 4/8 | 5/8 | 1/8 |

N1 lost three correct answers. N2 gained five and lost four. D4 gained one Discover and lost one hero-power choice. The gain on eight-item D2 carries more weight per answer than a change on 29-item N1, which explains why Play rose while the number correct fell. The other 25 scenarios gave identical A1 and C1 answers. The 80 rule-execution items are excluded from Play under the paper protocol. Local timing uses one CPU inference thread. TavernAgent timing uses released records. [All 40 scenarios](tavernbench/scenarios.csv) · [Item records](tavernbench/items.jsonl) · [Official scoring results](tavernbench/summary.json)

| Best opening according to the official label | Items | A1 correct | C1 correct | Paper correct |
| --- | ---: | ---: | ---: | ---: |
| Buy the offered card (23 minions and 7 Tavern spells) | 30 | 3 | 3 | 28 |
| Upgrade | 19 | 17 | 12 | 13 |
| Refresh | 7 | 0 | 3 | 1 |

Across 56 openings, C1 picked 37 upgrades, 7 buys and 12 refreshes. A1 picked 49, 7 and 0. C1 still upgraded on 22 of the 30 best-buy items and refreshed on another five. Averaged over all 56 items, the difference between the official continuation placement of the chosen and best action fell from 0.452 places for A1 to 0.369 for C1. TavernAgent scored 0.156. Most of the gain in placement came from late openings, where the gap dropped from 0.561 to 0.342. In early openings it rose from 0.349 to 0.395. [Each opening and its continuation placements](tavernbench/strategy.csv)

| Item | What changed from A1 to C1 | Official continuation mean, A1 → C1 |
| --- | --- | ---: |
| N2-017, turn 8 | C1 buys Brann Bronzebeard. A1 spent 10 gold upgrading. The paper also buys Brann. | 2.672 → 2.359 |
| N2-022, turn 11 | C1 finds the winning refresh. A1 upgrades and the paper buys. | 4.000 → 3.430 |
| N1-011, turn 4 | A1 correctly buys Nerubian Deathswarmer. C1 and the paper upgrade. | 2.281 → 2.797 |
| D4-005, turn 5 | C1 and the paper discover Treasure Parrot. A1 picks Tasty Lobster. | 1.958 → 1.260 |
| D4-010, turn 6 | A1 and the paper choose Frostwolf Fervor. C1 chooses Spirit Swap. | 1.240 → 1.604 |

These placements come from the official label generator. D4 contains eight Discovers, four trinkets, two Choose One prompts and two hero-power choices. [All 16 long-term choices](tavernbench/long-term-choices.csv)

## Unseen simulator decisions

Training used 9,193 states from 3,072 games and 808,896 simulated branches. The validation and test sets each used 320 more games. Over 957 test decisions, C1's mean placement loss relative to the best offered option fell by 0.045 places. The paired 95% bootstrap interval, resampling source games, was [−0.074, −0.018]. The native bots played all continuations. This measures action quality when those bots take over. [Independent test](synthetic-test.json)

| Mean placement loss, lower is better | A1 | C1 | C1 − A1, paired 95% interval |
| --- | ---: | ---: | ---: |
| Early openings | 0.250 | 0.267 | +0.017 [−0.009, +0.046] |
| Late openings | 0.284 | 0.184 | −0.099 [−0.167, −0.042] |
| Discover | 0.233 | 0.178 | −0.054 [−0.098, −0.013] |

## Full games from turn one

Each model controlled the same seat in 256 paired games per opponent condition. Against seven scripted bots, C1's top-four rate rose slightly while its first-place rate fell. Against boards drawn by turn from 11 held-out NetEase replays (131 observed boards), both rates fell. The two paired intervals on mean placement include zero. The board test measures play against reconstructed opponents in the simulator. With no demonstrated whole-game improvement, A1 remains the reference policy and C1 is a specialist training experiment. [Paired game records](full-game-pairs.jsonl) · [Full-game estimates](full-games.json)

| Opponents | A1 mean / top four / first | C1 mean / top four / first | Mean difference, C1 − A1, paired 95% interval |
| --- | ---: | ---: | ---: |
| Built-in bots | 2.965 / 82.4% / 24.6% | 3.051 / 83.6% / 20.3% | +0.086 [−0.172, +0.340] |
| Held-out replay boards | 6.141 / 14.5% / 0.4% | 6.199 / 12.5% / 0.0% | +0.059 [−0.145, +0.262] |

## How a decision became a training example

1. Start an eight-player game in TavernGym patch 36.6.3 with a 50-action turn cap. The native bot plays each seat. Sample up to three decisions per game, one opening in turns 4–7, one opening from turn 8, and a naturally occurring Discover with at least two choices.
2. In an opening, offer ending the turn, refreshing, upgrading, and buying one available minion. The offered minion is drawn at random or selected for highest visible attack plus health with equal probability. For a Discover, keep every legal choice.
3. Copy the same state for each option. Force only the first action, then let the native bot take over until that seat's final placement is known. Each option gets the same 24 random futures for training and 48 for validation or test. The network sees its seat's observation and legal actions. Hidden game state is used by the simulator to play the continuations.
4. Convert average placements into a soft target. An option with better placement gets more probability, with temperature 0.35. Fine-tune A1 using cross-entropy on offered actions. Two KL terms encourage it to retain its original policy on the full legal action set and on 6,560 decisions sampled from A1 playing its own games. This stage distills Monte Carlo returns into an existing PPO policy.
5. Compare updating just the action heads with also updating the final Transformer layer. Train each for 12 epochs. For each variant, retain the epoch with the lowest validation placement regret, weighted equally across the three decision types. Regret measures how many places were lost relative to the best offered action under the same simulated continuations. Prefer a variant within 0.15 places of A1 on 128 separate scripted validation games. If neither qualifies, retain the lowest-regret variant for comparison.
6. Freeze the checkpoint and record its SHA-256. Evaluate on new source games, the fixed official paper split, and full eight-player games. All decisions from a source game stay in the same split. The previous A1 benchmark identified the skills to target. Official prompts, states, labels and paper answers were excluded from training and model selection.

## Reproduce

From the repository root, use the Python environment installed by the [project setup](../../README.md). Training and full-game evaluation use CUDA. Benchmark inference uses a single CPU inference thread.

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
& $py -X utf8 scripts/generate_long_term_decisions.py
& $py -X utf8 scripts/train_long_term.py
& $py -X utf8 scripts/compare_long_term.py
& $py -X utf8 scripts/check_long_term_games.py
```

Generation resumes from completed shards under the local stage cache. The official paper comparison uses the authors' released answers. The 18 short-horizon scenarios use the same 256-combat adapter for both local models. Seven more scenarios use engine facts or combat prediction. These 25 scenarios do not measure the effect of the network update. [Official benchmark](https://github.com/MCG-NJU/AutoTavern/tree/fb61201a557ddd36a411cf44aac51ce4d9b606ce/tavernbench) · [Paper, section 7](https://arxiv.org/html/2610.33845v1#S7)
