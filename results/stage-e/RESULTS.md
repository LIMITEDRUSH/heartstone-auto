# Reproducing TavernAgent training on one GPU

English · [<kbd>简体中文</kbd>](RESULTS.zh-CN.md)

**C1 has the highest local paper-split Play score at 88.41%, compared with 91.44% for TavernAgent, a difference of 3.03 percentage points.** F1 most closely matches the published optimizer and model dimensions and scores 87.92%. All evaluations here are offline.

## Official benchmark and individual decisions

| Model | Paper-split Play | Play within 1 s | Correct / 288 | Full-set Play | Turns 4–7 / 29 | Later opening / 27 | Long-term choice / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 88.22% | 86.97% | 229 | 86.97% | 10 | 10 | 6 |
| C1 | 88.41% | 87.16% | 228 | 87.30% | 7 | 11 | 6 |
| D1 | 87.72% | 86.47% | 228 | 86.88% | 10 | 11 | 5 |
| E1 | 87.92% | 86.67% | 229 | 87.23% | 10 | 11 | 6 |
| F1 | 87.92% | 86.67% | 229 | 87.23% | 10 | 11 | 6 |
| G1 | 87.49% | 86.24% | 229 | 87.21% | 17 | 6 | 5 |
| Paper TavernAgent | 91.44% | 90.19% | 256 | ≈92% | 24 | 18 | 13 |

| Model | Buy minion / 23 | Buy spell / 7 | Upgrade / 19 | Refresh / 7 | Discover only / 8 | Hero / 8 | Trinket / 8 | Opening placement regret ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 2 | 1 | 17 | 0 | 3 | 3 | 4 | 0.452 |
| C1 | 2 | 1 | 12 | 3 | 4 | 3 | 5 | 0.369 |
| D1 | 3 | 0 | 18 | 0 | 3 | 2 | 4 | 0.441 |
| E1 | 3 | 0 | 18 | 0 | 3 | 2 | 4 | 0.440 |
| F1 | 3 | 0 | 18 | 0 | 3 | 2 | 4 | 0.440 |
| G1 | 12 | 6 | 5 | 0 | 4 | 2 | 3 | 0.350 |
| Paper TavernAgent | 21 | 7 | 13 | 1 | 6 | 2 | 1 | 0.156 |

For 23 openings the best action bought a minion, and for seven it bought a Tavern spell. Each opening offers exactly one purchase candidate. The Discover-only column covers eight of the 16 D4 items. Opening regret is the loss in expected final placement versus the best listed opening. [All paper-split items](../stage-g/tavernbench/items.jsonl) · [Scenario counts](../stage-g/tavernbench/scenarios.csv) · [Opening card and action](../stage-g/tavernbench/strategy.csv) · [Long-term choices](../stage-g/tavernbench/long-term-choices.csv) · [G1 on the full benchmark](../stage-g/full-tavernbench/summary.json) · [G1 per-game results](../stage-g/full-games.json)

**The purchase–upgrade trade-off.** G1 found 18 of 30 best purchases versus 3 for A1. Correct minion buys rose from 2/23 to 12/23 and Tavern spell buys from 1/7 to 6/7. Correct upgrades fell from 17/19 to 5/19. Early openings improved from 10/29 to 17/29 and late openings fell from 10/27 to 6/27. G1 chose 37 buys, 17 upgrades and two refreshes over all 56 openings. TavernAgent chose 35, 18 and three. G1 gets close to the action frequencies and still misses the situations that justify them. The expected placement lost by the chosen action fell from 0.452 to 0.350. The paper agent loses 0.156. [Opening decisions and returns](../stage-g/tavernbench/strategy.csv)

| Official item | D1 choice | G1 choice | Expected placement from the official continuations |
| --- | --- | --- | --- |
| N2-017, turn 8, Brann Bronzebeard | Upgrade | Buy Brann | Upgrade 2.672, buy 2.359. TavernAgent also bought. |
| N1-016, turn 4, Strike Oil | Upgrade | Buy the spell | Upgrade 3.680, buy 2.898. TavernAgent also bought. |
| N1-005, turn 7, Patient Scout | Upgrade | Buy the minion | Upgrade 2.188, buy 2.609. TavernAgent upgraded. |
| N2-022, turn 11, Armor Stash | Upgrade | Upgrade | Upgrade 4.000, refresh 3.430. C1 found the best refresh and TavernAgent bought. |

These figures are estimated means from repeated continuations. An individual game can finish differently.

E1 and F1 gave the same answers on all 288 paper-split Play items. F1 updated its printed-card and rule-text projections during training, but those updates did not change its final decisions on this set.

## Full-game placement and Season 15 transfer

**December 2 correction.** Both 37.2 columns below use the historical partial rules configuration, which disabled the regular turn-6 and turn-9 Timewarped Tavern. The original files remain available to reproduce that configuration. The new evaluation reads the effective rule back from each native environment. [Experiment record](../diagnosis-37.2/README.md)

| Model | 36.6 replay place / top 4 | 36.6 bot place / top 4 | Replay difference vs A1 [95% CI] | 37.2 replay place / top 4 | 37.2 bot place / top 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 6.177 / 13.0% | 3.081 / 81.5% | — | 7.438 / 0.0% | 5.807 / 21.9% |
| C1 | 6.289 / 12.5% | 3.260 / 75.3% | — | 7.422 / 0.0% | 6.229 / 14.1% |
| D1 | 5.974 / 18.5% | 3.010 / 79.9% | -0.203 [-0.396, -0.008] | 7.359 / 0.0% | 5.828 / 20.8% |
| E1 | 6.026 / 16.7% | 3.130 / 77.9% | -0.151 [-0.346, 0.047] | 7.445 / 0.0% | 5.974 / 19.3% |
| F1 | 5.948 / 18.5% | 3.083 / 78.4% | -0.229 [-0.427, -0.026] | 7.484 / 0.8% | 6.047 / 18.2% |
| G1 | 5.971 / 19.3% | 3.341 / 74.0% | -0.206 [-0.422, 0.010] | 7.297 / 0.8% | 5.901 / 17.2% |

D1 improved on A1 by 0.203 places in the original replay exam. On 384 fresh seeds from the same bank the difference was +0.003. Seven client-log game groups gave a difference of −0.125 with an interval crossing zero. The initial advantage did not replicate on fresh seeds. [D1 follow-up records](../stage-d/confirmation.json) · [PPO paired placements](../stage-f/full-games.json)

| Follow-up source | Source groups | Boards | A1 place | D1 place | D1 minus A1 [95% CI] | F1 place | F1 minus A1 [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| netease-hsar | 11 | 131 | 5.990 | 5.992 | 0.003 [-0.206, 0.203] | 6.112 | 0.122 [-0.065, 0.310] |
| client-log | 7 | 61 | 6.760 | 6.635 | -0.125 [-0.255, 0.005] | 6.779 | 0.018 [-0.130, 0.161] |

F1 passed the original 384-seed replay criterion with a placement difference of -0.229 versus A1. On the same follow-up seeds used for D1, the fresh NetEase difference was +0.122 and the client-log difference was +0.018. Neither follow-up interval lies entirely below zero. The initial improvement has not replicated consistently. [F1 follow-up](../stage-f/confirmation.json)

G1 was selected at epoch 16. Validation regret changed from 0.261 for D1 to 0.250. The checkpoint failed the validation criterion, which includes mean placement within +0.20 of D1 on both full-game conditions. [Selection record](../stage-g/selection.json)

On 128 Season 15 games against recorded boards, G1 had the lowest local mean placement at 7.297, with one top-four finish. Its paired difference versus A1 was −0.141 places, with a 95% interval of [−0.297, +0.016]. G1's stronger purchasing decisions have yet to establish an overall playing-strength improvement. [Season 15 paired placements](../patch-37.2/transfer/recorded/summary.json)

## Generated decision test

The 320 held-out source games contributed 957 decisions and 168,384 simulated continuations, 48 per offered action. Lower placement regret is better. Scripted agents complete these continuations. The official strategic labels use an earlier TavernAgent to complete games, so the objectives can rank decisions differently.

| Model | Early opening | Late opening | Discover | Three-type mean |
| --- | ---: | ---: | ---: | ---: |
| A1 | 0.250 | 0.284 | 0.233 | 0.255 |
| C1 | 0.267 | 0.184 | 0.178 | 0.210 |
| D1 | 0.255 | 0.293 | 0.227 | 0.258 |
| E1 | 0.266 | 0.294 | 0.249 | 0.270 |
| F1 | 0.269 | 0.294 | 0.249 | 0.271 |
| G1 | 0.300 | 0.252 | 0.190 | 0.247 |

[Generated-decision results and paired intervals](synthetic-test.json) · [G1 decision test](../stage-g/synthetic-test.json)

## Training volume

| Stage | Updates run | Selected update | All decisions | Decisions at selection | Completed learner games |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1 | 32 | 8 | 265,872 | 66,012 | 1,508 |
| E1 | 24 | 24 | 198,884 | 198,884 | 1,207 |
| F1 | 12 | 4 | 296,084 | 98,657 | 1,822 |

The three PPO stages collected 760,840 new decisions across 4,537 completed learner games. The logs report zero skipped updates, dropped trajectories or rejected trajectories. This includes all checkpoints explored. The decisions-at-selection column counts the portion retained in the selected lineage. G1 separately trained on repeated presentations of 615 generated positions.

## What each policy learned

1. **A1** learned by playing complete eight-seat games on patch 36.6.3.253932. Its 2,635,281 training decisions used four learner seats and four scripted opponents. **C1**, a separate branch, then learned which opening or Discover action led to a better eventual placement in simulated continuations. [A1 training](../stage-a/RESULTS.md) · [C1 training](../stage-c/RESULTS.md)
2. **D1** continued A1 using PPO. The learner saw the shop, hand and board and sampled legal actions. Each of seven opponents received a real visible board for that turn. The learner received a reward at elimination or victory. The weights allocated a larger reward to the step from second to first. The eight local reward values are recorded in the configuration. [D1 weights](../stage-d/policy.pt) · [Configuration](../stage-d/protocol.json)
3. **E1** continued the selected D1. The Transformer increased from four layers of width 192 to eight layers of width 384 with eight attention heads. On 160 saved positions the expansion preserved every greedy action. Training started with the weaker 45% of available boards and used the full distribution from update 13. Reusing a seat's strength percentile on 75% of turns made the same opponent's strength more consistent across a game. [E1 weights](policy.pt) · [Expansion verification](expansion.json) · [Configuration](protocol.json)
4. **F1** continued E1. Cards shared trainable projections of printed stats, tags and hashed TF-IDF rule text in addition to their individual embeddings. This gave a rare card a way to learn from other cards with similar text. The projection was folded into the checkpoint for same-patch play and saved separately for migration. [F1 weights](../stage-f/policy.pt) · [Card projections](../stage-f/card-features.pt) · [Configuration](../stage-f/protocol.json)

5. **G1** started separately from D1. In 3,072 generated training games, a scripted continuation tried each offered action with 24 matched random seeds. A position qualified when one action beat every rival by at least 0.25 places and two paired standard errors. This retained 615 positions. G1 learned their preferred actions while staying close to D1 on ordinary states. Three checkpoints were compared on generated validation choices and two full-game validation conditions. This is a local supervised experiment inspired by the paper's strategic-label filter. [G1 weights](../stage-g/policy.pt) · [Protocol](../stage-g/protocol.json) · [Selection](../stage-g/selection.json)

The original agent and F1 share the 384-wide, eight-layer, eight-head trunk, 245-action interface, terminal placement reward, seven library seats and PPO with a value head and an auxiliary placement predictor. F1 uses a minibatch of 8,192 for one epoch, learning rate 6×10⁻⁶ down to 5×10⁻⁶, γ=1, λ=0.995, clip 0.2 and KL target 0.05. The entropy, value and auxiliary coefficients are 0.002, 0.5 and 0.1. A coefficient of 0.1 anchors the first third of F1 to E1. The card projection and backbone are clipped separately. [Paper, Appendix C](https://arxiv.org/html/2610.33845v1#A3) · [Projection implementation](../../scripts/paper_card_features.py)

F1 has 17,009,714 trainable parameters including the projection. The paper reports about 18 million and about 310 million decisions per stage. Its 23-stage main line used eight H200 GPUs and about 1,900 GPU-hours in total. Here one RTX 4070 Ti trained on the visible boards of 49 recorded games. The source archives label their version 37.0 and the engine replays the supported cards under 36.6.3 rules. The public release omits the original checkpoint, rule-text embeddings, exact placement utility, and libraries containing opponents' hands, hidden counters and turn-by-turn calibration against high-rated humans. These differences limit conclusions about playing strength. [Authors' repository](https://github.com/MCG-NJU/AutoTavern) · [Compute and training details](https://arxiv.org/html/2610.33845v1#A6) · [Opponent dataset](../real-board-downloads/README.md)

## How the comparisons work

The local encoder follows the community trainer's feature layout and action filters. The author's encoding of attachments, the pooled game-wide state and symlog inputs has not been reproduced component by component. In Table 3 the authors report a mean of 2.33 and a 41.5% win rate for TA-23 on their main exam. Direct comparison of that result requires their examination library. [Paper, Section 6](https://arxiv.org/html/2610.33845v1#S6)

- **Selection.** The source-game split contains 49 training games (568 boards), 10 validation games (107 boards) and 11 held-out games (131 boards). Each checkpoint used the same 96 validation seeds per opponent condition. Lowest validation mean placement against recorded boards selected the checkpoint, with first-place rate and then earlier iteration breaking ties. Test seeds, TavernBench answers and 37.2 observations were excluded from gradient updates and selection. The NetEase test source games also appeared in earlier project evaluations. [D1 selection](../stage-d/selection.json) · [E1 selection](selection.json) · [F1 selection](../stage-f/selection.json)
- **Eight-player games.** Every policy played the same 384 held-out seeds against seven replay seats and another 384 against seven native bots. Opponent sampling is keyed to the seed, seat and turn. The promotion rule requires the upper end of a 95% paired bootstrap interval for the difference in mean replay placement versus A1 to be below zero. The intervals describe simulation seeds within a fixed bank. They exclude variation across training runs and real players. Candidate-wise intervals are unadjusted for multiple comparisons. [Placements](../stage-f/placements.json) · [Paired results](../stage-f/full-games.json)
- **TavernBench.** The paper split has 368 items, of which 288 contribute to Play. Each of 30 scenarios has equal weight. Five scenarios use the learned policy or value function. The other 25 share the same simulator adapter across local policies, with 256 combats per option where applicable. The full set has 960 items, 720 contributing to Play. The paper supplies a rounded full-set score and per-item answers for the paper split. [All scenarios](tavernbench/scenarios.csv) · [Item-by-item answers](tavernbench/items.jsonl) · [Full-set score](full-tavernbench/summary.json)
- **Season 15.** The transfer preserves 3,983 card IDs, initializes 304 new IDs from same-type donor cards using their rules and tribes, and remaps changed observation columns. The incoming weights for three new numeric fields start at zero. F1 also applies its learned card projections to the new definitions. Every policy played 192 seeds against bots and 128 against seven seats sampled by turn from 116 observed boards. The new season contributed zero gradient updates. [Transfer code](../../scripts/evaluate_season15_transfer.py) · [Bot exam](../patch-37.2/transfer/summary.json) · [Recorded-board exam](../patch-37.2/transfer/recorded/summary.json)

Eight separate 37.2 NetEase replay streams corroborated 91 of the 116 test boards. The two decoders agreed on the tier of all 91 and on the Resilient flag for all 435 matched minions. These recordings represent overlapping games. The simulator follows the announced return of Timewarped Master Thief, but its offer status remains unresolved. [Replay audit](../patch-37.2/transfer/hsar-cross-check.json) · [Simulator and server evidence](../../simulator/37.2/README.md)

## Reproduce the comparisons

From the repository root, use the [Stage A setup](../../README.md#run-your-first-game-on-windows). For Season 15 also build the [separate 37.2 runtime](../../simulator/37.2/README.md#reproduce-on-windows). The published weights suffice to run TavernBench and both transfer exams. To regenerate training, run the three PPO commands in order in a separate checkout.

```powershell
$py = "$env:USERPROFILE/.local/share/heartstone-stage-a/.venv/Scripts/python.exe"
& $py -X utf8 scripts/train_library_ppo.py
& $py -X utf8 scripts/train_library_ppo.py --full
& $py -X utf8 scripts/train_library_ppo.py --card-features
& $py -X utf8 scripts/compare_long_term.py --library-ppo
& $py -X utf8 scripts/check_full_tavernbench.py
& $py -X utf8 scripts/confirm_ppo_placement.py
& $py -X utf8 scripts/confirm_ppo_placement.py --candidate F1
& $py -X utf8 scripts/evaluate_season15_transfer.py
& $py -X utf8 scripts/evaluate_season15_transfer.py --observed-boards
```

To repeat G1, generate the [Stage C continuation splits](../stage-c/RESULTS.md) first, then run `scripts/train_decision_specialist.py`. Grade it with `scripts/compare_long_term.py --specialist` and `scripts/check_full_tavernbench.py --specialist`. Add `--names G1` to either Season 15 exam. The generated decision test for the PPO series is `scripts/check_ppo_decisions.py`.
