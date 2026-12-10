# Season 15 training and evaluation record

English · [<kbd>简体中文</kbd>](#简体中文)

## Local replay intake, December 2

The second training-bank release contains four independent source games and 28 visible boards. Two previously unassigned spectator fragments yielded one setup each on turns 5, 8 and 9. The raw client connection logs establish the game identities across reconnects. Each of the 19 minions matches its pre-trigger template by card, effective stats, golden status and visible keywords in order. The opponent's visible board confirms the numbered positions. Current server-only hotfix revision, hidden counters, original opponent hand and opponent rating are unavailable. The validation bank still has one game and the final examiner retains all 11 reserved source games. [Source identities and capture timing](opponents/v2/source-identity.json) · [Training bank v2](opponents/v2/train.json) · [Matched experiment](opponents/intake-experiment.md)

The audit replayed the six native Power logs and compared file inventories from the game installation, Documents HSAng folder, Roaming HSAng folder and prior local archive, in that order. The installation had 11 unique target-version solo HSAR streams. Nine cover 101 snapshots belonging to reserved games, including seven additional snapshots from a partially overlapping game. The final two streams duplicate the entire original training bank. The other three folders contributed zero target streams. The archived eight-stream validation of 91 setups describes an earlier inventory. [File and overlap counts](opponents/local-intake-20261202.json) · [Original eight-stream comparison](../patch-37.2/transfer/hsar-cross-check.json) · [External source permission drafts](opponents/export-requests.md)

## Released checkpoint

**The 3M-decision pure-script training arm passed the independent cold-start simulator criteria.** Both arms started from the same transferred A1 and each used 3,000,000 PPO decisions in 900 optimizer steps. The locked winner averaged **6.466** against seven recorded-board seats over 384 fresh seeds and **3.266** against seven native bots. The mixed arm averaged 6.503 and 4.190 respectively. On recorded boards the matched difference (mixed minus pure script) was +0.036 [−0.120, +0.193]. No first-place finish occurred for either trained policy on that exam. [Download the selected policy](promoted/policy.pt) · [Model fingerprint](promoted/model.json) · [Validation lock](matched-v2/locked-selection.json) · [Sealed verdict](matched-v2/sealed/verdict.json) · [Per-seed data and comparisons](matched-v2/sealed)

| Policy in seat 0 | Recorded mean place ↓ | Top 4 | 7th | 8th | Reached turn 10 | Native bot mean place ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native script | 7.138 | 5 | 105 | 186 | 166 | 4.391 |
| Frozen A1 | 7.206 | 6 | 106 | 195 | 169 | 5.661 |
| D1 | 7.112 | 3 | 138 | 158 | 190 | 5.888 |
| G1 | 7.201 | 5 | 105 | 195 | 192 | 5.932 |
| Mixed opponents, 3M | 6.503 | 20 | 91 | 104 | 291 | 4.190 |
| **Script opponents, 3M** | **6.466** | **30** | **107** | **100** | **296** | **3.266** |

All counts are out of 384. The winner gained 0.734 places against G1 [0.596, 0.870], 0.740 against A1 [0.589, 0.893], 0.646 against D1 [0.503, 0.789] and 0.672 against the native script [0.523, 0.828] on the recorded-board exam. The numbers of games reaching turns 8, 9 and 10 were 384, 370 and 296, compared with 383, 350 and 192 for G1. Their end-of-recruitment attack-plus-health medians on turns 7–9 were 97/125/187 and 81/88/98. The new policy's median tier stayed at 2 through turn 9. Many of its gains came before the final rounds.

An independent CPU review recomputed the statistics from 12 sealed and 20 validation trace files, repeated the paired intervals with a second bootstrap seed, recovered all 116 frozen setups from their original source games and checked the native first-lobby seeds for overlap. The reviewer reproduced the promotion decision. [Independent verification](matched-v2/independent-verification.json)

On the paper patch's official TavernBench, back-transferring the locked policy yielded 87.23% main-split Play, against 88.22% for A1, 87.49% for G1 and 91.44% for the paper agent. This isolates a tradeoff: full games improved while correct upgrades on the old strategic prompts fell to 4/19 (A1 17/19). Matched minion purchases were 10/23 (A1 2/23). All 3,983 old card IDs matched and a round trip of A1 reproduced its outputs on all 120 policy-scored full-split tasks. [TavernBench per-decision report](tavernbench/RESULTS.zh-CN.md)

The released checkpoint also completed the local simulator entry point on the demonstration seed fixed in the earlier smoke test. It took 463 legal actions and finished fourth; the lobby ended on turn 17. This single game verifies the local control path. [Action trace](cold-start/offline-sim/promoted-2570311451.json)

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
& $py -X utf8 scripts/play_battlegrounds.py sim --patch 37.2 --checkpoint results/diagnosis-37.2/promoted/policy.pt --seed 2570311451 --seat 0 --device cpu
```

## Question and scope

Can a small PPO policy learn to survive the middle game from terminal placement rewards against a mixture of native bots and observed opponent boards? The primary outcome is final placement in complete simulated lobbies. The December 2 study uses client build 37.2.0.258741. The original A1 averaged 3.061 against seven native bots on 512 held-out paper-patch games. Its paired advantage over a native bot was 1.422 places. [A1 acceptance test](../stage-a/holdout/summary.json)

## Evidence and corrections

- The two historical baselines were first measured in a side conversation. Replaying the initial examiner reproduced all 128 frozen G1 placements, the native script baseline and the random legal-action baseline. They averaged 7.297, 7.422 and 8.000. G1 minus script was −0.125 places, with paired 95% interval [−0.305, +0.055]. The effective native rules disabled the regular Timewarped Tavern when the caller supplied the old partial rules dictionary. This affects the original six-policy transfer comparison. [Historical diagnostic and per-game traces](summary.json)
- With the seasonal mechanic enabled, the same 128 seeds yielded **G1 7.180 (1 top four), A1 7.172 (0), script 7.094 (4), random 7.992 (0)**. G1 minus script was +0.086 places [−0.141, +0.320]. All 128 G1 games saw the turn-6 shop and all 113 reaching turn 9 saw the major shop. G1's turn 7–9 attack plus health rose to 77, 82.5 and 93. Its turn-9 median tier was 3. Seven growth representatives appeared in an ordinary shop at tier 3 or above in 36 games, with just one game offering a legal purchase. Sixty-seven games ended by turn 9. [Corrected rules, per-policy records and paired differences](cold-start/corrected-comparison/summary.json)
- On that historical setup G1 had a median seven minions from turn 5 and held zero unspent gold at the median. Its turn 7–9 end-of-recruitment attack plus health medians were 70, 74 and 84.5. The source library had 127, 218 and 571 at those turns. Eighty of 128 G1 games ended by turn 9. These medians describe different sets of survivors at two capture points. In 57 games G1 reached tier 3. Among seven prespecified recurring-growth examples, at least one appeared in the ordinary shop in 18 games and was legally purchasable in one. There were zero purchases. This gives little evidence about the quality of G1's choices *when it could afford one*. [Instrumentation and candidate cards](../../scripts/diagnose_recorded_games.py)
- G1's original transfer involved zero 37.2 gradient updates. It averaged 5.971 on 384 held-out games in the older simulator. The engine, card vocabulary and opponent bank changed together in the transfer. The three later PPO experiments used 760,840 decisions across all candidates. A1 itself used 2,635,281. G1 inherited the selected D1 update 8 with 66,012 additional PPO decisions, then trained on 615 filtered examples from scripted continuations. E1 and F1 were a separate branch. F1's selected checkpoint saw 98,657 new decisions with mean logged KL 0.0000125. The mean over its full 12 updates was 0.000005, and all reported clipping fractions were zero. [Audit rebuilt from checkpoints and logs](training-audit.json)
- Against A1, G1 improved benchmark minion purchases from 2/23 to 12/23 while correct upgrades fell from 17/19 to 5/19. Comparing the specialist directly with its D1 parent gives purchases 3/23 to 12/23 and upgrades 18/19 to 5/19. Its selected epoch failed the full-game validation tolerance. An earlier intervention forcing the level curve in another policy **worsened** placement by 0.547, with paired 95% interval [0.324, 0.770]. [G1 selection](../stage-g/selection.json) · [Level-curve intervention](../stage-b/leveling-probe.json)
- The paper reports TA-23 at 2.33 mean placement, 41.5% first and 89.0% top four on its main calibrated exam. On its harder exam these were 3.28, 23.8% and 73.2%. Each row used 24,576 simulated games per exam. The paper's later training stage covered approximately 310 million decisions. Our board bank captures visible opponents independently by turn. The simulated seats keep their own hero and health, and recorded hand contents and persistent hidden counters are unavailable. These conditions prevent a numerical head-to-head with the published agent. [Paper, Table 3 and training method](https://arxiv.org/html/2610.33845v1#S6.T3)

## Matched experiment

1. Reconstruct the 116 historical exam boards and reserve their 11 entire source games. This excludes seven additional boards from a partially overlapping game. Two subsequent games yielded 25 training boards cross-checked against separate decoder outputs. A fresh hero selection marks a separate validation game with nine boards, one per turn on turns 2–10. Two fragments remain quarantined. Only anonymous card states and source group keys are released. [Source ledger and file hashes](opponents/provenance.json)
2. Keep the unrestricted 37.2 training gate on hold pending the live Major-shop eligibility of BG34_Treasure_902. In the independent cold-start experiment, every lane must start a new lobby, all eight players must have empty previous warbands and PPO may consume only those complete first episodes. The card needs a prior warband. A paired two-build check with an eligible positive control verifies the narrowed scope. Enable the ordinary Timewarped Tavern explicitly and inspect the actual native setting. [Release gate](../patch-37.2/dec02-training-gate.json)
3. Transfer the same A1 weights for both arms. Use seven native bots for the control and four native bots plus three recorded-board seats for the mixed arm. Sample the central half of the existing within-turn strength ordering, rounding outward on small strata. With two source games this can retain both boards. Hold reward, architecture, optimizer recipe, rate and evaluation inference constant. Count exactly 10,000 decisions per update with full-episode advantage estimates. Keep per-update metrics, model hashes and the optimizer checkpoint. Monitor KL, clipping and throughput. [Training driver](../../scripts/train_mixed_opponents.py)
4. Use seed 131000000 and 128 games for validation in each of two settings, native bots and held-out boards. Inspect the curve at 100,000 and 1,000,000 decisions, with 1,000,000 and 3,000,000 as candidate budgets. The default schedule continues to both budgets while the data and optimizer checks are healthy. Select the lowest validation mean recorded placement among candidates within 0.20 places of A1 on the scripted validation. Break ties by top four and then smaller budget. Retain both arms at the selected budget for the paired comparison. [Evaluation driver](../../scripts/evaluate_mixed_opponents.py)
5. After locking weights, replay 384 fresh seed-matched games per condition from seed 132000000. Report script, frozen A1, existing exam leader, candidate and same-budget control. For promotion, the upper paired 95% bound in the recorded examiner must be below zero against every reference policy, and the native upper bound against A1 must stay within +0.20. Report top four, 7th and 8th place, recruit-turn survival, tier, board size and attack plus health. The interval describes simulation randomness on this source bank. One validation source and one training seed per arm limit inference across source populations and training seeds.

The corrected reference sweep gives D1 the lowest observed mean among the six existing checkpoints (7.156). Its interval against A1 crosses zero. Both D1 and G1 remain reference policies. If all candidates fail the scripted validation tolerance, preserve the sealed seeds and retain the best diagnostic checkpoint for validation-only analysis. The present validation bank supplies the same visible warband to all seven replay seats in a turn. It has one board each on turns 2–10 and uses the nearest available turn outside that range. All 25 training boards survived the central-half filter. [Corrected six-model sweep](transfer-timewarp/recorded/summary.json) · [Independent sampler and return audit](cold-start/independent-audit.json)

**Validation amendment at 100,000 decisions, before the first eligible checkpoint.** The original single-source examiner put all references in eighth place in 124–127 of 128 games. We tested the proposed cause on the existing diagnostic seeds of the larger bank. Making seven seats receive the same draw, with no change to the script, card pool or marginal draw rule, moved the script from 7.094 to 7.938. The paired difference was +0.844 [0.664, 1.031]. It reached turn 10 in 57 shared-draw games versus 49 independent-draw games. The ranking penalty did not require earlier elimination. The original validation results are retained as a stress test. For model selection, validation v2 gives the one observed warband to one fixed seat and uses native bots in the remaining six; the pure native tolerance, candidates, training, 11-source final exam and sealed seeds stay fixed. The primary validation outcome is still full-game placement. This mixed examiner estimates a different opponent distribution from the final exam. [Original curve](matched/validation/contrasts-recorded-curve-100000.json) · [Opponent correlation intervention](opponent-ablation/summary.json)

The small A1 architecture uses linear placement rewards, discount 1.0, GAE lambda 0.995, one epoch, minibatches of 4,096 and a constant learning rate of 0.000420736. A separate CPU implementation reproduced 968 advantages and returns to within 0.000000088. The first 20,000 decisions per arm covered 192 completed learner games each. Serialized optimizer states after resuming had the configured learning rate in both arms. [Serialized configuration and committed learning curve](cold-start/training/summary.json) · [Full configuration](cold-start/training/protocol.json)

## What changed by one million decisions

On the amended 128-game validation, A1 averaged 5.758, script-trained PPO 4.375 and mixed-trained PPO 4.898. Their top-four rates were 22.7%, 56.2% and 40.6%. Script-trained minus A1 was −1.383 [−1.781, −0.984]. Mixed minus script-trained was +0.523 [0.125, 0.914]. Their turn-9 median tiers were 5, 2 and 1 and their median attack plus health was 101, 175 and 129 respectively. These results justified continuing both arms to the prespecified 3M budget. [Validation contrasts](matched-v2/validation/contrasts-one-recorded-curve-1000000.json)

An independent 128-pair CPU intervention forced just the first **free** tier-1 upgrade in the frozen 1M mixed policy. Every pair reached the intervention at turn 6, with identical state and original action before branching. Mean placement changed from 4.992 to 5.117, a difference of +0.125 [−0.125, +0.375]. More games bought a tier-2 minion by turn 9 (2 to 128), while fewer reached turn 10 (115 to 109). Separate traces show the low-tier policy gaining stats through full-board missions and the Timewarped Tavern. One of 48 diagnostic games exhibited a second application of a Dark Gift bonus when a copied Magnetic minion attached to its host. The local behavior was reproduced from a cloned state. Live evidence for that specific interaction is unavailable. [Free-upgrade experiment](free-upgrade/summary.json) · [Per-card mechanism audit](cold-start/growth-audit/FINDINGS.zh-CN.md)

## 简体中文

**本轮晋级的是纯脚本对手续训 300 万次的模型。** 在 384 组封存种子、七席独立抽取真人录像阵容的本地考场里，它平均第 **6.466**，G1 第 **7.201**，配对提高 **0.734 名**（95% 区间 0.596–0.870）。G1 前四 5 局、第八 195 局，新模型前四 30 局、第八 100 局。新模型在第 9 回合攻血中位数从 G1 的 98 提到 187，活到第 10 回合的局数从 192 增至 296。两组各训 300 万次，混合组在封存场平均 6.503，和纯脚本组的差异区间跨零。换到七席原生脚本，新模型平均第 **3.266**。这些数据覆盖本地模拟器，尚无该权重的正式服天梯名次。[模型权重](promoted/policy.pt) · [封存验收和置信区间](matched-v2/sealed/verdict.json) · [整局和训练量](cold-start/training/summary.json)

旧版官方 TavernBench 主集上，新模型为 **87.23%**，论文为 **91.44%**。应当购买指定随从时，新模型答对 10/23，论文为 21/23；应当升本时，新模型答对 4/19，论文为 13/19。下一轮值得检验升本后买到、实际使用成长随从并持续变强的决策。[主集和全集的逐项对照](tavernbench/RESULTS.zh-CN.md)

开启第 6、9 回合的时空酒馆后，仍用原先 128 组种子，G1 平均第 **7.180** 名，脚本第 **7.094** 名，G1 减脚本的配对区间为 **[−0.141, +0.320]**。G1 有 1 局前四，脚本有 4 局。G1 第 9 回合酒馆中位数变为三本，阵容总攻血为 93，67/128 局在第 9 回合或之前结束。两套只差争议卡供牌开关的引擎，在全员没有上局阵容的限定实验中，64 组配对首局、7,511 个决策前状态得到相同结果。携带上局阵容的阳性对照则观测到了两套规则的差别。完整正式服卡池的验收仍在等待证据。[正确开关下的逐局记录](cold-start/corrected-comparison/summary.json) · [双构建验收](cold-start/parity.json)

**选模修订。** 新选模库每回合只有一张阵容快照，给七席各发一份会让它们互打时经常打平。只在较大的既有考场里改变抽取方式，就使同一个脚本从 7.094 名降到 7.938 名，而且它活到第 10 回合的局数反而增加。10 万次诊断后、任何候选检查点产生前，选模改为一席使用这份录像、六席使用原生脚本。最终验收继续从 11 个历史来源中逐回合独立抽取七席，使用封存的新种子。[同一脚本的配对干预](opponent-ablation/summary.json)

100 万次续训时，混合组在第 9 回合的酒馆中位数甚至只有一本。另用 128 组新种子做干预，只强制该模型在升级免费时升一次二本。两边的局面在分叉前逐局一致。提前获得二本使第 9 回合前买过二本随从的局数从 2 提到 128，但前四从 52 局降到 44 局，平均名次从 4.992 变为 5.117，差异区间跨零。免费升本会改变下一次商店的牌池；这一局面下，模型还需要学会买什么、留什么和怎样打出成长。[免费升本干预](free-upgrade/summary.json)

这轮看的是八人完整对局。原先的 7.297 名来自关闭常规时空酒馆的配置。该配置下，G1 能在第 5 回合站满场，到了第 9 回合酒馆中位数仍是二本；它差在中期阵容强度增长。对于七张预先指定的成长牌，128 局里只有 1 局在三本及以上的普通商店遇到且可以合法购买。此前另一个模型被强制提早升本后，平均反而掉了 0.55 名。这些记录支持同时看升本的经济代价、之后遇到的选项和是否能把选择转成战力。[逐局诊断](summary.json) · [升本干预](../stage-b/leveling-probe.json)

G1 沿着 A1 → D1 → 615 个脚本续局监督样本这条分支训练。E1、F1 的训练量不能累加到 G1 身上。新版实验从较小的 A1 出发，仅改变七个对手的组成，两组用相同数量的 PPO 决策。旧版原始训练集来自 49 局、568 个阵容；新版独立划分得到训练 2 局、25 个阵容，选模 1 局、9 个阵容。最后的 116 个考场阵容来自另外 11 局，使用新的模拟种子验收。这里的随机种子增加了模拟对局数，真人录像来源仍然很少。[训练谱系](training-audit.json) · [录像来源隔离](opponents/provenance.json)

### 训练量、对手和决策时机

在同一批 128 个验证种子上，纯脚本续训 0、10 万、100 万和 300 万次决策时，模型在一席留出录像、六席脚本的对局中依次平均第 5.758、5.648、4.375、3.672 名。到 300 万次，在独立的七席录像验收中也比起点 A1 提高 0.740 名，配对 95% 区间为 [0.589, 0.893]。这条曲线来自一个训练种子。论文后期每阶段约有 3.10 亿次模拟决策，分阶段调整过对手和训练目标。两项实验支持各自设置下的推断，无法分解两套整局考场之间的名次差。[本地训练和验证曲线](cold-start/training/summary.json) · [封存比较](matched-v2/sealed/verdict.json) · [论文训练阶段和对手库](https://arxiv.org/html/2610.33845v1#A3)

重新按官方旧版主集的两个运营场景统计了每题的首选动作。表中“选升本”统计主动选择升级的题数，不区分该选择是否正确。

| 运营场景 | 题数 | 本地答对 | 论文答对 | 本地选升本 | 论文选升本 |
|---|---:|---:|---:|---:|---:|
| N1，第 4、5、7 回合 | 29 | 14 | 24 | 2 | 13 |
| N2，第 8、10、11、12 回合 | 27 | 5 | 18 | 13 | 5 |

同一模型在前一组比论文少升本，在后一组又比论文多升本。逐题记录支持检验模型对升级时机的判断。题目给出的购买选项每题最多包含一只随从，因此不能用这些计数判断模型从同一商店多个随从中挑选成长核心的能力。[官方主集逐题记录](tavernbench/eval/items.jsonl)

后续归因实验可在相同席位组成、训练起点、网络和奖励下，分别改变决策预算、训练录像的独立源局数和逐回合强度校准方式。每种设置使用多个训练种子，比较同预算的检查点，并把最终验收录像按整局另行留出。如此可分别估计多训练、增加来源和校准对手的收益，以及训练预算与对手之间的交互作用。
