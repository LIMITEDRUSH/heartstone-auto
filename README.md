# Hearthstone Battlegrounds AI

English · [<kbd>简体中文</kbd>](README.zh-CN.md)

Train a policy to play eight-player solo Battlegrounds. A small Transformer reads the shop, hand and board, then chooses when to buy, sell, refresh, upgrade or end the turn. TavernGym runs the matches locally on patch **36.6.3.253932**. Proximal Policy Optimization (PPO) updates the policy from its final placements. [Project plan](PROJECT_PLAN.md) · [Pinned simulator](https://github.com/MCG-NJU/AutoTavern/tree/fb61201a557ddd36a411cf44aac51ce4d9b606ce) · [Community PPO trainer](https://github.com/oversized93/bg-tavern-agent/tree/e7a747f3b997ca88fa02670a591339ff91904f9d)

## Which checkpoint should I use?

For the 37.2 cold-start simulator, use the **3M-decision policy trained against native bots**. On 384 held-out simulation seeds it averaged **6.466** against recorded boards and **3.266** against native bots. On the same recorded boards G1 averaged **7.201**. [Selected policy](results/diagnosis-37.2/promoted/policy.pt) · [Experiment record and per-game evidence](results/diagnosis-37.2/README.md) · [<kbd>简体中文</kbd>](results/diagnosis-37.2/README.md#简体中文)

Six frozen checkpoints were compared on both official TavernBench splits and in paired eight-player games. C1 leads local policies on the primary Play score at **88.41%**, against **91.44%** for TavernAgent. The G1 specialist finds **12/23** best minion buys, up from **2/23** for A1, while correct upgrades fall from **17/19** to **5/19**. The report includes all weights, individual decisions and a separate transfer test on 37.2. [Model comparison and weights](results/stage-e/RESULTS.md) · [<kbd>简体中文</kbd>](results/stage-e/RESULTS.zh-CN.md)

A separate Season 15 engine runs client build **37.2.0.258741**. The release report covers the card rotation, Timewarped Tavern, keyword behavior and live-game checks. [Season 15 simulator and validation](simulator/37.2/README.md)

The 37.2 curriculum record includes the 8M-decision focused-recruitment A/B and the paired test of upgrading while retaining enough resources to add the same minion. [37.2 training and experiment index](results/curriculum-37.2/README.md)

**A1 is the original scripted-opponent baseline.** Across 512 held-out seeds, A1 averaged **3.06** against seven scripted opponents. The built-in bot averaged **4.48** in the same seat on the same seeds. A1 finished in the top four in **80.1%** of games. [A1 weights](results/stage-a/policy.pt) · [Stage A report](results/stage-a/RESULTS.md) · [Per-game results](results/stage-a/holdout/pairs.jsonl)

| Checkpoint | Training opponents | Result |
| --- | --- | --- |
| [A1](results/stage-a/policy.pt) | Four shared-policy learners and four scripted bots, starting from random weights | Beat the built-in bot in the paired test |
| [Recorded-board candidate](results/stage-b/policy.pt) | Continued from A1 with two scripted bots and two seats playing recorded boards | Averaged 6.13 on held-out replay boards, compared with 6.03 for A1 |
| [Script-only control](results/stage-b/control.pt) | Continued from A1 with four scripted bots and the same training budget | Averaged 6.01 on the same replay boards |

Lower placement is better. The recorded-board experiment used simulated lobbies and separate source games for training, validation and testing. Its results varied by opponent source, and the paired intervals included zero. [Stage B report](results/stage-b/RESULTS.md)

On the official TavernBench paper split, A1 with combat lookahead scored 88.22% Play against 91.44% for the released TavernAgent answers. The largest difference was in first-action planning, where A1 got 20 of 56 decisions right and TavernAgent got 42. [TavernBench results by scenario](results/tavernbench/README.md)

Stage C fine-tuned A1 on 808,896 simulated continuations. C1 found 3 of 7 correct refreshes and improved on pure Discover prompts. First-action planning fell to 18/56, with buying still the largest gap to the paper model. [Stage C results and model](results/stage-c/RESULTS.md)

## Run your first game on Windows

Use PowerShell 7.4 or later with Git, uv, curl and an NVIDIA driver. From the repository root, build the pinned simulator and trainer in an isolated environment under your user profile. The setup script accepts `-DirectNetwork` if a configured Git proxy is unavailable.

```powershell
pwsh -NoProfile -File scripts/setup_stage_a.ps1
$stageRoot = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a'
$py = Join-Path $stageRoot '.venv/Scripts/python.exe'
& $py scripts/replay_stage_a.py --verify results/replay.json
```

The included replay shows what one decision means. On turn one of seed 4070, seat 0 buys Scarlet Survivor. Gold falls from three to zero and the hand grows from zero cards to one. The command replays all 1,265 actions and checks the final state hash. [Replay and example purchase](results/replay.json)

To record another game, compare the bot with random legal actions, or verify one PPO update before a full run, use the same environment. The original 128-seed baseline averaged 4.48 for the bot and 7.95 for random legal actions. [Baseline results](results/baseline/summary.json)

```powershell
& $py scripts/replay_stage_a.py --output runs/replay.json
& $py scripts/evaluate_stage_a.py --games 128 --seed 20000000 --output runs/baseline
& $py scripts/train_stage_a.py --preset smoke --run (Join-Path $stageRoot 'runs/smoke') --iterations 1 --device cuda
```

## Train and evaluate

```powershell
$run = Join-Path $stageRoot 'runs/stage-a'
& $py scripts/train_stage_a.py --preset small --run $run --device cuda --iterations 80
```

The learner samples legal actions during training. Every ten iterations the evaluator plays 64 fixed validation games, taking the highest-scoring legal action. The checkpoint with the lowest validation mean becomes `best.pt`. Set `--iterations` to a higher total to resume a run. The published run collected 2,635,281 decisions. Sampling and gradient updates took 10.6 minutes on an RTX 4070 Ti. [Training settings](results/stage-a/training/stage_a.json) · [Timing](results/stage-a/training/progress.json) · [GPU memory measurements](results/stage-a/profile_gpu_peak.json)

To reproduce the paired evaluation, use a fresh output directory. Training and evaluation both allow up to 50 actions per turn.

```powershell
$delivery = Join-Path $stageRoot ('delivery-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $delivery -ErrorAction Stop | Out-Null
$frozen = Join-Path $delivery 'policy.pt'
Copy-Item -LiteralPath (Join-Path $run 'best.pt') -Destination $frozen -ErrorAction Stop
$test = Join-Path $delivery 'holdout'
& $py scripts/evaluate_stage_a.py --games 512 --seed 30000000 --batch-size 64 --checkpoint $frozen --device cuda --output $test
& $py scripts/report_stage_a.py --run $run --test $test --output $delivery
```

## Replay data

The repository includes **3,100 observed opponent boards** from several sources. Stage B used 568 boards from 49 solo NetEase replays for training. The bundled index contains card IDs, positions, observed stats and capture timing. [Dataset guide and downloads](results/real-board-downloads/README.md) · [NetEase replay format](results/netease-box/README.md) · [Source survey](REAL_BOARD_SOURCES.md) · [Stage B reproduction commands](results/stage-b/RESULTS.md)
