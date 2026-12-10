# 酒馆战棋 AI

[<kbd>English</kbd>](README.md) · 简体中文

本轮训练了 D1、E1、F1 三个 PPO 模型和专练运营选择的 G1。官方主集 Play 得分仍以 C1 的 **88.41%** 最高，论文模型为 **91.44%**。G1 将正确买随从从 A1 的 **2/23** 提升到 **12/23**，但正确升本从 **17/19** 降到 **5/19**。报告给出了两个官方题集、整局成绩和 37.2 真人阵容迁移测试的全部结果。[中文复现报告与权重](results/stage-e/RESULTS.zh-CN.md)

第 15 赛季 **37.2.0.258741** 冷启动模拟器推荐使用纯脚本对手续训 300 万次的模型。384 组封存种子上，该模型对录像阵容平均第 **6.466**，G1 为 **7.201**；对七个原生脚本平均第 **3.266**。[晋级模型权重](results/diagnosis-37.2/promoted/policy.pt) · [本轮实验与逐局记录](results/diagnosis-37.2/README.md#简体中文) · [新版模拟器验收报告](simulator/37.2/README.md#简体中文)

37.2 课程页收录了合计 800 万次有效决策的专项运营 A/B，以及升本后仍能打出同一只随从时的配对终局试验。[37.2 训练与实验索引](results/curriculum-37.2/README.md#简体中文)

用固定版本的 TavernGym 在本机生成八人单排对局，使用社区 PPO 从随机权重训练自己的策略，再检验它能否稳定超过内置脚本。游戏补丁为 36.6.3，训练与评估使用相同的每回合 50 动作上限。[项目规划](PROJECT_PLAN.zh-CN.md) · [官方模拟器](https://github.com/MCG-NJU/AutoTavern/tree/fb61201a557ddd36a411cf44aac51ce4d9b606ce) · [社区训练器](https://github.com/oversized93/bg-tavern-agent/tree/e7a747f3b997ca88fa02670a591339ff91904f9d)

**阶段 A 已通过独立验收。** 在 512 个训练和选模都未使用的种子上，同一席位换上模型后，平均名次从 4.48 提升到 3.06，前四率从 49.8% 提升到 80.1%。克隆仓库即可取得训练权重、配置和逐局记录。[结果报告与曲线](results/stage-a/RESULTS.zh-CN.md) · [A1 模型权重](results/stage-a/policy.pt) · [512 组逐局记录](results/stage-a/holdout/pairs.jsonl)

网易炉石盒子的本地录像读取实验已单独保存。数据来自盒子的 HSAR 原始回放，按游戏和回合记录可见对手阵容，可用于检查训练对手与真人场面的差异。[读取方法与样本说明](results/netease-box/README.zh-CN.md)

[模型操作脚本](PLAY_BATTLEGROUNDS.zh-CN.md)可用 A1 打完整局本地模拟，也提供 Windows 客户端截图、视觉模型操作和网易炉石盒子快捷键接入。

[真人数据下载结果](results/real-board-downloads/README.zh-CN.md)汇总了已保存的海内外实战录像、逐回合对手阵容、玩家操作记录，以及它们各自适用的游戏版本。

**阶段 B 用真人录像里的对手阵容继续训练 A1。** 两个分支从同一份权重出发，在相同的 PPO 训练预算下比较加入真人阵容的效果。报告给出网易盒子留出录像、原生游戏日志和内置脚本三项测试的逐局结果。[阶段 B 实验报告](results/stage-b/RESULTS.zh-CN.md) · [真人阵容续训权重](results/stage-b/policy.pt) · [纯脚本续训对照权重](results/stage-b/control.pt)

在官方 TavernBench 评估集上，A1 加战斗模拟的 Play 得分为 88.22%，论文模型为 91.44%。差距最大的是运营起手，A1 答对 20/56 道，论文模型答对 42/56 道。[TavernBench 逐项对照与错题](results/tavernbench/README.zh-CN.md)

阶段 C 用 808,896 次模拟续局微调 A1。C1 答对了 7 道刷新题中的 3 道，纯发现题也多对一道。运营起手总计降至 18/56，买怪仍是与论文模型最大的差距。[阶段 C 三方对照与权重](results/stage-c/RESULTS.zh-CN.md)

## Windows 环境

在项目根目录使用 PowerShell 7.4 或以上版本。安装脚本使用 Git、uv 和 NVIDIA 驱动，在用户目录下建立隔离环境，固定两份上游源码与 Rust 编译器，并构建 TavernGym 的原生扩展。下载与编译仅在准备环境时需要。运行实验使用本地 CPU 和 GPU。

```powershell
pwsh -NoProfile -File scripts/setup_stage_a.ps1
$stageRoot = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a'
$py = Join-Path $stageRoot '.venv/Scripts/python.exe'
```

若 Git 的本地代理不可达且本机可直连，可给安装脚本添加 `-DirectNetwork`。环境默认放在 OneDrive 之外。每个新的独立训练使用各自的运行目录。

## 从一局游戏看到一次参数更新

```powershell
& $py scripts/replay_stage_a.py --output results/replay.json
& $py scripts/replay_stage_a.py --verify results/replay.json
& $py scripts/evaluate_stage_a.py --games 128 --seed 20000000 --output runs/baseline
& $py scripts/train_stage_a.py --preset smoke --run (Join-Path $stageRoot 'runs/smoke') --iterations 1 --device cuda
```

重放示例记录随机种子、各席位的动作、购买前后的金币和手牌，以及终局名次。验证时从种子重放动作，核对完整终局状态的 SHA-256。基线程序让同一席位分别使用引擎脚本和随机合法动作，其余七席使用引擎脚本。烟雾测试使用小网络检查采样、PPO 更新、保存与验证。

**从实际记录理解一次决策。** 在种子 4070 的第 1 回合，0 号席买入“血色幸存飞龙”，金币由 3 变为 0，手牌由 0 张变为 1 张。这局共记录 1,265 步动作，0 号席最后第 6 名。日后把该席位换成模型，它给合法动作打分，游戏依然用同样的规则扣钱、发牌。训练器将该席位的名次用于估计其决策的回报。[完整重放记录](results/replay.json)

训练前的 128 个配对种子上，脚本平均第 4.48，随机策略平均第 7.95。这里每个席位均衡轮换。最终验收使用另一批种子，并在那批种子上重新运行脚本作为直接对照。[训练前基线](results/baseline/summary.json)

## 训练与验证

```powershell
$run = Join-Path $stageRoot 'runs/stage-a'
& $py scripts/train_stage_a.py --preset small --run $run --device cuda --iterations 80
```

`--iterations` 是本次运行要达到的总更新数。继续同一目录并提高这个值即可扩训。训练时每桌四个席位共享模型、四个席位使用脚本，前者共同提供训练数据。每个验证检查点使用独立于训练的固定种子，一席贪心策略对七席脚本。以验证平均名次最低者作为 `best.pt`，并列时取较早检查点。固定训练规则和学习率计划见 `stage_a.json`。重启恢复权重和优化器，以派生的训练种子开始新对局，尚在进行的轨迹会重新采集。

本机 RTX 4070 Ti 上，正式训练的采样与梯度更新共 10.6 分钟。另用相同 `small` 配置和独立种子 20261129 跑了 3 次迭代测显存，PyTorch 实际分配峰值为 0.86 GiB，缓存分配器预留峰值为 1.06 GiB。这项短训测量只涵盖该进程的 PyTorch 分配器。[训练吞吐](results/stage-a/training/progress.json) · [短训显存测量](results/stage-a/profile_gpu_peak.json)

## 独立验收与报告

在选好模型后复制权重冻结它，并在新的输出目录中执行验收。示例的 512 个初始种子在八个受测座位上各使用 64 次。脚本、随机和模型各自打完同一清单的对局。测试集只用于评价已选定的模型。

```powershell
$delivery = Join-Path $stageRoot 'delivery'
# 每次新验收使用全新的交付目录，以保留此前冻结的权重和结果。
New-Item -ItemType Directory -Path $delivery -ErrorAction Stop | Out-Null
$frozen = Join-Path $delivery 'policy.pt'
Copy-Item -LiteralPath (Join-Path $run 'best.pt') -Destination $frozen -ErrorAction Stop
$test = Join-Path $delivery 'holdout'
& $py scripts/evaluate_stage_a.py --games 512 --seed 30000000 --batch-size 64 --checkpoint $frozen --device cuda --output $test
& $py scripts/report_stage_a.py --run $run --test $test --output $delivery
```

主指标为同一初始种子与座位下的“模型名次减脚本名次”。配对 95% 区间上界小于零，表示这份模型在该组脚本对局上通过验收。报告同时列出前四率、第一率、实际局数和逐局记录。模型选择与最终测试相互独立。重新训练可将新的训练目录和不同的训练种子传给训练入口。
