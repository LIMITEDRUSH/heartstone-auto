# 37.2 本地单局链路验证

2026-12-02 在阶段 A 的 Python 3.13.15 和 Torch 环境运行，加载本机 37.2 TavernGym 构建 `6c2afe6701810e7c`。示范使用 `cold-matched-v1/script/policy-20000.pt`、CPU 贪心推理和七席内置脚本。`2570311451` 是单独选取的示范种子，远离本实验的训练、验证和封存种子区间。命令经由独立的 `Game` 入口创建单桌，种子直接传给该入口。

0 号位在第 10 回合结束时排名第八，整桌继续至第 16 回合，八席名次为 `[8, 5, 6, 4, 7, 3, 1, 2]`。八席全程保留空的上一局阵容。时空商店显式开启，0 号位在第 6、9 回合分别看到次级、主要时空选项。133 次模型动作全部命中各自的原生合法动作掩码，原生引擎全部接受。未触发回合上限或战斗截断。

[逐动作及逐回合记录](trace-2570311451.json) 包含 0 号位参与的第 1–10 回合，每回合保存决策次数、时空访问类型和按下结束招募前的金币、酒馆等级、血量、护甲、手牌数及随从攻血。另用独立进程逐动作重放，核对原生掩码、招募末阵容规模和攻血、16 回合终局及全部名次。同种子重新推理的记录逐字节相同，SHA-256 为 `dd8b5e5da0e333fd8a53147d88e81fd396c7a9c9c6b451b274c8a98585d7cdde`。另验证了旧版默认 A1 入口可完整执行，37.2 入口拒绝缺少权重、清单构建哈希错误、清单权重哈希错误和覆盖已有记录。

本结果只验证本机模拟与记录链路。20,000 次决策的示范权重、CPU 推理及单桌结果均不参与选模或晋级验收。本次未启动游戏客户端。

## 复现

在项目根目录执行，`--trace` 指向尚未存在的文件。晋级后的演示沿用同一入口，将 `--checkpoint` 指向选定运行的已发布权重。

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$cp = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/runs/cold-matched-v1/script/policy-20000.pt'
& $py -X utf8 scripts/play_battlegrounds.py sim --patch 37.2 --checkpoint $cp --seed 2570311451 --seat 0 --device cpu --trace 'results/diagnosis-37.2/cold-start/offline-sim/local-repeat.json'
```

默认从检查点所属运行目录读取 `checkpoints.json` 和 `protocol.json`。可用 `--checkpoint-manifest` 指定现有清单，检查点需位于该运行目录内。程序核对补丁、原生构建、显式时空规则、协议哈希和权重哈希。
