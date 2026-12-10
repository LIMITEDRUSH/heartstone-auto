# 37.2 复现实验入口

从仓库根目录使用 Stage A Python。历史模型复测依赖该环境的 PyTorch、历史模型权重和已验收的 37.2 引擎。XML 审计需要同一批获准的 68 份本地原件。所有重跑均写到另一个目录。

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$out = Join-Path $env:TEMP 'heartstone-37.2-reproduction'
$xml = 'E:/Downloads/Firestone-37.2-68-XML'

& $py -B -X utf8 scripts/verify_curriculum37_regression_artifacts.py --weights --xml $xml
& $py -B -X utf8 scripts/reproduce_curriculum37_prior_placement_gains.py --out "$out/prior-placement-gains.json"
& $py -B -X utf8 scripts/reproduce_curriculum37_expanded_cold_gate.py --xml $xml --out "$out/expanded-cold-gate.json"
& $py -B -X utf8 scripts/reproduce_curriculum37_historical_controls.py --out "$out/historical-controls"
& $py -B -X utf8 scripts/reproduce_curriculum37_recorded_regression.py --out "$out/recorded-regression"
```

省略 `--weights` 和 `--xml` 可以只验证仓库内的已发布文件。两份 CPU 模型评估会在新的输出目录内缓存逐局结果。耗时取自重跑。验证器核对冻结摘要、27 个逐局文件和所选本地输入的 SHA-256。XML 审计不会复制原件。

阶段二双种子通过冷首局独立确认后，可执行下面的非晋级回归。它沿用 883M、128 局、同一本机 11 源阵容库及已发布的五条逐局参照，只新增两个阶段二候选的模拟记录。它不调用新真人最终考场，也不参与阶段二晋级。

```powershell
& $py -B -X utf8 scripts/reproduce_curriculum37_recorded_regression.py --stage2 --out "$out/stage2-recorded-regression"
```
