# 历史运营策略在 37.2 的迁移

**直接使用和付费后交接都未通过。** 外部策略每局都在第 2 回合主动付费，最终均名 6.535。第一次付费前完全由经济策略控制，交接后仍分别损失 0.504 和 0.277 名。该投影版本不具备此次训练老师资格。[冻结协议](protocol.json) · [逐起点配对结果](normal/results.json)

| 打法 | 均名 | 第一 | 前四 | 第八 | 实际付费局 | 付费后买入且打出或磁力的局数 |
|---|---:|---:|---:|---:|---:|---:|
| 外部策略从开局操作 | 6.535 | 1 | 38 | 105 | 256 | 256 |
| 19001 原父 | 5.238 | 0 | 81 | 15 | 0 | 0 |
| 29003 原父 | 5.121 | 0 | 87 | 14 | 0 | 0 |
| 19001 经济策略 | 5.074 | 2 | 90 | 21 | 254 | 254 |
| 29003 经济策略 | 5.250 | 0 | 80 | 20 | 239 | 225 |
| 19001 首次付费后交接 | 5.578 | 0 | 64 | 25 | 254 | 251 |
| 29003 首次付费后交接 | 5.527 | 0 | 66 | 26 | 239 | 233 |

同一批 256 个普通模拟开局，七种打法共 1,792 个完整终局。外部策略相对两个原父的收益为 −1.297 [−1.551,−1.047]、−1.414 [−1.676,−1.152] 名。相对对应经济策略，交接收益为 −0.504 [−0.734,−0.273]、−0.277 [−0.465,−0.090] 名。区间按匹配的原生开局重抽，条件于既有 185 个训练来源。19001 和 29003 各自的 256 个前缀均逐手相符，254 和 239 个实际交接的开局在交接后均出现动作差异。买入与后续打出按动作族统计，不能据此推断打出的就是该次所买的实体。[分回合行动覆盖](behavior.json)

模型的 3,983 张历史卡和 37.2 共有牌的标识完全对齐，304 张新卡按未知身份输入。直接操作的 1,126,058 次非空卡牌出现中，269,165 次落在历史词表外。未提供的历史扩展观察统一置零。此版本没有选到只能用回退逻辑处理的决策；付费前经济策略执行的移位或翻页等历史动作空间外操作分别有 6,284 和 7,632 次，历史循环状态在这些操作上跳过更新。结果限于该投影与动作契约。[输入及动作夹具](engineering.json)

在独立安装的旧版 36.6.3 对阵七个原生脚本时，完整发布输入在 64 局中获得 62 个第一。置零扩展输入和只保留部分己方历史两组各完成 63 局，各获 59 个第一。两组共同缺失的一个开局在第 2 回合重复打出和取消，到 8,000 次推进的原上限仍未结束。未完成局保留未知名次，输入对照未达完整资格。与 37.2 对照相比，引擎版本和对手都发生了变化。[旧版对照结果](../legacy-observation-calibration-v1/results.json)

## 复现与恢复

主仓库保存实验代码、哈希与完整动作账本。权重从发布方获取，放在本机研究目录。已有文件可直接运行下方评估命令，程序逐项验证代码版本、权重、布局和引擎。

```powershell
$ref = 'E:/TavernGym-runs/policy-research/external-references'
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
New-Item -ItemType Directory -Force $ref | Out-Null
if (-not (Test-Path "$ref/asd-inference")) {
    git clone https://github.com/asd-HS/hearthstone-bg-agent.git "$ref/asd-inference"
    git -C "$ref/asd-inference" checkout --detach 9b96cf0c8788d8f3f6caf65b1408b11f8fbee3b3
}
if (-not (Test-Path "$ref/policy-0750.pt")) {
    curl.exe --fail --location --output "$ref/policy-0750.pt" https://huggingface.co/asd-HS/hearthstone-bg-agent/resolve/a6d208c5c248d314f89fc05ed55f78d522f5c53b/policy-0750.pt
}
& $py scripts/evaluate_legacy_operations37.py run
& $py scripts/report_legacy_transfer37.py
```

本机已安装 37.2 原生引擎和历史版本的 Stage A Python 环境。单独重建历史观察的命令为 `scripts/build_legacy_observer37.py`，随后运行 `scripts/calibrate_legacy_observer37.py run`。它们使用研究目录中的独立轮包。[发布方推理实现](https://github.com/asd-HS/hearthstone-bg-agent) · [对应权重](https://huggingface.co/asd-HS/hearthstone-bg-agent)
