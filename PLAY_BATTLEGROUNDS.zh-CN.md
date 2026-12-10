# 让模型操作酒馆战棋

入口是 `scripts/play_battlegrounds.py`。`sim` 用项目已有的 A1 权重打完整局，`client` 让视觉模型根据 Windows 窗口截图决定下一步操作。

## 直接跑一局本地模拟

在项目根目录运行。沿用[阶段 A 的环境](README.zh-CN.md#windows-环境)。

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
& $py -X utf8 scripts/play_battlegrounds.py sim --verbose
```

默认由 A1 控制 0 号位，另外七席由 TavernGym 脚本控制。可用 `--seed` 和 `--seat` 改变初始条件，用 `--checkpoint` 指向同一版模拟器和模型接口训练的其他权重。`--trace 新文件.json` 保存每步动作、金币及酒馆等级的变化，以及终局名次和权重 SHA-256。模拟器对应补丁 36.6.3。

## Windows 客户端和炉石盒子

用窗口模式打开酒馆战棋单排，保持完整窗口可见。先验证截图，再用模型请求单步预览。`--box` 会从本机盒子的 `%APPDATA%\hsang\hsa.config` 读取刷新、冻结和升本的按键。盒子需已启动且手动按键有效。需要覆盖某一个按键时，可传入 `--box-refresh D`、`--box-freeze S` 或 `--box-upgrade F`。这些是开发机当前的绑定，其他机器以盒子设置为准。也可以省略 `--box`，让视觉模型定位屏幕上的按钮。

```powershell
$png = Join-Path $env:TEMP ('battlegrounds-' + [guid]::NewGuid().ToString('N') + '.png')
& $py -X utf8 scripts/play_battlegrounds.py client --capture $png
& $py -X utf8 scripts/play_battlegrounds.py client --ollama-model YOUR_VISION_MODEL --box
```

命令开始后有 4 秒切回游戏。把 `YOUR_VISION_MODEL` 换成本机 Ollama 已安装的视觉模型名。默认只输出一个动作预览。连续执行使用 `--execute`，适用于获运营方授权的测试场景。国服运营方的处罚规则涵盖未经授权的脚本。[国服运营公告](https://hs.blizzard.cn/news/20260202/40863_1284970.html) · [Ollama 视觉接口](https://docs.ollama.com/capabilities/vision)

客户端模式每次只执行一个动作，再截图查询。刷新、冻结、升本可以走盒子快捷键。买卖、打出和换位使用拖拽，选英雄、发现和选目标使用点击。战斗阶段等待。看到大厅或结算画面时退出。切离游戏窗口会终止执行，F12 可停止发送输入。已发出的模型请求可能等到响应或超时才退出。截图对比会丢弃画面明显变化后的旧动作。模型若误判局面或落点，输入仍有可能点错。脚本默认最多请求 500 次，可以用 `--steps` 调整。

动作日志的 `timings_ms` 分别记录截图、模型调用、画面复核和 Windows 输入的耗时。`decision_to_input_done` 从模型返回动作到按键或鼠标释放。默认操作后等 0.18 秒再截图，实际客户端动画较慢时可用 `--settle` 调整。

## 换成自己的视觉模型

用 `--model-command 可执行文件` 启动现成的模型封装，重复 `--model-arg` 传递参数。每次调用从标准输入收到一行 UTF-8 JSON，字段包括 `prompt`、`width`、`height`、`image_jpeg_base64` 和 `previous`。模型只需在标准输出返回一个动作对象。坐标是相对截图的整数，左上角为 `[0,0]`，右下角为 `[1000,1000]`。

如果封装支持持续从标准输入读 JSON Lines，用 `--model-stream` 复用同一个进程。每读一行，就向标准输出写一行 JSON 并刷新缓冲区，日志写到标准错误。这样可以在进程内保留模型和连接，省去每步启动开销。

```json
{"phase":"recruit","action":"buy","point":[400,300],"to":[550,900]}
```

动作协议的完整阶段和值见 [脚本](scripts/play_battlegrounds.py) 中的 `MODEL_PROMPT`。`sim` 的 A1 策略使用 TavernGym 的结构化观测，`client` 的视觉模型使用实际截图。两边可以独立运行。
