# Round-nine Timewarp supply on build 258741

[简体中文](#简体中文)

Ordinary Timewarped Thief appeared in 17 of 185 complete round-nine menus from newly admitted Firestone training games. Four purchases yielded fully traced Discover choices and a 20/20 minion in hand. Two of the four choices offered separate entities with the same card ID. The frozen simulator discarded those duplicates. The candidate engine reproduced both offerings and put the selected entity in hand on all 384 tested branches. Master Thief appeared in zero of the 185 menus. The eligibility threshold for either spell in live play remains unresolved. [Live event receipts](live.json) · [Frozen engine](native.json) · [Candidate engine](candidate.json)

## 简体中文

本次只读取新增批次中已按录制者分组、完成跨源核重和原生读回验收的 **185 个训练源局**。每局均为构建 258741、模式 23、场景 3459。验证集和留出集没有参与规则核验。完整初始报价须由录制者自己的时空酒馆发出，五张商品能通过不同实体解析，允许另有离开按钮。重连重复出现相同顺序的五张牌只计一次。所有包含目标法术的完整菜单都重新用 XML DOM 独立核对。185 局中有 184 份完整第 6 回合菜单、185 份完整第 9 回合菜单。[来源分区](../identity/protocol.json) · [库的验收收据](../banks/release.json) · [逐局实录](live.json)

| 第 9 回合指标 | 普通窃取 966 | 大劫案 902 |
|---|---:|---:|
| 五件商品的完整菜单里出现 | 17/185 | 0/185 |
| 可追到购买、入手、施放、发现及所选随从入手 | 4 局 | 0 局 |
| 已追到的所选随从进入手牌时为 20/20 | 4/4 | 无记录 |

18 局有普通窃取本体的实体记录，其中 17 局能落实到完整报价。另有 14 局出现 `BG34_Treasure_902e` 附魔，本批没有 `BG34_Treasure_902` 本体的实体记录。新增训练分区至少 171/185 局录制者夺冠，文件的选取方式未知。17/185 表示这批已录菜单的频数。[录制者终局标记](../identity/train-terminal-all-c9ea5ce64487.json)

185 局游戏头部均只含本局的构建、模式、种子、场景、格式、时钟及类型字段。按同一录制者或导出顺序拼接无法确认紧邻的上一局。此前两例普通窃取有原生连续对局证据，单独保留。[本批逐局记录](live.json) · [历史连续对局正例](../../stage2/cross-lobby-followup/native.json)

### 两份实录揭示了候选卡重复规则

| 匿名源局 | 正式服三个发现选项，按协议中的选项编号 | 最终入手 |
|---|---|---|
| `fs-80f6507435705c633db83815` | `BG30_124`、`BG30_124`、`BG37_Giant_820` | 第 3 张，20/20 |
| `fs-c64d084e00330fe57a44a98d` | `BG26_800`、`TB_BaconUps_085`、`BG26_800` | 第 2 张，金色戈德林，20/20 |

两局均可把完整时空菜单的选中实体追到己方手牌和法术施放，再把该法术发起的三选一逐个对应到三个不同实体。重复的是两只普通随从的卡牌身份。两个案例所选随从都是三选一中的另一个实体。四组候选列表的完整卡号、购买、施放、发现和入手事件序号均已保留。[逐局实录](live.json)

在冻结引擎 `6c2afe6701810e7c` 中，按每份实录的三个候选构造六槽前局阵容，每个观测槽放两次。在四组独立条件中各走 32 个随机种子，使用原生合法的打出、发现和入手操作。两组重复卡号的实录都在 32/32 个种子中只得到两个选项，另两组卡号互异的实录都在 32/32 中得到三个选项。冻结源码按卡号排重，因此任何前局阵容都不能生成那两个有重复卡号的列表。构造的六个槽用于检验这种行为，四个真实前局阵容本身仍然未知。[原生逐例检查](native.json) · [冻结规则源码](../../../../simulator/37.2/gameplay.patch)

独立加载修正后的候选引擎 `9c922eea7412b96a`，沿用同一组输入和随机种子。两个重复案例的完整卡牌组合分别出现 19/32 和 20/32 次，两个卡号互异的组合各出现 14/32 次，均按卡牌和张数核对。128 份菜单都给了三个合法动作位。分支重放覆盖所有 384 种选择，每次进入手牌的都是所选实体，身材为 20/20。100 份含重号的菜单中可点选同名随从的分支共有 212 个，逐一命中各自的实体编号。真人两份重复案例中，玩家都选择了另外那张牌。[候选复核与逐实体示例](candidate.json)

### 供牌条件与玩家视角

在同一冻结引擎、同一正常第 8 回合结束局面和 128 个随机种子下，每种前局人数产生 1,024 份正常第 9 回合大型报价。把所有玩家的前局随从数设为 0、1、5、6、7 时，902 分别出现 0、15、15、13、13 次，966 分别出现 0、0、0、85、85 次。没有紧邻前局的这批实录无法决定正式服的最低人数、热修状态或各档供牌概率。下一例最有区分力的数据是同一账号连续两局的原生日志，前局最后一次招募的场面完整，后局出现 902 的正常第 9 回合报价，或 966 报价时前局人数落在目前未覆盖的边界。[原生条件对照](native.json)

本次交付目录的 265 个文件均为 XML。185 个开发源里可读到 61,066 个 Options 数据包和 4,845 个 Choices 数据包，其中包括重连和连续选择。它们可用来核对操作协议。要判定历史对手的使命具体数字、护盾层数或附着计数是否真的显示给玩家，仍需同局画面与相应事件配对。当前没有新增的界面影像，同状态的 245 动作完整映射也尚未验收。[客户端数据范围](live.json) · [阶段 3 既有实测](../../stage3/README.md)

### 重跑

在仓库根目录运行。原始回放和路径映射只保存在本机。第二条命令只接受指定指纹的原生引擎。

```powershell
$private = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/firestone-dec05'
$report = 'results/curriculum-37.2/firestone-dec05/rules'
& "$env:USERPROFILE/.local/share/heartstone-stage-a/.venv/Scripts/python.exe" -B -X utf8 scripts/audit_dec05_firestone_supply.py --xml 'E:/Downloads/Firestone-37.2-New-2026-12-05' --roles "$private/roles.json" --train-paths "$private/train-paths.json" --admitted-train "$private/banks/train.json" --release "$report/../banks/release.json" --out "$report/live.json"
& "$env:USERPROFILE/.local/share/heartstone-37.2/.venv/Scripts/python.exe" -B -X utf8 scripts/check_dec05_native_supply.py --live "$report/live.json" --out "$report/native.json"
& "$env:USERPROFILE/.local/share/heartstone-37.2/.venv/Scripts/python.exe" -B -X utf8 -c "import runpy,sys; from pathlib import Path; sys.path.insert(0,str(Path.home()/'.local/share/heartstone-37.2/firestone-dec05/engine-966/site')); runpy.run_path('scripts/check_dec05_native_supply.py',run_name='__main__')" --live "$report/live.json" --native-hash 9c922eea7412b96a --out "$report/candidate.json"
```
