# Cross-game supply on build 258741

[<kbd>简体中文</kbd>](#简体中文)

On December 5, 2026, two local solo matches established that Timewarped Thief offered minions from the recorder's preceding game. Both picked cards entered the hand at 20/20. The frozen simulator reproduced both three-card sets from the corresponding predecessor boards. Timewarped Master Thief still lacks a live supply witness on this build. The full Stage 2 gate remains on hold. [Client cases](native.json) · [Native action checks](engine.json)

## 简体中文

在本页两组相邻对局之外，新一批 Firestone 录像出现了两次带重复卡号的普通版三选一。这两次发现揭示了冻结引擎在跨局发现中的一处可复现差异。[实录、影响范围与引擎复核](../../firestone-dec05/README.md)

**时空扭曲窃取（普通版，`BG34_Treasure_966`）的跨局发现已获得两例正式服正例。** 两局第 9 回合都记录了完整大型时空菜单、购买选择、法术入手、施放、来源为该法术的三选一、选取和所选随从入手。六个选项逐一对应同一位玩家上一局最后一次招募结束时的七只随从。第二组两个参赛大厅之间有一次只观战的连接。服务器连接、游戏种子、同一客户端会话中的选英雄记录和前局终局标记共同支持这两条关系。[匿名原生日志证据与行号](native.json)

| 前局最后招募回合 | 前局随从数 | 发现选项匹配 | 选中并进手 | 冻结引擎复测 |
|---:|---:|---:|---|---|
| 9 | 7 | 3/3 | `BG34_Giant_204`，20/20 | 256 个种子中有 6 次给出实录所见的同三张牌 |
| 14 | 7 | 3/3，含 `BG36_731_G` 金卡 | `BG35_883`，20/20 | 256 个种子中有 8 次给出实录所见的同三张牌 |

在构建 `6c2afe6701810e7c` 中分别载入两份前局卡牌身份及普通法术，走原生合法打出和发现操作。512 次施放的全部 1,536 个选择分支都取得前局卡牌、对应金色身份和 20/20 身材。这项对照检验施放后的效果。两个真人前局都满七只，六只的供牌下界和其他人数边界仍需契合相应条件的实录。[模拟器结果](engine.json)

**时空扭曲大劫案（`BG34_Treasure_902`）的正式服供牌资格仍待验证。** 六份新原生日志来自 12 月 4–5 日。按实际开局、有本地选英雄、普通单排和准确构建筛选后，核对了 27 局，其中有 27 份完整第 6 回合菜单、25 份完整第 9 回合菜单。普通版在后者出现两次，大劫案本体出现零次。前三天的 Firestone 核查另有 64 份完整第 9 回合菜单。日志里的附魔 `BG34_Treasure_902e` 不能充当法术的报价记录。不同来源的观察窗、抽样方式以及各局是否满足资格均会影响检出率。[本批核验](native.json) · [此前 XML 核查](../expanded-cold-gate.json)

暴雪的 37.2 预览明确将 Timewarped Master Thief 列入回归的大型时空牌。12 月 5 日多伦多时间晚间重新查询官网时空图库，214 张卡中列有普通版，大劫案仍缺席。12 月 4 日更新的已知问题首帖也未给出这张法术的供牌状态。这些资料支持“公布过回归”，尚不足以确定目标热修时点的实际供牌。足以推进复核的新证据为该构建普通单排的完整大型时空选择消息直接含 `BG34_Treasure_902`，或暴雪对该时段供牌、热修或禁用状态的明确说明。若能连同购买与上一局阵容核对，还可检验继承身材与额外关键词的效果。[暴雪 37.2 预览](https://hearthstone.blizzard.com/en-us/news/24316976/) · [暴雪时空图库](https://hearthstone.blizzard.com/en-us/api/cards?locale=en_US&gameMode=battlegrounds&bgCardType=timewarp&pageSize=1000) · [暴雪已知问题](https://us.forums.blizzard.com/en/hearthstone/t/372-highlights-known-issues/153567)

### 来源和复现

HSBG.cards 的大劫案单卡页标明回归卡池。该站说明其对局报告采集构建号、时空商店轮次、报价、价格与购买，公开统计只展示汇总。公开卡牌统计页主要报告终局随从和饰品；未找到附具体目标对局的 902 报价。[大劫案单卡页](https://hsbg.cards/card/timewarped-master-thief) · [公开卡牌统计](https://hsbg.cards/stats/cards) · [统计和报告说明](https://hsbg.cards/privacy#match-stats)

BattleBytes 在 2026-12-06 02:20 UTC 发布的公开汇总只含构建 258741，共 188 个单排对局、1,330 个英雄成绩。胜局页公开关联的 24 份回放均已在内存读取，156 个回合含选择记录。逐份搜索精确卡号、DBF 编号和英文卡名：0 份出现大劫案本体，2 份出现普通版。单局顶层及头部均无单独 build 字段。此处的零仅描述这 24 份公开回放。汇总文件 SHA-256 为 `bde52b3da741d490d162d8658ae5407f1841cc5ebf9f9910fa804019cb37863d`。[公开胜局](https://battlebytes.net/boards/) · [统计方法](https://battlebytes.net/methodology/) · [公开汇总](https://battlebytes.net/data/stats.json)

本机盒子文档目录的 66 份 HSAR 与历史原始归档中的 84 份 HSAR 均无目标小版本单排。安装目录的 30 份 HSAR 中有 11 份符合盒子小版本与单排条件，11 个数据流的指纹均已收录在 12 月 2 日归档。历史原生归档的三份日志均标记旧构建 255790。此次新增的两条正例均来自游戏安装目录新产生的原生日志。开启回合和重连按游戏种子及连接时间归并，涉及场面或发现的四个匿名源局已列在收据中；使用这两条正例的会话与独立考场分开保留。[输入和案件清单](native.json)

从仓库根目录执行。首条命令使用本机封存的六个 ZIP，打开每包内的对局日志和连接日志。输出不含账户标识、会话地址或原始对局种子。

```powershell
$stageA = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$engine = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/.venv/Scripts/python.exe'
$inputs = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/stage5-native-20261205/originals'
$auditDir = 'results/curriculum-37.2/stage2/cross-lobby-followup'
& $stageA -B -X utf8 scripts/audit_stage2_cross_lobby.py --logs $inputs --out "$auditDir/native.json"
& $engine -B -X utf8 scripts/verify_stage2_cross_lobby_native.py --receipt "$auditDir/native.json" --out "$auditDir/engine.json"
```
