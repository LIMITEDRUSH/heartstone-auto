# Regional calibration on build 258741

[<kbd>简体中文</kbd>](#简体中文)

The December 5 audit reconstructed 245 complete recorder recruitment rounds from the approved Firestone training split. An independent decoder verified all 687 ordinary purchases and the turn-by-card offer counts. Two frozen policies also played 32 matched simulator lobbies each against training-split boards so that the recorded combat opponent could be compared with the source library. Regional active-player percentiles are still unverified. [Independent check](verification.json) · [Encounter distribution](encounters.json)

## 简体中文

本页记录首批 47 个训练源局。12 月 5 日的后续数据接入另增 185 个训练源局，合并后两颗冻结模型已在 232 个训练源局的阵容上重新测量实际遇敌。[新增招募、分布和遇敌复测](../firestone-dec05/README.md)

### 真人升本与普通购买

只解码预先冻结的 47 个 Firestone 训练源局。第 6–12 回合共恢复 245 个完整招募回合。普通购买须同时记录到录制者发起购买、目标从酒馆转为己方控制、进入手牌。下面的升本计数包括卡牌效果导致的升本。逐卡购买率的分母是同一回合客户端列出的不同可购买实体；同一实体反复出现在操作菜单里只计一次。跨局重新观察同一张牌另计。时空酒馆、英雄技能和发现各有独立操作语义。[逐回合和逐卡计数](recorder-recruitment.json) · [另一套解析器的复核结果](verification.json)

| 回合 | 完整招募回合 | 期间酒馆等级提高 | 普通随从购入 | 普通法术购入 |
|---:|---:|---:|---:|---:|
| 6 | 43 | 32 | 46 | 27 |
| 7 | 44 | 24 | 62 | 44 |
| 8 | 39 | 28 | 56 | 31 |
| 9 | 37 | 13 | 77 | 44 |
| 10 | 30 | 4 | 64 | 46 |
| 11 | 26 | 5 | 53 | 39 |
| 12 | 26 | 1 | 59 | 39 |

逐回合分母受淘汰、断线和完整记录限制。47 局来自赢家精选。另在既有本机训练分区中，以回放内容、录制者英雄及终局时间交叉匹配到两条录制者赛前外显积分，精确数值只保存在本机。两条记录均缺少对应七席对手的评级及区服总体分母。[评级匹配摘要](recorder-ratings.json)

### 模型实际遭遇的阵容

保留阶段 2 两份 300 万权重，用相同的 32 个新大厅、相同 47 个训练源局及抽样规则进行贪心推理。以引擎的实际战斗配对和该回合记下的对手阵容核对攻血，包含遇到的幽灵。第 9 回合，来源库的攻血中位数为 299，两个模型实际遭遇的中位数为 310（31 局）与 281.5（32 局）。第 11 回合则为 858、722（26 局）、1,162（23 局）。这些差异同时受匹配、幸存样本和抽样波动影响。这次测量描述固定训练库中的实际对手。前 10% 主档和前 1% 挑战档还需要各自的人群基准。[逐种子遭遇与样本量](encounters.json)

### 人群依据与外部补数

12 月 5 日早些时候，BattleBytes 网页列出 156 局单排。同日多伦多时间 21:20 发布的 JSON 单列构建 37.2.0.258741，增至 **188 局单排、1,330 个英雄成绩**。其中有逐回合曲线的录制者前四 110 局（含第一 22 局）、后四 63 局。第 9 回合前四组平均 4.77 本、阵容总攻血中位数 321（109 局），后四组为 4.64 本、238（56 局）。其公开样本的评分 P90 为 4,500，缺少区服活跃去重账户分母和 P99。这里按录制者最终名次描述普通输赢样本。[固定版本摘录与原件哈希](battlebytes-reference.json) · [统计口径](https://battlebytes.net/methodology/) · [公开数据入口](https://battlebytes.net/for-agents/)

BGTracker 的文档按共享到该服务器的评分记录计算分位并向下取整到百位。此次查询其公开说明中的 10% 与 1% 的 last-patch 单排表均返回 HTTP 404。当前资料无法把这两种口径映射到同区活跃玩家。[来源定义](https://github.com/BattlegroundsHelp/bgtracker/blob/main/server/README.md#mmr-buckets)

已按用户授权于 12 月 5 日向 HSReplay 的官方联系地址发送一封匿名汇总请求，询问单一区服、明确 UTC 窗口、活跃人数、阈值、逐回合买牌和阵容分布。未附原始数据。收到可核验的分位口径后，才能建立两档目标，测量实际遇敌分布，并执行原定的同预算双种子校准实验。[邮件正文](aggregate-request.md) · [官方联系方式](https://hsreplay.net/contact/)

### 本地复核

在项目根目录运行。前两项仅读取既有 Firestone 训练分区，第三项使用已冻结的权重进行推理。最后一项匹配旧本机训练源局，输出到本机的精确积分和项目内的匿名摘要分开保存。

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
& $py -B -X utf8 scripts/measure_stage4_recruitment.py --xml E:/Downloads/Firestone-37.2-68-XML --out results/curriculum-37.2/stage4/recorder-recruitment.json
& $py -B -X utf8 scripts/verify_stage4_recruitment.py --xml E:/Downloads/Firestone-37.2-68-XML
& $py -B -X utf8 scripts/measure_stage4_encounters.py
& $py -B -X utf8 scripts/link_stage4_recorder_ratings.py --hsar-folder E:/Battle.net/Hearthstone/HsReplay --tracker "$env:APPDATA/HearthstoneDeckTracker/BgsLastGames.xml" --private-out "$env:USERPROFILE/.local/share/heartstone-37.2/stage4-calibration/hdt-recorder-ratings.json" --report results/curriculum-37.2/stage4/recorder-ratings.json
```
