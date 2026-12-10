# 36.6.3.253932 论文复现的数据核查

2026-12-02。目标是用与 A1 和论文一致的单排版本复现对手校准。已归档的真人对手索引中，能确认到精确构建 `253932` 的场面为 **0**。论文图 6 的向量曲线可作为聚合成长目标。训练与考试用的独立同构建真人阵容库仍缺资料。[本机覆盖审计](../real-board-downloads/opponents-index-summary.json) · [论文附录 C](https://arxiv.org/html/2610.33845v1#A3)

## 实际核查的资料

| 来源 | 观察 | 在复现中的用途 |
| --- | --- | --- |
| 本机已归档阵容索引 | 实际重读压缩索引的 3,100 行，2,032 单排、1,068 双排。1,997 行构建未知。可读构建分布为 `253216` 505、`254477` 469、`255790` 102、`175913` 14、`35747` 11、`251952` 2。SHA-256 为 `7fda664b0d1361a133c492e06203a418373b4e72ccc2038ff9be9f17039e1b73`。 | 无符合目标构建的对手场面。日期接近、卡牌可在旧引擎解析均不足以判定版本。[索引](../real-board-downloads/opponents-index.jsonl.gz) · [采样来源](../../REAL_BOARD_SOURCES.zh-CN.md) |
| 先前训练的网易录像库 | D1 到 F1 的训练库有 49 源局、568 个阵容，文件头标为 `37.0.0.0`。此前在 36.6.3 引擎中重建了受支持的可见场面。 | 可保留为已完成的跨版本代理实验。对本轮精确构建校准、选模和真人留出均排除。[实验记录](../stage-e/RESULTS.zh-CN.md) |
| 本机获准的 68 份 Firestone XML | 构建 `37.2.0.258741`，其中 67 普通单排、1 好友单排。 | 可用于已授权的 37.2 版本工作。本轮旧构建对手库及归一化目标排除。[字段审计](../diagnosis-37.2/opponents/firestone-258741/field-audit.json) |
| Nomi 与已发布的历史录像 | Nomi 的 47 局来自目标日期窗口，抽查局的构建未确定。归档只保留来源和站点政策，政策为 `ai-train=no,use=reference`。已抽查的历史 Firestone 公开录像指向后续构建，已发布衍生动作包缺动态攻血。 | Nomi 不进入训练或拟合。其余已有抽样材料也未通过精确构建和可直接重建的入库条件。[Nomi 声明](https://nomi.gg/robots.txt) · [旧版来源核查](../../REAL_BOARD_SOURCES.zh-CN.md) |
| `aferna6-cell/Replay` | PR #114 报告 `v3.14_patch_36_6_3` 共 1,032 局，877 训练、155 留出，并给出留出 ID 集合哈希。PR #98 说明录像目录在版本控制之外。没有取到逐局构建头或原始语料。 | 研究合作首选。先让持有者核实 `253932`、角色和时点，再核实可复用范围。[版本记录](https://github.com/aferna6-cell/Replay/pull/114) · [数据代码 PR](https://github.com/aferna6-cell/Replay/pull/98) |
| AutoTavern 官方发布 | 历史 TavernGym 用 `v1.0.0`。TavernBench 有模拟器题目和保存状态。论文使用带手牌和隐藏计数器的逐回合对手条目，并独立建立训练库和考试库。公开发布说明未提供论文训练代码、权重，已核对的发行清单也未找到这两套库或图 6 源表。 | 可运行历史规则和基准题，以及复现可观察的校准方法。任务状态不能填补真人对手样本。[官方发布](https://github.com/MCG-NJU/AutoTavern) · [校准方法](https://arxiv.org/html/2610.33845v1#A3) |

BattleBytes 公开升本、阵容总攻血、名次分组统计可验证测量定义。查看到的版本范围为 37.0.2，或 37.0.2 与 37.2 合计。HSBG.cards 的 36.6.3 版本页和 `hsdata` 提交适用于核对卡池，HSReplay Tier7 是群体统计产品。未核实这些渠道有可复用的 `253932` 逐回合阵容成长历史表，同时附样本量、分段、升本和购买率。现有公开统计不能确定这些量的联合分布。 [BattleBytes 升本统计](https://www.battlebytes.net/leveling/) · [HSBG.cards 36.6.3](https://hsbg.cards/patch-notes/36.6.3) · [253932 卡表提交](https://github.com/HearthSim/hsdata/commit/27fbd2323aec20cab1c6ecc7d5f55cf12729f956) · [Tier7](https://hsreplay.net/battlegrounds/tier7/) · [HearthSim 回放说明](https://help.hearthsim.net/en/articles/8954837-are-replays-for-available-for-battlegrounds)

## 图 6 的逐回合近似值

**出处与口径。** 作者将总攻击加生命绘为对数纵轴。真人曲线标为同补丁公开统计，模型曲线来自三个主考场种子。两侧都只考虑该回合的存活者。作者未在图 6 给出真人每回合样本量、公开统计提供方、均值的精确聚合口径或人群分位定义细节。图中“前 1%”为标注的人群组，不能当成所有真人阵容的第 99 百分位。 [论文图 6](https://arxiv.org/html/2610.33845v1#A3.F6)

**数字化方法。** 从 arXiv 的原始 SVG 读取五条折线的 `path` 坐标，按渲染后的线型确认 `#999999` 点线为普通真人、`#555555` 虚线为前 1% 真人，三条实线分别为 `#cc79a7`、`#d55e00`、`#0072b2`。共有 15 个横轴等距顶点，从 `x=34.775075` 起步，每回合增加约 `9.513901`。取翻转前的 SVG 纵坐标，10 至 10,000 的主网格 `y` 依次为 `42.79253`、`69.28623`、`95.77993`、`122.27363`。逆变换 `10^(1 + (y−42.79253)/26.49370)`，以三位有效数字展示。SVG 的 SHA-256 为 `30b65e2eea8efe98927acba51f63a13034bdebbbfd5c6639cb8896959b30eb6c`。这些值来自绘制的聚合曲线，精度只描述图形读数。 [原始 SVG](https://arxiv.org/html/2610.33845v1/figA_turn_strength.svg)

| 回合 | 普通真人 | 前 1% 真人 | TA-1 | TA-11 | TA-23 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 4 | 5.04 | 5.31 | 5.28 |
| 2 | 6 | 6 | 12.7 | 6.24 | 6.60 |
| 3 | 15 | 15 | 26.4 | 19.1 | 19.4 |
| 4 | 26 | 28 | 47.3 | 39.4 | 39.6 |
| 5 | 41 | 49 | 80.2 | 67.6 | 69.0 |
| 6 | 70 | 86 | 129 | 106 | 114 |
| 7 | 122 | 161 | 220 | 180 | 197 |
| 8 | 222 | 324 | 420 | 374 | 379 |
| 9 | 464 | 772 | 848 | 1,080 | 1,040 |
| 10 | 917 | 1,860 | 1,400 | 2,790 | 2,830 |
| 11 | 1,750 | 3,560 | 2,060 | 5,940 | 7,080 |
| 12 | 3,050 | 5,800 | 2,890 | 11,100 | 15,500 |
| 13 | 4,610 | 7,370 | 3,970 | 18,300 | 29,400 |
| 14 | 6,120 | 8,500 | 5,370 | 28,000 | 46,500 |
| 15 | 7,240 | 7,910 | 7,100 | 39,100 | 61,300 |

TA-23 对前 1% 真人在第 9、11、15 回合的图上比值约为 1.34、1.99、7.75。论文的近似文字判断涵盖同量级上下浮动。后段比值描述各自仍存活样本的增长，模型在主考场遇到的是库对手，无法由此推断对真人的名次或胜率。

## 用公开聚合值可做的实验

在锁定的 253932 引擎里，以独立种子生成正常规则的脚本或同版本模型对局。记录每轮仍存活席位在招募结束时的总攻血、当轮存活数、酒馆等级和流派。以图 6 两条真人曲线做固定的敏感性目标，对模拟器生成的候选阵容按回合和总攻血重采样，报告实际遇到的强度分布、与目标曲线的偏差、受覆盖限制的回合及整局名次。图表聚合定义尚未确认时，可并列报告模拟器按回合的算术均值和中位数。若现有候选达不到目标的支撑区间，报告缺口并检查模拟运营能否生成相应强度。此实验只支持“图 6 聚合曲线校准的模拟代理对手”这个结论。训练库、选模和最终模拟评估需要分离来源或生成批次。只有获得独立的 `253932` 真人源局后，才能建立同补丁真人留出考场。

## 未发送的资料请求

### AutoTavern 作者

**Subject** Data and measurement details for a local reproduction of AutoTavern Figure 6

Dear Dr. Ma and Prof. Wang,

I’m reproducing the opponent calibration in AutoTavern on the historical 36.6.3.253932 simulator. Would you be willing to share the numeric source table for Figure 6, or the public data provider, sampling window, rating groups, per-turn sample counts and aggregation rule? I’d also appreciate the timing of the board snapshots and any aggregate curves you can share for Tavern Tier, tribe mix and purchases.

If available, anonymized samples or manifests for the training and exam opponent libraries would help us verify the matching procedure. Please let me know whether local model training and grouped evaluation are permitted and how you would like the data credited. Our current reproduction uses the public vector figure as an approximate aggregate target.

Thank you for your time.

### aferna6-cell/Replay

**Subject** Request for anonymized 36.6.3 Battlegrounds opponent snapshots

Hi,

I’m building a historical Battlegrounds simulator reproduction and saw the 1,032 games recorded in PR #114. Could you confirm whether those games used build 253932, and whether you can share a small anonymized set of Solo game snapshots for local training and evaluation? Stable anonymous game IDs, rounds, Tavern Tiers, ordered boards with card IDs, attack, health, golden status and visible keywords would be enough for a pilot. A note about the position of the snapshot relative to start-of-combat effects and how the original training and holdout groups were separated would be especially helpful.

If the logs cannot be shared, aggregate turn-level growth and leveling curves with counts would also be useful. Please let me know what data use and attribution you would permit.

Thanks for considering it.
