# 37.2 真人前 10%／前 1% 数据和考场缺口

12 月 5 日更新。两批 Firestone 合并后的训练分区有 232 个对局、2,014 份可注入阵容。新训练分区 185 局中，至少 171 局录制者为第一，另 14 局无法验证最终名次。原始对局和录制账号已隔离，仍需要与目标区服对应的人群分母、积分阈值及不同名次的普通对局。[新批次接入与独立复核](firestone-dec05/README.md)

2026-12-02 核查。目标是客户端 `37.2.0.258741` 的普通单排，在**同一区服、同一时间窗和同一评分口径**中衡量活跃玩家前 10% 与前 1%。本轮未验证到有活跃玩家分母的同区同窗 P90/P99，也未找到能按这两个分位拟合第 6–12 回合成长的公开数据。已有精确构建的真人阵容可用于同版本训练和固定模拟对照，其实际采样群体与目标分位尚未建立对应。 [匿名统计与缺口字段](data-coverage.json)

## 公开来源能用到哪里

| 来源 | 已核验范围 | 可以补的字段与限制 |
| --- | --- | --- |
| 暴雪官方榜／国服官方榜 | 分区的公开榜名次和外显赛季积分。暴雪区分外显积分和用于匹配的隐藏评分。赛季开始外显积分重置。 [官方榜](https://hearthstone.blizzard.com/en-us/community/leaderboards?region=US&leaderboardId=battlegrounds) · [国服榜](https://hs.blizzard.cn/community/leaderboards/) · [评分口径](https://news.blizzard.com/en-us/article/23523064/developer-insights-hearthstone-battlegrounds-rating-system-update) · [37.2 公告](https://hearthstone.blizzard.com/en-gb/news/24315645) | 可验证某区某时点的绝对榜名次。公开榜缺榜外活跃人数，榜单长度不能作为区服活跃玩家分母。外显积分与隐藏匹配水平须分别表述。 |
| HearthSim / HSReplay Tier7 | Season 15 英雄和流派页存在。官方支持中心说明每个英雄有升本频率图，终局示例反映该流派的典型牌，Play Impact 衡量打出一张牌与整局最终名次的关联。独家全局与个人统计属于 Tier7 产品。 [Season 15 英雄页](https://hsreplay.net/battlegrounds/heroes/) · [Tier7](https://hsreplay.net/battlegrounds/tier7/) · [升本定义](https://help.hearthsim.net/en/articles/3799260-how-do-i-interpret-the-when-to-tavern-up-chart) · [Play Impact 定义](https://help.hearthsim.net/en/articles/3799569-what-does-play-impact-mean) | 可向运营方索取精确构建、区服、观察窗、评级方法与样本分母下的升本、种族及成长聚合。公开页未核实有没有满足四个条件的样本。打出牌的指标不等于有购买机会时的购买率。官方明确没有战棋逐局回放页。 [回放说明](https://help.hearthsim.net/en/articles/8954837-are-replays-for-available-for-battlegrounds) |
| HSBG.cards | 12 月 2 日查看的公开英雄页显示 534 场样本并提供赛季和积分筛选。网站明确 Top 200 是该区服当天官方榜第 200 名的绝对积分线，统计来自安装并共享的玩家；种族统计仅计第 8 回合仍在场的阵容。报告可含构建、已知区服、时间、升本首达回合、场内种族，以及 Timewarp 报价与购买。 [公开统计](https://hsbg.cards/stats/heroes) · [报告字段及分组定义](https://hsbg.cards/privacy#match-stats) | 可请运营方针对 258741 单独导出同区同窗的升本时点、场内种族和时空商店聚合，并说明覆盖人数和停止共享等抽样偏差。Top 200 与百分位各有独立定义。上报含本人终局阵容，缺对手完整阵容以及普通商店逐次购买，不能提供所需逐回合攻血分布或独立考场。卡牌 API 与网站的训练数据使用范围另行核对。 [API](https://hsbg.cards/api-docs) · [条款](https://hsbg.cards/terms) |
| Firestone／其公开统计衍生站 | Firestone 官方文档说明应用可看对手最近阵容、升本时点和阵容总属性，对手评级来自公开榜的名称匹配。Battlegrounds Buddy 的说明称基于 Firestone 社区数据，可按版本时期与最高 1% 的评级档筛选。未核验相同区服、分位样本分母和逐回合攻血或购买导出。 [Firestone 功能](https://github.com/Zero-to-Heroes/firestone/wiki/Firestone-features#battlegrounds) · [Battlegrounds Buddy 数据说明](https://bgbuddy.gg/about) | 可向 Firestone 核实分位档的母体并索取有普通胜负的匿名聚合。公开终局流派频率、英雄选择率、单卡表现和单场升本记录不能推出目标分层的购买频率或强度分布。本地 68 份获准 XML 的权限按本批记录，外部衍生发布需有相应许可。 [Firestone 条款](https://raw.githubusercontent.com/Zero-to-Heroes/firestone/master/tos.md#L35-L43) · [本批范围](../diagnosis-37.2/opponents/export-requests.md) |
| BattleBytes | 12 月 2 日页面的 912 局混合 37.2 和 37.0.2，统计窗口在新补丁不足 150 局时纳入上一补丁。公开升本与战前板面指标按冠军、前四、后四分组，报告来自自愿分享的录制者。 [抽样](https://battlebytes.net/methodology/) · [升本和强度](https://battlebytes.net/leveling/) | 指标口径可参考。该方内部记录含补丁、商店和买卖，适合询问运营方是否能单独切出精确构建、区服、评级范围与回合。当前公开表无目标分组，训练复用范围待确认。 [字段](https://battlebytes.net/privacy/) · [授权草稿](../diagnosis-37.2/opponents/export-requests.md) |
| Tavern Ledger、网易盒子、原生日志 | 可从获准玩家的自有导出核对本人视角、商店动作、遭遇阵容及构建，具体字段取决于来源。Tavern Ledger 文档说明平台账户报告没有玩家评级，需由玩家另行提供本机赛前评级或分组证明。其战斗准确率考场的阵容取于首次攻击时。 [Tavern Ledger 导出](https://tavernledger.net/privacy/) · [快照定义](https://tavernledger.net/accuracy/) · [项目来源核查](../../REAL_BOARD_SOURCES.zh-CN.md) | 最适合补可追溯的普通输赢和完整决策，但自愿样本仅对其抽样范围有代表性。正式用于分位校准前仍需同区同窗的分位门槛及来源。 |

## 本地已有记录的可用边界

Firestone 的 68 个本地文件是 Perfect Games 精选，覆盖 67 个普通单排来源和 1 个好友单排来源。严格的普通单排分组为训练 47 局、391 个阵容，选模 10 局、94 个阵容，留出 10 局、93 个阵容。原生库 v2 为训练 4 局、28 个阵容，其中 2 局为观战片段，另有选模 1 局、9 个阵容，既有封存 11 局、116 个阵容。两个来源之间此前核对未发现游戏标识或整板重合。Firestone 的录制者积分不能映射给当局对手。两份留出数据已配置并用于现有项目考场，适用于比较固定策略和同构建回归。缺少按目标排位分层、能追踪连贯招募行为且尚未用于项目选模的真人源局。 [Firestone 拆分](../diagnosis-37.2/opponents/firestone-258741/release.json) · [本机来源](../diagnosis-37.2/opponents/v2/provenance.json) · [既有 Firestone 考场](../stage1-scale-37.2/evaluation/firestone/protocol.json) · [本机考场](../stage1-scale-37.2/README.md)

下表只重算已获准本地使用的**训练分区**，按快照观测者实际遇见的对手统计。每行分别列出该回合有可用阵容的独立源局数和可见随从总攻血中位数。回合缺失与淘汰均会影响入样。统计只描述各库的强度和覆盖，不能标注前 10% 或前 1%。机器表另有四分位、期末酒馆等级分布和阵容中某种族至少出现一只的计数。多种族卡可计入多个类别，期末等级不表示该回合发生过升本。 [摘要与输入哈希](data-coverage.json)

| 回合 | Firestone 训练源局数 | 总攻血中位数 | 本机 v2 训练源局数 | 总攻血中位数 |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 30 | 55.5 | 2 | 112.5 |
| 7 | 35 | 86 | 2 | 168 |
| 8 | 26 | 146.5 | 3 | 192 |
| 9 | 20 | 299 | 3 | 505 |
| 10 | 22 | 526.5 | 2 | 647.5 |
| 11 | 24 | 858 | 2 | 1,611 |
| 12 | 15 | 1,810 | 2 | 1,813 |

## 逐字段补齐与独立验收

| 缺字段 | 可执行的补齐方式 |
| --- | --- |
| 活跃人群与 P90／P99 | 固定区服、UTC 起止、普通单排和 258741 及可区分的热修。请运营方报告在窗口有完成局的去重账户数、预先约定的赛前外显积分观测时点、分位切点和并列人数。每账户在估计分位时等权。若采样母体仅覆盖 tracker 用户，单独标成该用户群比例。评分类型、分组定义与样本量必须一并保留。 |
| 第 6–12 回合升本 | 向 Tier7、HSBG.cards 或 BattleBytes 索取群体切片。每回合分别计完成招募的人数、回合起止等级、至少升本一次的人数，以及累积首达 T3–T6 的比率。用连续录像交叉核对。对手逐回合的快照可能来自不同席位，不能用它们差分作同一人的升本节奏。 |
| 场内种族与阵容种族 | 场内统计每种族出现的大厅覆盖；阵容统计每轮存活玩家阵容的种族、多种族与混合构成。HSBG.cards 可补第一项及其第 8 回合选择口径，逐回合结构要从合格完整对局补。把场内可用性与玩家选用分开记录，并按目标人群加权。 |
| 普通与时空购买率 | 用有商店动作的自有或志愿完整记录，或询问 BattleBytes 等运营方。分别计每个存活招募回合的普通随从/法术购买次数，以及给定可购买报价时的每卡购买率。保留不同刷新、报价来源和金币可支付状态。时空按 Chronum 和实际访问轮次单列，HSBG.cards 已记录报价与购买，可请求聚合。获得或打出卡牌、发现选卡、卖出均独立记数。 |
| 阵容强度分布 | 采用开战触发前的站位、可见关键词、金色、实时攻血，附每回合存活、采样成功数与缺失原因。分位人群内同时报告总攻血分布和同规则模拟的战斗强度，保留序位、英雄、等级和时空卡影响。针对仅首次攻击前采样的来源先核对是否已结算开战效果。旧版论文图 6 只描述旧版幸存者的聚合结果。 |
| 独立真人考场 | 在看到候选胜负前按源对局去重和划分。使用不同贡献者或时段补充普通胜负，避免同一场的重连、观战和多工具记录跨组。预先固定对手人群、同规则脚本与现有模型对照、整局名次和配对种子。对真人实际对局与模拟注入分别出成绩。模拟对手用独立种子只能建立模拟随机性独立，真人来源也必须分离。 |

如先用现有库推进实验，报告可写“37.2 本机／Firestone 真人阵容代理考场”。前 10% 与前 1% 的标签待相应分组母体和独立来源核实后再使用。
