# 37.2 真人录像数据授权请求

公开资料核对于 2026-12-02（多伦多）。用户报告已在另一台机器取得对本批 68 份 Firestone XML 的本地训练授权。原件保留本机。从此授权无法推定可对外发布源文件、训练权重或其他衍生品。Firestone 草稿作为历史留档，BattleBytes 请求仍待授权。

## Firestone 历史草稿

**To** support@firestoneapp.com

**Subject** Permission request for a small Battlegrounds 37.2 replay export

Hi Firestone team,

I’m working on an offline Hearthstone Battlegrounds research project that trains and evaluates a policy in a local simulator. Would Zero to Heroes provide an anonymized export, or authorize a specific retrieval method in writing, for player-contributed Solo matches from build 37.2.0.258741?

We’d like to start with one to three complete games to verify that the recorded boards can be reconstructed. If that works and you approve a larger sample, games across finishing places would help us measure ordinary midgame progression alongside the Perfect Games examples. A stable anonymous match ID, exact build and ruleset or hotfix if known, mode, turn, both players’ Tavern Tiers, and ordered boards with card IDs, attack, health, golden status and visible keywords would cover the core need. Could you also indicate whether each snapshot is from before start-of-combat effects or at the first attack? Hero powers, trinkets and enchantments are useful where available.

May we use the supplied records for local model training and evaluation and report aggregate results with attribution to Firestone? Separately, would you permit publishing the trained model weights in our public project repository? The source records would stay private. Please let us know what access method, retention limits, attribution or player-consent conditions you would require.

Thanks for considering it.

## BattleBytes

**To** hello@akivasolutions.com

**Subject** BattleBytes data request for offline Battlegrounds simulator research

Hi BattleBytes team,

I’m working on an offline Hearthstone Battlegrounds research project and would like to test whether our simulator can reconstruct the per-turn opponent boards shown in your Winning Boards replays. Could Akiva Solutions provide a small anonymized export of Solo games recorded on build 37.2.0.258741, or grant written permission to use a specific export or download method?

One to three complete games would be enough for a pilot. We would need the exact build per game, an anonymous match ID that stays the same across its turns, round number, Tavern Tier, and ordered opponent boards with card ID, attack, health, golden status and visible keywords. Can you confirm when the displayed opponent board is sampled relative to start-of-combat effects and the first attack? If the pilot works, would it be possible to include a broader sample of wins and losses, particularly turns 7–12 where the games reached them?

May we use those records for local training and evaluation and report aggregate results with attribution to BattleBytes? Separately, would you permit publishing the trained model weights in our public project repository? A derived board-only export is fine and the source records would stay private. Please let us know what use, access, retention, attribution or player-consent conditions would apply.

Thank you.

## 网易盒子与客户端日志自愿贡献

可以先提供一局已经同意用于研究的普通单排，附对应的 `.rp` 或 HSAR 和该会话的 `Power.log` 或 `Power_old.log`。本机实际找到的路径包括游戏安装目录下的 `HsReplay`、`Logs/Hearthstone_…`，以及文档里的 `HSAng/replays`。盒子头部的 `37.2.0.0` 标识大版本，原生对局字段 `BuildNumber=258741` 可确定精确构建。若是观战或重连，请一并说明。普通败局与胜局都有价值。

原始文件可能含其他玩家标识，使用录制者同意的私下交接方式。可随文件说明允许的用途，例如本地训练、独立评估、发布汇总指标，另行指明是否同意公开衍生阵容或模型权重。盒子支持从对局分享录像 ID，录制时需要启动盒子。单个分享 ID 可帮助找到录像，实际接入需要取得能解析的导出并核对权限。 [盒子团队的更新说明](https://www.iyingdi.com/tz/post/5510733)

## Tavern Ledger 自愿贡献

- 请已有记录的玩家自愿提供自己玩过的 37.2.0.258741 单排对局，从本机的 %APPDATA%\TavernLedger\games.jsonl 复制指定局的记录。已上传的玩家也可从账户页用 “Download my data” 导出，再单独拣出所选对局的完整记录。账户导出包含账户与会话等附加信息。普通账号的完整线上记录通常保留 28 天，本机历史可直接导出。 [Tavern Ledger 隐私政策，第 2、6、7 节](https://tavernledger.net/privacy/)
- 请玩家去除显示名、BattleTag、账号及会话资料和精确开局时间，保留匿名局号、版本、单排模式、名次和完整回合数据，并明确同意内部训练、评估以及发表汇总指标。正常输赢都有价值。账户的 Tavern Ledger 模型训练选项授权的是该平台自身的用途。 [Tavern Ledger 使用条款，第 3–6 节](https://tavernledger.net/terms/)
- 先选一局与对应原生 Power.log 核对构建、回合、阵容、酒馆等级和采样时点。平台的模拟准确率考场以首次攻击时阵容为输入，并跳过开战效果。若所提交字段也在该时点采样，先按该时点验证，确认可重建开战效果前的状态再加入现有开战前阵容库。 [Tavern Ledger 模拟准确率与采样时点](https://tavernledger.net/accuracy/)

## 核对依据与接入条件

- Firestone 的开发者条款第 7 节要求就下载、抓取等行为取得明确的事先书面许可。2026-12-02 的滚动索引观察为 1,000 条记录中有 68 个不同 reviewId 标为 258741。本轮聚合审计使用用户授权的本地原件，核得 67 份普通单排和 1 份好友单排。滚动索引的实时数量尚未复核。 [Firestone 条款第 7 节](https://raw.githubusercontent.com/Zero-to-Heroes/firestone/master/tos.md#L35-L43) · [Firestone FAQ](https://www.firestoneapp.com/faq) · [Perfect Games 滚动索引](https://static.zerotoheroes.com/api/bgs/bgs-perfect-games.json) · [本地字段审计](firestone-258741/field-audit.json)
- BattleBytes 的 912 局为 2026-12-02 页面所列 37.2 与 37.0.2 合计。赢局展示来自站方录制者，公开说明的窗口为其最近 40 个第一名。站方隐私页区分公开重放与内部完整记录，并说明完整记录用于该站模型。公开的 Alpha 条款和 For agents 页面未列逐局重放训练许可。联系渠道来自运营方 Akiva Solutions LLC 官网。获得明确范围和逐局构建号后，再确认阵容时点。 [Winning Boards](https://battlebytes.net/boards/) · [抽样方法](https://battlebytes.net/methodology/) · [隐私说明](https://battlebytes.net/privacy/) · [Alpha 条款](https://battlebytes.net/terms/) · [For agents](https://battlebytes.net/for-agents/) · [Akiva Solutions 联系方式](https://akivasolutions.com/)
- 验收时登记来源、匿名对局 ID、供稿人允许的用途、构建与热修状态、快照时点以及缺失字段。用原始源对局分组并跨工具去重，再分训练、选模与封存。 [Firestone 接入记录](firestone-258741/release.json)
