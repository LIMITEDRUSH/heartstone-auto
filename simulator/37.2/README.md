# Season 15 solo simulator

English · [<kbd>简体中文</kbd>](#简体中文)

The local candidate targets Hearthstone **37.2.0.258741**. It builds a separate native TavernGym extension from a pinned FreshTavern revision, the shipped English and Chinese card data, the client’s Battlegrounds XML and the gameplay changes in this directory. The published A1 and C1 checkpoints use the older environment. [Pinned implementation](https://github.com/take610/FreshTavern/tree/1bdf5fdf4e54d0031643bf4976310bda8474dc67) · [Client data](https://github.com/HearthSim/hsdata/tree/79371753e30aaeddf9d8bc33303813144bfc49ef) · [Gameplay patch](gameplay.patch)

| Area | Implemented and checked |
|---|---|
| Ordinary rotation | 267 published records, including returning cards, changes and removals. Several forms of Dark Paradox have separate IDs. Deities use the lobby mechanic. |
| New content | 66 ordinary minions, nine Tavern spells, 37 Minor cards, 44 Major cards and two heroes. Card identities, relevant stats, pool membership and executable handlers are checked. |
| Timewarped Tavern | Normal visits on turns 6 and 9, Chronum purchases, hero-specific visits and previous-game warband effects. Overflow purchases expand the hand. For a full hand, flat action 196 switches the visible ten slots, preserving hand order. |
| Keywords | Resilient halves incoming attack damage, rounded up. A Golden Mission minion can earn the reward again and retain unfinished progress. All four Elemental Invocations grant permanent stats and a keyword lasting until next turn on Elementals. |
| Heroes and Deities | Vanessa’s Discover tier follows the minions bought this turn. Eternus visits the Major shop on turn one and locks purchases for 45 Gold. N’Zoth awakens after three friendly Aberrations and can reawaken. |

The normal solo offer pool currently contains **97 Minor and 107 Major cards**. The patch notes list 205 before the December 1 server bans. Those bans remove Power of Sylvanas and Timewarped Looter. Both Kiri’s Double Eclipse trinkets are also excluded from offers. Gentle Djinni and The Last One Standing remain available. [Active bans](https://us.forums.blizzard.com/en/hearthstone/t/bans-what-and-where/151289). Timewarped Murcules supplies the additional Minor card. Both the release client and the official web catalog list it, and Firestone recorded 57 plays in its rolling three-day aggregate. The same aggregate records 14 plays of Timewarped Secrecy. Ten additional client entries require the Naga lobby type, which normal solo lobbies do not roll in this build. [Rotation records](../../results/patch-37.2/normal-rotation.csv) · [Official announcement](https://hearthstone.blizzard.com/en-us/news/24315645/) · [Card catalog snapshot](../../results/patch-37.2/official-timewarp-ids.json) · [Tracker evidence](../../results/patch-37.2/tracker-check.json)

The final build passed 913 Rust tests and 61 Python tests. A clean checkout produced the same source fingerprint as the installed extension. The Python environment completed 128 episodes and 3,465 legal actions. All 128 eight-player bot lobbies finished, between turns 13 and 21. [Test totals](../../results/patch-37.2/test-summary.json) · [Game results](../../results/patch-37.2/verification.json)

As of December 2, five release-build client sessions covered 132 of the 158 additions and 29 complete five-card menus. The 15 Minor menus included three Investment offers. The 14 Major menus included one after the same player bought Investment, and none showed Master Thief. All 36 reconstructible nonzero Resilient hits matched rounded-up half damage. An independent decoder found 94 matching boards across nine of 11 NetEase replay streams, including 439 minions and 17 Resilient flags. The replay and client samples overlap. [Shop evidence](../../results/patch-37.2/observed-offers.json) · [Damage checks](../../results/patch-37.2/live-evidence.json) · [December 2 verification](../../results/patch-37.2/dec02-training-gate.json)

The Rust suite exercises 290 active new normal or Golden card definitions through recruit and combat entry points. Separate assertions cover triggers including the four Invocations, Mission progress and Golden resets, the 45-Gold lock, and correct and incorrect guesses for both versions of Timewarped Holmes. Interactions such as the exact weighting of three-card Discovers still use the simulator's inferred rules. [Validation code](../../scripts/check_season15.py) · [Season mechanics](https://us.forums.blizzard.com/en/hearthstone/t/developer-insights-battlegrounds-season-15/168633)

**37.2 fine-tuning is on hold.** The paper-patch PPO runs and zero-shot transfer evaluations are documented in the [training report](../../results/stage-e/RESULTS.md). The patch notes and shipped data place the 3-Chronum Timewarped Master Thief in the Major pool. The release-day official catalog omits it. Its previous-warband effect is implemented and tested locally. The available player menus and public aggregate supply no positive live observation of this card. Exact conditional offer probabilities also lack a server reference. A release-build choice message from the Timewarped Tavern containing `BG34_Treasure_902`, or a Blizzard clarification about its offer status, would address the specific pool discrepancy. [Patch list](https://hearthstone.blizzard.com/en-us/news/24316976/) · [Verification results](../../results/patch-37.2/verification.json)

### Reproduce on Windows

Use PowerShell 7.4+, Git, uv and the project's Stage A Rust toolchain. From the repository root run the following commands. The preparation step verifies all three client input hashes before generating the table.

```powershell
./scripts/build_season15.ps1 -Step Prepare
./scripts/build_season15.ps1 -Step RustTests
./scripts/build_season15.ps1 -Step Wheel
./scripts/build_season15.ps1 -Step PythonTests
$runtime = "$env:USERPROFILE/.local/share/heartstone-37.2"
& "$runtime/.venv/Scripts/python.exe" -X utf8 scripts/check_season15.py "$runtime/alternative" "$runtime/inputs" --episodes 128 --require-training-ready
```

The last command returns 2 while the eligibility question is open. It writes the check results before returning. Code 1 denotes a validation failure. The engine source and binary can be compared using `taverngym.build_is_current(source_path)`. [Build script](../../scripts/build_season15.ps1) · [Runtime verification](../../scripts/check_season15.py)

### 简体中文

验收分为三层。第一层逐条核对正式客户端的卡号、属性、费用和公告轮换。第二层让本机引擎实际执行买牌、出牌、战斗、发现和跨回合触发，并测试金色随从。第三层用独立的正式服日志检查玩家看到的菜单和战斗结果。[普通卡池轮换](../../results/patch-37.2/normal-rotation.csv) · [运行结果](../../results/patch-37.2/verification.json)

最终构建通过了 913 项 Rust 测试和 61 项 Python 测试。训练环境完成 128 局随机动作测试，共执行 3,465 个合法动作。另有 128 场八人机器人对局全部打完，结算发生在第 13 至 21 回合。[本地测试汇总](../../results/patch-37.2/test-summary.json)

12 月 1 日的服务器热修禁用了希尔瓦娜斯之力和时空扭曲失落之城掠夺者。两种 Kiri’s Double Eclipse 饰品也在禁用名单中。热修后小型时空牌有 97 张，大型有 107 张。普通的时空扭曲窃取需要上一局至少有六个随从，另有测试覆盖这条供牌条件。暴雪还列出恩佐斯同时死亡和 Freedom Fighter 触发对象的问题，其中后者的具体错误触发集合尚未公开。[暴雪禁用名单](https://us.forums.blizzard.com/en/hearthstone/t/bans-what-and-where/151289) · [已知问题](https://us.forums.blizzard.com/en/hearthstone/t/372-highlights-known-issues/153567/1) · [时空酒馆机制](https://us.forums.blizzard.com/en/hearthstone/t/developer-insight-timewarped-tavern/154893)

截至 12 月 2 日，五个正式服日志目录覆盖了 158 项新增内容中的 132 项。按重连去重后，第 6 回合有 15 份完整时空商店菜单，第 9 回合有 14 份。每份都有三张随从和两张其他牌，费用顺序均为 2、2、1、1、1。三份小型菜单出现了时空扭曲投资，其中一局确认同一玩家买下投资后进入大型商店。14 份大型菜单均未出现大劫案。36 次可还原攻击力的非零坚韧直击均符合向上取整的减半规则，另有 11 次零伤害和 1 次缺少攻击力记录。网易录像中有 11 个包含新赛季内容的单排数据流，其中 9 个与现有考场匹配到至少一份阵容，共核对 94 份阵容、439 个随从及 17 个坚韧标记。录像与客户端样本存在重合。[时空商店菜单](../../results/patch-37.2/observed-offers.json) · [战斗日志核对](../../results/patch-37.2/live-evidence.json) · [12 月 2 日验收记录](../../results/patch-37.2/dec02-training-gate.json)

三张资料不一致的牌中，时空扭曲摩拉克力斯和时空扭曲秘术已经有实战使用记录。**时空扭曲大劫案**在公告和客户端中属于大型时空扭曲，官网卡库和现有实战记录均缺少这张牌。候选引擎暂按公告保留它，发现上一局阵容并保留属性与额外关键词的效果已通过本地测试。后续训练等这项供牌资格进一步确认。这里的实战抽样也不能代替每张金卡、每一种组合的逐事件复现。[国服补丁说明](https://hs.blizzard.cn/news/24316976/index.html) · [开发者机制说明](https://us.forums.blizzard.com/en/hearthstone/t/developer-insights-battlegrounds-season-15/168633)
