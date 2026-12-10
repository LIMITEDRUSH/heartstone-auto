# Season 15 simulator coverage · 2026-12-01

English · [<kbd>简体中文</kbd>](#简体中文)

This page records the pre-upgrade audit of A1/C1. [37.2 implementation, tests and live validation](../../simulator/37.2/README.md)

The English patch notes list 158 additions across five sections. Each name resolved to a unique base Battlegrounds card ID in client build 258741. None of those IDs occurs in either the local A1/C1 simulator (36.6.3.253932) or upstream main (`1c2086a`, 37.0.2.256589). The additions comprise 66 ordinary minions, 9 ordinary tavern spells, 37 Minor Timewarp cards, 44 Major Timewarp cards and 2 heroes. Each ID is counted once, excluding golden variants. [Bilingual card-level comparison](cards.csv) · [Official patch notes](https://hearthstone.blizzard.com/en-us/news/24316976/) · [Upstream update](https://github.com/MCG-NJU/AutoTavern/commit/1c2086a997afde46d68c6c5992cab194ddcfce88)

Of 205 cards listed as new or returning for either Timewarp tier, 117 have an entry in the corresponding offer pool in both old simulators. All 24 listed removals still have entries in their old offer pools. Matching an ID and pool does not establish that its price, effect or lobby-specific eligibility is correct. For example, the old Power of George costs 2 Chronum and the 37.2 version costs 1. Timewarped Bloodbinder now gives Blood Gems when activated, while the old card does so at the start of the turn. [Season 15 developer notes](https://us.forums.blizzard.com/en/hearthstone/t/developer-insights-battlegrounds-season-15/168633)

In the installed simulator, the training config caps turns at 50 actions and inherits the disabled global Timewarp setting. In a paired runtime check over seeds 0–15, at turn 6 all 128 seats received a trinket under training rules. Enabling only `timewarp_enabled` gave all 128 seats both prompts. At turn 9 all 121 surviving seats under the enabled config queued a Timewarp and 120 also queued a trinket. In seed 12, buying Power of Elise during the Minor visit lowered the available Chronum from 2 to 1, left gold at 8 and added a second hero power. Leaving the visit then opened a trinket choice. This exercises the installed binary. The upstream comparison uses its checked-in card data and rules. [Original Timewarp implementation](https://github.com/MCG-NJU/AutoTavern/blob/fb61201a557ddd36a411cf44aac51ce4d9b606ce/docs/TIMEWARP.md)

The CSV contains the 158 additions and the 148 additional entries in the Timewarp return, change and removal sections. The pool columns test membership in the section's corresponding simulator pool and visit tier. The implementation flag comes from the installed engine. Card IDs and localized names come from [HearthstoneJSON build 258741](https://api.hearthstonejson.com/v1/258741/enUS/cards.json).

## 简体中文

37.2 公告列出的 158 项新增内容，在本机和上游模拟器的卡库里均按 ID 查无记录。新赛季列出的 205 张小型或大型时空商店卡，其中只有 117 张在旧版对应档位的候选池里。即使卡牌存在，价格和效果也可能过时。公告列为移出的 24 张牌仍在旧版对应的候选池中。[中英逐卡对照](cards.csv) · [国服补丁公告](https://hs.blizzard.cn/news/24316976/index.html)

现有引擎能在第 6、9 回合打开旧时空商店，用时光标记买牌，购买即施放的效果也能触发。A1/C1 的训练配置默认关闭全员时空商店。只打开开关会叠加旧赛季的常规饰品选择。第 15 赛季已轮出常规饰品，部分英雄依然能通过专属机制拿饰品。现有 TavernBench 成绩应归于原补丁，新赛季需要独立的卡池、效果和局面验证。
