# Two-turn recruitment assistance

[<kbd>简体中文</kbd>](#简体中文)

The fixed helper acts after the fork decision, during its remaining recruitment turn and the next one. At each eligible decision it receives the current player's visible numerical features, visible card IDs, the policy's filtered legal-action mask, the frozen policy's suggestion and the public card catalogue. Native entity IDs are read separately by the recorder after action selection. [Implementation](../../../scripts/fork_upgrade37_recruit.py) · [CPU checks](recruit-smoke.json)

## 简体中文

**介入时点。** 分叉当步按各自指定动作执行。辅助从下一次行动开始，持续到当前招募回合及下一招募回合结束。若中途淘汰，后续窗口记为缺失。所有待选菜单，包括时空、发现及指定目标，继续使用模型选择。模型建议升本、打出法术、购买法术、使用英雄技能或磁力时也沿用原动作。

**普通招募。** 当模型建议买卖、普通随从上场、刷新、冻结、移动或结束回合时，辅助先尝试打出手中可打的随从。满场时，若一个手牌随从的可见分数比最弱场上随从高至少 4 分，辅助先卖出弱随从。它也可买下当前付得起、可以填空位、满足换怪分差或可凑三连的随从，再在后续决策中处理上场。未找到填场或替换选择时，大部分动作回到模型，原建议单卖随从则结束回合。每次输出须在当前过滤后的合法掩码内。辅助固定选牌规则，对升本和留本两臂相同。

**可见分数。** 基础分为现有攻击力加生命值。圣盾加 `min(8, max(2, 攻击力))`，复生加 `min(6, max(1, 攻击力))`，烈毒或剧毒加 5，顺劈加 `0.5 × min(10, 攻击力)`。已有队友与候选卡的公开种族相交，每个队友加 1，最多 2 分。若英文规则文本同时含持续触发和属性增长的措辞，另加 4。可凑三连的商店候选在购买排序时加 8。以上是启发式权重，用来检验这种具体的短时干预。它对阵容联动、战斗触发和长期收益的建模有限。

**记录口径。** 每回合记录首个可见局面、普通商店和时空选项变化、实际买入／卖出／打出／磁力／时空选择，以及行动是否被辅助改写。商店记录按卡位、购买合法性和酒馆等级的变化去重，相邻多个决策看到一组货不会重复计为一轮新货。卡牌印刷等级高于分叉前酒馆等级是一个筛选标志，特效和时空选项也可能提供越级卡。普通招募主动结束时记录按键前的血量、护甲、总攻血、等级、金币和场上随从。当引擎没有给出可见的主动结束动作，该回合的结束快照留空。另记第 3 个招募回合的首次观测，以覆盖前两次战斗之后的状态。

买入和打出的随从在可用时按原生实体 ID 配对，分别检查该实体能否在当回合结束、整个辅助窗口结束时被追踪到。卖出、三连、磁力和变形都可能使原实体消失，法术及磁力附着物没有普通留场口径。同一实体的一条买入记录和一条打出记录对应同一张随从。显示卡牌的名称和可见阵容归属独立保留，手牌以当前可见页为准。四个正常 CPU 对局切片验证了 11 条相同实体的买入到打出路径。额外的可控满场小测试验证了买入、卖出、打出和该实体留场。[原生引擎小测试](recruit-smoke.json)
