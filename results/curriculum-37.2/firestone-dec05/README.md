# December 5 Firestone replay intake

[<kbd>简体中文</kbd>](#简体中文)

The local delivery contains 265 XML files for Battlegrounds build 258741. The allocation was frozen from game and recorder identities before using placements or inspecting the new holdout for model performance. Regional player percentiles and server hotfixes are unavailable from the file headers. [Allocation protocol](identity/protocol.json) · [Source audit](identity/audit.json)

All 264 ordinary solo games supplied usable pre-combat boards. The new partitions contain 1,623 training boards from 185 games, 336 validation boards from 40 games and 342 held-out boards from 39 games. Adding the earlier training records gives 2,014 boards from 232 games. The recorder won 171 of the new training games. The remaining 14 logs end without a verified placement. Two live Timewarped Thief Discover menus exposed a slot-sampling error in the frozen simulator. [Native readback](banks/release.json) · [Recorder outcomes](identity/train-terminal-all-c9ea5ce64487.json) · [Live rule checks](rules/README.md)

## 简体中文

### 对局身份与分区

原件共 3,804,395,738 字节，全部为构建 258741、场景 3459。其中 264 局是普通单排，另有 1 局友谊赛。265 个文件的字节哈希和原始对局键分别唯一。对照此前 68 局 Firestone、从旧安装日志存档恢复的 16 局、与其重合的 11 局盒子录像，以及近期登记的全部 37 个原生开局键，未发现同一局重复投递。[身份核查](identity/audit.json)

先按原始对局和录制账号分组，再根据事先写定的规则分配用途。身份初筛给训练 185 局、验证 40 局、留出 39 局；训练与验证各有一位旧录制者，均留在先前所属的分区。39 个留出账号均未出现在此前的 Firestone 投递中。文件哈希到本机原件的映射、账号分组和实际阵容库仅存本机。验证和留出由同一来源采集，能测试未见账号和对局上的泛化；地域、段位和采样方式仍影响成绩能推广到哪些玩家。[冻结方案](identity/protocol.json)

| 新分区 | 独立源局 | 录制账号 | 可注入阵容 | 第 6 回合 | 第 9 回合 | 第 12 回合 |
|---|---:|---:|---:|---:|---:|---:|
| 训练 | 185 | 158 | 1,623 | 135 | 96 | 93 |
| 验证 | 40 | 40 | 336 | 30 | 17 | 20 |
| 留出 | 39 | 39 | 342 | 31 | 21 | 17 |
| 合计 | 264 | 237 | 2,301 | 196 | 134 | 130 |

每份阵容是录制者某一回合实际遇到的一套对方阵容。仅在开战触发前后能唯一匹配站位、随从身份、金色、攻血与记录的关键词时纳入。2,323 份快照满足 XML 时点条件；其中 17 份第 1–2 回合快照与旧库或其他分区的阵容相同，另有 5 份含引擎无法加载的随从。最终 2,301 份全部通过原生注入读回，覆盖 11,355 个随从实例，其中 1,266 个金色、340 个带坚韧。对含内联玩家标签的重连记录另走一遍回合恢复，264 局的严格阵容结果全部一致。七席真人阵容的原生训练库小测完成 4 局、238 次席位回合注入。[结构验收、丢弃原因与各回合分母](banks/release.json)

另用逐事件解析核对六份训练录像的 46 份入库阵容，221 个随从的英雄归属、酒馆等级、站位、身份、攻血、金色与坚韧均得到复核。上述 5 份无法加载的阵容涉及无情的哨卫、营火幽影和幽灵伊米亚人；三者在冻结引擎中均为已登记但未实现的普通卡，训练分区各排除一份。[抽查与缺卡明细](banks/raw-spot-check.json)

每回合独立抽取七席，能复现这些战斗面对的可见阵容。对手的手牌、使命计数、跨回合金币运营仍有缺失。对手英雄保留作来源信息，模拟席位沿用引擎英雄。训练、验证与留出的阵容文件及原始 XML 均仅在本机保存。

### 训练对手增加了多少

把新增训练分区与首批 47 局、391 份阵容合并，得到 **232 局、2,014 份阵容**。第 9 回合可抽的源局从 20 个增至 116 个。在固定的 256 次七席抽样中，每桌该回合抽到的不同源局由平均 6.15 个增至 6.81 个。[原抽样结果](../stage5/verification.json) · [合并库哈希与逐回合结果](combined-training.json)

原有两颗阶段 2 模型各打了 32 个相同种子的大厅，在实际对阵后读取对手阵容。合并前后均用相同模型、引擎、种子和七席抽样方法。下表为对方场上可见随从的总攻血中位数，括号内是该回合取得实际遇敌记录的大厅数。后期仅统计存活至该回合的模型；总攻血不能计入圣盾、站位和手牌的战斗价值。[原库遇敌](../stage4/encounters.json) · [合并库遇敌](combined-training.json)

| 回合 | 合并库中位数 | 种子 19001 实际遇敌 | 种子 29003 实际遇敌 |
|---|---:|---:|---:|
| 7 | 90 | 86（32） | 90（32） |
| 8 | 153 | 174（32） | 177.5（32） |
| 9 | 323 | 312（32） | 303（32） |
| 10 | 644 | 716（31） | 527（30） |
| 11 | 1,278 | 1,441（21） | 1,375（27） |
| 12 | 2,249 | 2,095.5（10） | 2,008（17） |

第 6–11 回合有实际遇敌快照的大厅数与进入该回合的大厅数相同。第 12 回合两颗模型分别有 11 和 18 局进入招募，各有 1 局未保留可核验的战斗快照，按实际取得的 10 和 17 个样本计算中位数。

### 真人招募与段位

从 185 局训练录像恢复第 6–12 回合的 842 个完整招募回合，确认 2,557 次普通随从或酒馆法术购入。每笔购入均要求同一目标在该次购买中从酒馆转入录制者手牌。按预先固定的源局键抽取 12 局，由另一种 XML 遍历方式核对升本、刷新、商店报价、购买与入手。以第 9 回合为例，117 个完整招募回合的结束酒馆等级分别为四本 10 局、五本 54 局、六本 53 局。这些是录制者的招募决策，与前表中录制者面对的对方阵容分别统计。

**训练录像中至少 171/185 局由录制者获得第一名。** 最初仅识别出 70 个第一。复核发现，重连会把录制者与另一位玩家的字段内嵌在同一游戏实体中。按玩家实体 ID 分开记录、定位其实际控制的英雄，并同时核对游戏结束、玩家终态和最终名次后，增加了 101 个可验证的第一。其余 14 局最后记录为认输，均缺少完整终局的名次证据。两套解析对 185 局逐一复核，结果一致。这个来源能补充赢家在中后期如何运营的样本；七个对手各自的积分和本区活跃天梯的分母仍不明。第 6–12 回合两批累计得到 1,087 个完整招募回合和 3,244 次购入。[基于重连恢复的完整统计](recorder-profile-v2.json) · [185 局独立复核](identity/train-terminal-all-c9ea5ce64487.json)

### 阶段 2 与阶段 3

仅检查新训练分区的时空酒馆菜单。取自 185 局的 185 份完整第 9 回合大型菜单中，普通「时空扭曲窃取」出现 17 次，「时空扭曲大劫案」本体出现 0 次。四局可以连起普通法术的购买、入手、施放、三选一与所选随从 20/20 入手。其中两次三选一各列出三个不同实体，两项具有相同卡号。冻结引擎抽选时按卡号去重，在相同条件下永远不能给出这两个菜单。录制者上一局是否相邻、前局阵容有几只、两种法术的正式服条件概率仍须分别验证。新训练录像还提供了 61,066 份客户端操作菜单和 4,845 个选择包；敌方悬停画面、手牌和隐藏计数器仍缺直接证据。[实录菜单及选择](rules/live.json) · [旧引擎对人数边界的预测](rules/native.json)

修正后的独立引擎 `9c922eea7412b96a` 将普通法术的发现候选按上一局的随从实例抽取。对两份重复卡号的实录菜单，各构造一个有六只随从的前局，用相同的 32 个种子复测。旧引擎分别 0/32、0/32 次生成相同三项，新引擎分别 19/32、20/32 次生成（含相同卡号的张数，忽略展示顺序）。连同两份无重复实录，候选共验证 384 个合法选择，所点选的实体均以 20/20 入手。这些受控前局检验一组菜单是否**可能出现**；具体前局六只随从是构造的，未据此估计正式服概率。两颗模型继续归属旧引擎 `6c2afe6701810e7c` 的限定首局成绩单。[两引擎逐例对比](rules/README.md) · [修正与重建方法](engine-966/README.md)

候选引擎通过 916 项 Rust 和 61 项 Python 测试。另用原有、候选两个引擎各自运行八个相同种子的八席脚本首局，八席均无前局阵容。8,592 次决策的行动席、动作、合法菜单、观测、原生状态逐步一致，64 个最终席位名次全部相同。这个回归覆盖所测首局；跨局前置条件和人群分档仍缺证据，本轮新增有效 PPO 决策为零。[构建与全套测试](engine-966/candidate.json) · [双引擎冷首局逐步对照](rules/cold-wheel-regression.json)

### 本机复核

在项目根目录用已有 Stage A Python 运行。两次检查均只使用冻结的训练源局。逐卡购买及分回合汇总在 `recorder-profile-v2.json`；合并库位于本机 `.local/share/heartstone-37.2/firestone-dec05/combined-training/train.json`。

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$data = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/firestone-dec05'
$report = 'results/curriculum-37.2/firestone-dec05'
$release = Get-Content "$report/banks/release.json" -Raw | ConvertFrom-Json
& $py -B -X utf8 scripts/profile_firestone_training_bank.py --xml E:/Downloads/Firestone-37.2-New-2026-12-05 --bank "$data/banks/train.json" --roles "$data/roles.json" --bank-sha256 $release.roles.train.sha256 --roles-sha256 $release.roles_sha256 --out "$report/recorder-profile-v2.json"
& $py -B -X utf8 scripts/verify_dec05_combined_training.py
```
