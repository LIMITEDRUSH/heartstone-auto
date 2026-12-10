# Stage 5 source reserves on build 258741

[<kbd>简体中文</kbd>](#简体中文)

On December 5, 2026, the source-only intake admitted **10 original solo games and 87 opponent boards** from the local client. Seven games with 59 boards are reserved for a promotion comparison. The latest session supplies a separate reserve of three games with 28 boards. Both reserves have zero candidate-policy evaluations. [Allocation fixed before board inspection](intake-plan.json) · [Admission and hashes](intake.json) · [Independent decoder and seat draws](verification.json)

Both captures come from the same installation at later times than the earlier collection. Every accepted source has a non-spectator hero selection and an observed turn-one transition. An opening game seed, mode, build, scenario and timestamp-matched connection establish the source across segments. Two complete sessions were allocated to rules development. The existing Firestone and native training, validation and exam banks were held fixed. Every admitted board passed native readback and agreed with the historical extractor on source, turn, hero, tavern tier, positions, card IDs, attack, health, gold and visible keyword flags. Logged line-index timing witnesses and the anonymous bank files remain on the local machine. [Intake](intake.json) · [Independent decoder](verification.json)

## 简体中文

下表对应本机原生日志的两份独立预留。后续 Firestone 投递为该来源新增 185 个训练源局、40 个验证源局、39 个留出源局，两份原生预留仍各自封存。[新增 Firestone 数据与训练库](../firestone-dec05/README.md)

6 个会话包含 175 个开局或重连段。其中 171 段有普通单排和构建 258741 的明文标记，另 4 段为其他模式。171 段归为 37 个不同的普通单排开局键。其中 15 个来自已分给阶段 2 的规则开发会话，9 个有连接身份歧义，3 个缺少可核实的非观战开局，余下 10 个源局通过接入。身份歧义出现在同一服务器连接标识关联不同开局种子时，常伴随观战切换。旧原生日志已从安装目录轮替，旧源的完整原始服务器键表不可用。新源以新的日期和实际选英雄进入第一回合的记录、已知二进制与 XML 来源键，以及旧分区的完整可见阵容签名交叉核对。37 个开局键均未命中已登记的 Firestone 或 HSAR 开局键，旧分区提供 739 个不同的可见阵容签名。[来源台账](intake.json)

每个预留分区仅保存按原始源局分组、通过开战时点核验的对手阵容。若 PLAY 阵容在开战触发开始后才出现，要求与触发前 SETASIDE 模板中的实时攻血、金色及已记录关键词逐只唯一吻合。引擎逐条注入并读回，另一套原生日志提取器逐源逐回合复查 **87/87** 一致。两份预留库记录到第 14 回合。原生客户端和录像都未提供每个对手的排名分位，私有手牌和效果计数缺失。来自同一本机的后时段切分能够隔离原始对局，代表性仍限于这一采集来源。[独立核查](verification.json)

| 资料 | 源局 | 阵容 | 第 9 回合可抽源局 | 当前用途 |
|---|---:|---:|---:|---|
| Firestone 已有训练分区 | 47 | 391 | 20 | 训练对手及多样性诊断 |
| 新的晋级预留分区 | 7 | 59 | 2 | 按原始对局封存，等待方案晋级后进行配对模拟 |
| 新的后时段预留分区 | 3 | 28 | 2 | 独立隔离；第 7、12 回合各只覆盖 1 个源局 |

用正式采样器的抽取方法，在第 6–12 回合分别模拟 256 个大厅的七席抽取。Firestone 训练库每个大厅平均抽到 **5.78–6.42** 个不同源局。两个新预留分区的第 9 回合均只有两个不同源局可抽。增加模拟大厅能降低抽样噪声，仍需更多独立贡献者和中后期源局，才能对主档和挑战档进行有代表性的整局验收。现有分区无需使用任何候选的成绩即可重建。[逐回合抽样核查](verification.json)

### 来源补查

安装目录有 30 个 HSAR，11 个属于版本 37.2 的普通单排，均在旧台账内。文档中的盒子目录有 66 个 HSAR，历史本机 HSAR 归档有 84 个，两处均无当前版本单排。应用数据目录中的 HSAng/Replay 和文档下的 HSAng/records 都为空。68 个经许可的 Firestone XML 与旧登记文件哈希逐一吻合。HDT 的 BgsLastGames.xml 有己方终局、录制者评级与起止时间，可协助旧数据匹配，缺少逐回合的对手阵容。[原始清点](intake.json)

BattleBytes 的 12 月 5 日公开页显示 156 局的统计分母，并说明只保留最近 22 个赢家的阵容。其面向代理的文档提供每日聚合 JSON。单局训练复用权限及精确构建、排位分层还需对应来源确认。Tavern Ledger 提供个人导出。此次未发现有明确训练复用说明、满足精确构建及逐回合条件的额外公开数据集。[BattleBytes 展示页](https://battlebytes.net/boards/) · [公开统计入口](https://battlebytes.net/for-agents/) · [Tavern Ledger 导出说明](https://tavernledger.net/privacy/)

### 本地复核

在项目根目录使用既有 Stage A Python。备份保存在用户目录下的 `.local/share/heartstone-37.2/stage5-native-20261205/originals`，包含复现所用的 24 份原始日志。接入时核对压缩包的解压内容与原文件的 SHA-256。匿名库在同目录的 `banks`，逐行时点依据在 `timing-proof.json`。仓库只存预登记、脱敏摘要及程序。

```powershell
$py = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
& $py -B -X utf8 scripts/snapshot_stage5_client_inputs.py
& $py -B -X utf8 scripts/build_stage5_native_reserve.py
& $py -B -X utf8 scripts/verify_stage5_native_reserve.py
```
