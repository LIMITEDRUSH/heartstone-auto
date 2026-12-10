# Full tavern from the first game

[中文](EVALUATION.zh-CN.md)

Each field uses the same 256 full starting lobbies across routes, training seeds and checkpoints. The original route uses simplified rules for the first 3M effective PPO decisions, then full rules. The direct route uses full rules throughout. At 3M each route restarts AdamW while keeping its weights. All training uses the seven native opponents.

## Matched final placements

6M is the primary comparison. The two earlier checkpoints describe the learning curve. A negative placement difference favors the direct route. Each interval resamples matched complete lobbies 10,000 times and conditions on the fixed checkpoints and field. Firestone uses 40 validation sources and 336 visible boards. Counts in the last two columns are first/top-four/eighth, each out of 256.

| Budget | Field | Seed | Curriculum mean | Direct mean | Direct − curriculum [95% CI] | Curriculum counts | Direct counts |
|---|---|---|---|---|---|---|---|
| 1M | Native scripts | 19001 | 5.742 | 5.977 | +0.234 [+0.004, +0.469] | 2/63/42 | 1/49/43 |
| 1M | Native scripts | 29003 | 7.441 | 7.996 | +0.555 [+0.449, +0.664] | 0/3/161 | 0/0/255 |
| 1M | Firestone | 19001 | 6.660 | 6.684 | +0.023 [-0.145, +0.191] | 0/10/72 | 0/9/72 |
| 1M | Firestone | 29003 | 7.555 | 7.996 | +0.441 [+0.359, +0.531] | 0/0/168 | 0/0/255 |
| 3M | Native scripts | 19001 | 5.559 | 4.324 | -1.234 [-1.492, -0.973] | 3/66/27 | 11/138/9 |
| 3M | Native scripts | 29003 | 5.539 | 6.914 | +1.375 [+1.082, +1.660] | 2/68/29 | 8/22/145 |
| 3M | Firestone | 19001 | 6.492 | 5.801 | -0.691 [-0.895, -0.492] | 0/10/63 | 1/49/31 |
| 3M | Firestone | 29003 | 6.418 | 7.559 | +1.141 [+0.973, +1.305] | 0/19/51 | 0/4/185 |
| 6M | Native scripts | 19001 | 2.906 | 2.645 | -0.262 [-0.508, -0.016] | 59/208/3 | 91/223/2 |
| 6M | Native scripts | 29003 | 3.344 | 5.137 | +1.793 [+1.473, +2.113] | 36/196/5 | 22/85/35 |
| 6M | Firestone | 19001 | 5.664 | 5.477 | -0.188 [-0.418, +0.039] | 0/53/29 | 4/70/27 |
| 6M | Firestone | 29003 | 5.508 | 6.730 | +1.223 [+1.027, +1.418] | 0/54/12 | 0/13/79 |

## Native bot reference

| Field | Mean | First | Top four | Eighth |
|---|---|---|---|---|
| Native scripts | 4.527 | 31 | 128 | 34 |
| Firestone | 6.445 | 0 | 24 | 67 |

## Voluntary upgrades

Ever and by R9 count a native-accepted Upgrade button press. The subsequent two columns split terminal outcomes for games with no voluntary upgrade. The free-adoption columns give adopted/eligible decisions, distinct turns and distinct lobbies. A single free upgrade can remain available for many decisions.

| Budget | Field | Seed | Route | Ever | By R9 | Eliminated without | Won without | Free decisions | Free turns | Free games |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | Native scripts | 19001 | Curriculum | 33/256 | 8/256 | 223 | 0 | 37/35577 | 37/1480 | 33/256 |
| 1M | Native scripts | 19001 | Direct | 256/256 | 256/256 | 0 | 0 | 126/1751 | 126/141 | 126/134 |
| 1M | Native scripts | 29003 | Curriculum | 0/256 | 0/256 | 256 | 0 | 0/4494 | 0/1004 | 0/253 |
| 1M | Native scripts | 29003 | Direct | 254/256 | 254/256 | 2 | 0 | 253/2338 | 253/259 | 253/255 |
| 1M | Firestone | 19001 | Curriculum | 12/256 | 6/256 | 244 | 0 | 12/29304 | 12/1260 | 12/256 |
| 1M | Firestone | 19001 | Direct | 256/256 | 256/256 | 0 | 0 | 123/1057 | 123/125 | 123/123 |
| 1M | Firestone | 29003 | Curriculum | 0/256 | 0/256 | 256 | 0 | 0/4321 | 0/1004 | 0/255 |
| 1M | Firestone | 29003 | Direct | 254/256 | 254/256 | 2 | 0 | 253/2325 | 253/258 | 253/255 |
| 3M | Native scripts | 19001 | Curriculum | 0/256 | 0/256 | 253 | 3 | 0/28579 | 0/1663 | 0/256 |
| 3M | Native scripts | 19001 | Direct | 0/256 | 0/256 | 245 | 11 | 0/32401 | 0/2101 | 0/255 |
| 3M | Native scripts | 29003 | Curriculum | 0/256 | 0/256 | 254 | 2 | 0/22822 | 0/1632 | 0/255 |
| 3M | Native scripts | 29003 | Direct | 256/256 | 256/256 | 0 | 0 | 0/0 | 0/0 | 0/0 |
| 3M | Firestone | 19001 | Curriculum | 0/256 | 0/256 | 256 | 0 | 0/23161 | 0/1333 | 0/256 |
| 3M | Firestone | 19001 | Direct | 0/256 | 0/256 | 255 | 1 | 0/23879 | 0/1521 | 0/256 |
| 3M | Firestone | 29003 | Curriculum | 0/256 | 0/256 | 256 | 0 | 0/18313 | 0/1352 | 0/256 |
| 3M | Firestone | 29003 | Direct | 256/256 | 256/256 | 0 | 0 | 0/0 | 0/0 | 0/0 |
| 6M | Native scripts | 19001 | Curriculum | 0/256 | 0/256 | 197 | 59 | 0/71123 | 0/2557 | 0/253 |
| 6M | Native scripts | 19001 | Direct | 0/256 | 0/256 | 165 | 91 | 0/85871 | 0/2588 | 0/253 |
| 6M | Native scripts | 29003 | Curriculum | 0/256 | 0/256 | 220 | 36 | 0/53681 | 0/2425 | 0/254 |
| 6M | Native scripts | 29003 | Direct | 256/256 | 256/256 | 0 | 0 | 338/7315 | 338/339 | 255/255 |
| 6M | Firestone | 19001 | Curriculum | 0/256 | 0/256 | 256 | 0 | 0/47438 | 0/1563 | 0/256 |
| 6M | Firestone | 19001 | Direct | 0/256 | 0/256 | 252 | 4 | 0/52465 | 0/1614 | 0/256 |
| 6M | Firestone | 29003 | Curriculum | 0/256 | 0/256 | 256 | 0 | 0/36729 | 0/1587 | 0/256 |
| 6M | Firestone | 29003 | Direct | 256/256 | 256/256 | 0 | 0 | 265/5905 | 265/265 | 256/256 |

## Recruit turns 7–9

Reached counts all 256 lobbies that entered this recruitment turn. Tier-one counts use observed end-of-recruit snapshots as the denominator. The paired JSON files also preserve entry and end tier histograms, warband size, the distribution of first-upgrade turns, and paired rate intervals.

| Budget | Field | Seed | Route | R7 reached | Tier 1 / observed | R8 reached | Tier 1 / observed | R9 reached | Tier 1 / observed |
|---|---|---|---|---|---|---|---|---|---|
| 1M | Native scripts | 19001 | Curriculum | 256 | 254/256 | 256 | 250/256 | 250 | 242/250 |
| 1M | Native scripts | 19001 | Direct | 256 | 0/256 | 256 | 0/256 | 250 | 0/250 |
| 1M | Native scripts | 29003 | Curriculum | 256 | 256/256 | 250 | 250/250 | 170 | 170/170 |
| 1M | Native scripts | 29003 | Direct | 245 | 2/245 | 43 | 0/43 | 0 | 0/0 |
| 1M | Firestone | 19001 | Curriculum | 256 | 256/256 | 256 | 253/256 | 245 | 239/245 |
| 1M | Firestone | 19001 | Direct | 256 | 0/256 | 255 | 0/255 | 242 | 0/242 |
| 1M | Firestone | 29003 | Curriculum | 256 | 256/256 | 250 | 250/250 | 188 | 188/188 |
| 1M | Firestone | 29003 | Direct | 246 | 2/246 | 46 | 0/46 | 1 | 0/1 |
| 3M | Native scripts | 19001 | Curriculum | 256 | 256/256 | 256 | 256/256 | 251 | 251/251 |
| 3M | Native scripts | 19001 | Direct | 256 | 256/256 | 256 | 256/256 | 253 | 253/253 |
| 3M | Native scripts | 29003 | Curriculum | 255 | 255/255 | 254 | 254/254 | 248 | 248/248 |
| 3M | Native scripts | 29003 | Direct | 250 | 0/250 | 226 | 0/226 | 134 | 0/134 |
| 3M | Firestone | 19001 | Curriculum | 256 | 256/256 | 256 | 256/256 | 242 | 242/242 |
| 3M | Firestone | 19001 | Direct | 256 | 256/256 | 256 | 256/256 | 255 | 255/255 |
| 3M | Firestone | 29003 | Curriculum | 256 | 256/256 | 256 | 256/256 | 251 | 251/251 |
| 3M | Firestone | 29003 | Direct | 256 | 0/256 | 220 | 0/220 | 119 | 0/118 |
| 6M | Native scripts | 19001 | Curriculum | 256 | 256/256 | 256 | 256/256 | 256 | 256/256 |
| 6M | Native scripts | 19001 | Direct | 256 | 256/256 | 256 | 256/256 | 254 | 254/254 |
| 6M | Native scripts | 29003 | Curriculum | 256 | 256/256 | 256 | 256/256 | 255 | 255/255 |
| 6M | Native scripts | 29003 | Direct | 256 | 0/256 | 253 | 0/253 | 235 | 0/234 |
| 6M | Firestone | 19001 | Curriculum | 256 | 256/256 | 256 | 256/256 | 255 | 255/255 |
| 6M | Firestone | 19001 | Direct | 256 | 256/256 | 256 | 256/256 | 251 | 250/250 |
| 6M | Firestone | 29003 | Curriculum | 256 | 256/256 | 256 | 256/256 | 255 | 255/255 |
| 6M | Firestone | 29003 | Direct | 256 | 0/256 | 254 | 0/254 | 229 | 0/229 |

[Preregistered exam](evaluation-protocol.json) · [1M JSON](evaluation-paired-1000000.json) · [3M JSON](evaluation-paired-3000000.json) · [6M JSON](evaluation-paired-6000000.json)

![Paired placement and upgrade differences](paired-learning-curve.png)
