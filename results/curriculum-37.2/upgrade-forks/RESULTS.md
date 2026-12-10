# Upgrade now or take one alternative action

[<kbd>简体中文</kbd>](RESULTS.zh-CN.md)

Both frozen 6M policies visit their own diagnostic lobbies under full 37.2 rules. Each selected legal state supplies the same initial choices in four arms and three paired futures. Stay takes the model’s highest-scoring legal non-upgrade action once. All continuations can upgrade later. The temporary helper can change recruitment actions during the remaining part of the fork turn and the following turn.

## Starting states

The ranges give minimum / median / maximum among selected states. The growth tag matches recurring stat-gain wording in public card text for a minion already on the board. Its effect need not be active.

| Seed | Halls | States | Episodes/arm | Health | Board size | Board stats | States with tracked growth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 19001 | 48 | 144 | 432 | 24/30/30 | 0/4/7 | 0/26/183 | 76 |
| 29003 | 48 | 192 | 576 | 9/30/58 | 0/4/7 | 0/33/209 | 101 |

## Final placements

Rates and means give each original hall equal weight. The analysis first averages paired futures within a state and states within a hall. Placement measures the completed game. The 95% intervals resample whole halls 10,000 times and condition on the checkpoint and the fixed Firestone validation bank of 40 source games. All subgroup comparisons are descriptive. Raw event counts are available in the JSON.

| Seed | Arm | Mean placement [95%] | First % | Top four % | Eighth % |
| --- | --- | --- | --- | --- | --- |
| 19001 | Stay · model | 5.660 [5.400, 5.917] | 0.2 | 22.9 | 9.7 |
| 19001 | Upgrade · model | 5.984 [5.743, 6.218] | 0.5 | 17.8 | 16.7 |
| 19001 | Stay · assist | 5.674 [5.447, 5.898] | 0.2 | 21.1 | 10.0 |
| 19001 | Upgrade · assist | 5.884 [5.662, 6.111] | 0.7 | 20.1 | 17.4 |
| 29003 | Stay · model | 6.859 [6.649, 7.059] | 0.2 | 3.1 | 36.8 |
| 29003 | Upgrade · model | 6.878 [6.694, 7.062] | 0.2 | 3.0 | 39.9 |
| 29003 | Stay · assist | 6.849 [6.655, 7.038] | 0.0 | 5.9 | 38.7 |
| 29003 | Upgrade · assist | 6.795 [6.580, 7.002] | 0.0 | 5.2 | 37.3 |

## Paired effects

Negative placement favors the first action or treatment in the contrast. Rate differences are percentage points. The interaction subtracts the helper gain after stay from its gain after upgrade. Its direction and uncertainty measure whether this specific helper changes the relative value of upgrading.

| Seed | Contrast | Placement Δ [95%] | First Δpp | Top four Δpp | Eighth Δpp |
| --- | --- | --- | --- | --- | --- |
| 19001 | Upgrade − stay, model | +0.324 [+0.097, +0.553] | +0.2 | -5.1 | +6.9 |
| 19001 | Upgrade − stay, assist | +0.211 [+0.063, +0.359] | +0.5 | -0.9 | +7.4 |
| 19001 | Assist effect after stay | +0.014 [-0.169, +0.199] | +0.0 | -1.9 | +0.2 |
| 19001 | Assist effect after upgrade | -0.100 [-0.252, +0.058] | +0.2 | +2.3 | +0.7 |
| 19001 | Interaction | -0.113 [-0.347, +0.120] | +0.2 | +4.2 | +0.5 |
| 29003 | Upgrade − stay, model | +0.019 [-0.104, +0.141] | +0.0 | -0.2 | +3.1 |
| 29003 | Upgrade − stay, assist | -0.054 [-0.155, +0.049] | +0.0 | -0.7 | -1.4 |
| 29003 | Assist effect after stay | -0.010 [-0.132, +0.109] | -0.2 | +2.8 | +1.9 |
| 29003 | Assist effect after upgrade | -0.083 [-0.186, +0.017] | -0.2 | +2.3 | -2.6 |
| 29003 | Interaction | -0.073 [-0.224, +0.080] | +0.0 | -0.5 | -4.5 |

## Fork window and policy preference

| Seed | Subset | Halls | States | Upgrade − stay, model [95%] | Interaction [95%] | Stay/model later upgraded same turn |
| --- | --- | --- | --- | --- | --- | --- |
| 19001 | T1–3 legal | 48 | 48 | +0.528 [+0.188, +0.868] | -0.132 [-0.465, +0.194] | 0/144 |
| 19001 | T4–5 paid | 48 | 48 | +0.285 [+0.021, +0.549] | -0.208 [-0.507, +0.097] | 0/144 |
| 19001 | T6–8 paid | 0 | 0 | — | — | — |
| 19001 | T4–8 free | 48 | 48 | +0.160 [-0.167, +0.500] | +0.000 [-0.396, +0.396] | 0/144 |
| 19001 | Model prefers upgrade | 0 | 0 | — | — | — |
| 19001 | Model prefers another action | 48 | 144 | +0.324 [+0.097, +0.553] | -0.113 [-0.347, +0.120] | 0/432 |
| 29003 | T1–3 legal | 48 | 48 | +0.215 [-0.014, +0.465] | -0.083 [-0.368, +0.201] | 0/144 |
| 29003 | T4–5 paid | 48 | 48 | -0.181 [-0.382, +0.014] | +0.000 [-0.292, +0.292] | 0/144 |
| 29003 | T6–8 paid | 48 | 48 | +0.042 [-0.153, +0.222] | -0.215 [-0.472, +0.049] | 0/144 |
| 29003 | T4–8 free | 48 | 48 | +0.000 [-0.160, +0.153] | +0.007 [-0.146, +0.146] | 48/144 |
| 29003 | Model prefers upgrade | 48 | 48 | +0.000 [-0.160, +0.153] | +0.007 [-0.146, +0.146] | 48/144 |
| 29003 | Model prefers another action | 48 | 144 | +0.025 [-0.130, +0.183] | -0.100 [-0.303, +0.104] | 0/432 |

## Continuation sensitivity

The original stream can be related to which eligible decision was selected. The two reseeded futures share new continuation randomness across arms. Resampling still uses the original hall.

| Seed | Streams | Upgrade − stay, model [95%] | Interaction [95%] |
| --- | --- | --- | --- |
| 19001 | Parent stream | +0.583 [+0.187, +1.000] | -0.486 [-0.903, -0.069] |
| 19001 | Two new streams | +0.194 [-0.031, +0.410] | +0.073 [-0.177, +0.347] |
| 29003 | Parent stream | -0.031 [-0.260, +0.198] | -0.068 [-0.370, +0.229] |
| 29003 | Two new streams | +0.044 [-0.081, +0.169] | -0.076 [-0.250, +0.094] |

## Health and board development

T and T+1 use recorded recruitment-end snapshots. T+2 uses the first recruit decision. Counts give eligible or observed branch continuations / all continuations. Numeric means are hall-weighted, conditional on an observed snapshot; terminal and unobserved paths remain in the counts.

| Seed | Arm | When | Reached | Observed | HP | Armor | Tier | Board size | Board stats | Helper changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 19001 | Stay · model | T | 432/432 | 432/432 | 29.8 | 11.5 | 1.0 | 4.6 | 50.8 | 0 |
| 19001 | Stay · model | T+1 | 432/432 | 432/432 | 29.5 | 9.8 | 1.0 | 5.3 | 74.8 | 0 |
| 19001 | Stay · model | T+2 | 431/432 | 431/432 | 28.4 | 8.3 | 1.0 | 5.3 | 79.4 | — |
| 19001 | Upgrade · model | T | 432/432 | 432/432 | 29.8 | 11.2 | 2.0 | 4.2 | 47.8 | 0 |
| 19001 | Upgrade · model | T+1 | 432/432 | 432/432 | 29.1 | 8.9 | 2.0 | 4.9 | 69.7 | 0 |
| 19001 | Upgrade · model | T+2 | 430/432 | 430/432 | 27.8 | 7.3 | 2.0 | 4.9 | 74.1 | — |
| 19001 | Stay · assist | T | 432/432 | 432/432 | 29.8 | 11.5 | 1.0 | 5.1 | 54.2 | 668 |
| 19001 | Stay · assist | T+1 | 432/432 | 432/432 | 29.4 | 9.9 | 1.0 | 6.0 | 77.5 | 894 |
| 19001 | Stay · assist | T+2 | 432/432 | 432/432 | 28.2 | 8.6 | 1.0 | 6.0 | 82.8 | — |
| 19001 | Upgrade · assist | T | 432/432 | 432/432 | 29.8 | 11.3 | 2.0 | 4.6 | 51.1 | 568 |
| 19001 | Upgrade · assist | T+1 | 432/432 | 432/432 | 29.3 | 9.4 | 2.0 | 5.6 | 73.7 | 886 |
| 19001 | Upgrade · assist | T+2 | 432/432 | 432/432 | 28.0 | 8.0 | 2.0 | 5.6 | 79.7 | — |
| 29003 | Stay · model | T | 576/576 | 576/576 | 28.7 | 7.6 | 1.3 | 4.5 | 46.3 | 0 |
| 29003 | Stay · model | T+1 | 567/576 | 567/576 | 27.3 | 6.0 | 1.6 | 5.1 | 64.1 | 0 |
| 29003 | Stay · model | T+2 | 543/576 | 543/576 | 25.3 | 4.4 | 1.6 | 5.0 | 67.7 | — |
| 29003 | Upgrade · model | T | 576/576 | 576/576 | 28.8 | 7.5 | 2.2 | 4.2 | 44.4 | 0 |
| 29003 | Upgrade · model | T+1 | 567/576 | 567/576 | 27.1 | 5.6 | 2.2 | 4.9 | 62.7 | 0 |
| 29003 | Upgrade · model | T+2 | 538/576 | 538/576 | 25.2 | 4.0 | 2.2 | 4.8 | 66.9 | — |
| 29003 | Stay · assist | T | 576/576 | 576/576 | 28.7 | 7.6 | 1.3 | 4.8 | 51.1 | 506 |
| 29003 | Stay · assist | T+1 | 567/576 | 567/576 | 27.3 | 6.3 | 1.6 | 5.8 | 76.7 | 993 |
| 29003 | Stay · assist | T+2 | 544/576 | 544/576 | 25.7 | 5.3 | 1.6 | 5.8 | 81.4 | — |
| 29003 | Upgrade · assist | T | 576/576 | 576/576 | 28.8 | 7.5 | 2.2 | 4.4 | 47.4 | 336 |
| 29003 | Upgrade · assist | T+1 | 567/576 | 567/576 | 27.2 | 5.9 | 2.2 | 5.5 | 73.7 | 1010 |
| 29003 | Upgrade · assist | T+2 | 543/576 | 543/576 | 25.4 | 4.6 | 2.2 | 5.4 | 79.1 | — |

## Higher-tier minions over two turns

Counts refer to branch continuations. An offer counts once per path when the normal shop is at a higher tier than the starting state and displays an above-start-tier minion. Logged shop views can repeat a card when its buyability or the tavern tier changes. A purchase must follow the fork action and a known upgrade, with the card recorded as buyable in that turn's higher shop. Played and retained require the purchased minion's exact entity ID, traced to the board at the end of T+1. Missing end snapshots, triples, and entity transformations limit this lower bound. The card column counts retained entities. The final JSON also gives card-specific sales, plays, shop views and Timewarp choices.

| Seed | Arm | Paths | Shown | Buyable | Bought | Bought+played | Still on board | End T+1 seen | Used helper | Upgrade on next click | Most retained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 19001 | Stay · model | 432 | 0 | 0 | 0 | 0 | 0 | 432 | 0 | 0 | — |
| 19001 | Upgrade · model | 432 | 422 | 395 | 251 | 229 | 185 | 432 | 0 | 0 | Obsessive Artisan (BG37_001) ×22, Ambitious Cannoneer (BG37_314) ×21, Electric Synthesizer (BG26_963) ×19 |
| 19001 | Stay · assist | 432 | 0 | 0 | 0 | 0 | 0 | 432 | 430 | 0 | — |
| 19001 | Upgrade · assist | 432 | 411 | 392 | 285 | 186 | 184 | 432 | 401 | 0 | Very Hungry Winterfinner (BG29_300) ×27, Obsessive Artisan (BG37_001) ×22, Ancestral Automaton (BG_TTN_401) ×19 |
| 29003 | Stay · model | 576 | 48 | 46 | 4 | 0 | 0 | 567 | 0 | 18 | — |
| 29003 | Upgrade · model | 576 | 553 | 507 | 128 | 69 | 69 | 567 | 0 | 0 | Bristleback Bully (BG35_432) ×21, Annoy-o-Module (BG_BOT_911) ×13, Roadboar (BG20_101) ×6 |
| 29003 | Stay · assist | 576 | 46 | 44 | 23 | 19 | 19 | 567 | 535 | 18 | Mechagnome Interpreter (BG31_177) ×3, Soul Rewinder (BG26_174) ×2, Electric Synthesizer (BG26_963) ×2 |
| 29003 | Upgrade · assist | 576 | 538 | 490 | 269 | 227 | 227 | 567 | 524 | 0 | Mechagnome Interpreter (BG31_177) ×22, Decoy Conjurer (BG36_354) ×20, Brain Rotter (BG36_099) ×19 |

## Representative states

Each window uses its lowest source-hall index with an eligible state. Final placements appear for the original and the two reseeded futures. The card traces below use the original future. Card names identify visible offers and actual actions. Canonical card IDs and complete traces for all arms and futures are linked in the raw shard.

### 19001 · T1–3 legal · hall 0

Turn 2 · price 4 · tier 1 · health + armor / units / stats 30+10 / 1 / 4 · model / alternative action IDs 46/46. [Raw trajectories](raw/19001-0000.json.gz)

| Arm | Ranks | Bought | Sold | Played | Played and retained | Shown above starting tier |
| --- | --- | --- | --- | --- | --- | --- |
| Stay · model | 7/7/8 | Emerald Proto-Whelp, Them Apples, Pointy Arrow, Risen Rider | — | Tavern Dish Banana, Emerald Proto-Whelp, Them Apples, Pointy Arrow … | Emerald Proto-Whelp, Risen Rider | — |
| Upgrade · model | 8/5/6 | Emerald Proto-Whelp, Them Apples | — | Tavern Dish Banana, Emerald Proto-Whelp, Them Apples | Emerald Proto-Whelp | Tarecgosa, Might of Stormwind, Wandering Willbreaker, Bilgewater Breakout … |
| Stay · assist | 8/7/3 | Emerald Proto-Whelp, Them Apples, Risen Rider, Cut-rate Crewman | — | Tavern Dish Banana, Emerald Proto-Whelp, Them Apples, Risen Rider … | Emerald Proto-Whelp, Risen Rider, Cut-rate Crewman | — |
| Upgrade · assist | 6/3/7 | Emerald Proto-Whelp, Cut-rate Crewman | — | Tavern Dish Banana, Emerald Proto-Whelp, Cut-rate Crewman | Emerald Proto-Whelp, Cut-rate Crewman | — |

### 19001 · T4–5 paid · hall 0

Turn 4 · price 2 · tier 1 · health + armor / units / stats 30+10 / 3 / 29 · model / alternative action IDs 46/46. [Raw trajectories](raw/19001-0000.json.gz)

| Arm | Ranks | Bought | Sold | Played | Played and retained | Shown above starting tier |
| --- | --- | --- | --- | --- | --- | --- |
| Stay · model | 7/5/7 | Lullabot, Emerald Proto-Whelp, Enchanted Lasso | — | Tavern Dish Banana, Emerald Proto-Whelp, Enchanted Lasso, Zoatroid | Emerald Proto-Whelp, Zoatroid | — |
| Upgrade · model | 1/8/7 | Lullabot, Scarlet Survivor, Them Apples, Ancestral Automaton | — | Tavern Dish Banana, Scarlet Survivor, Them Apples, Ancestral Automaton | Scarlet Survivor, Ancestral Automaton | Wandering Willbreaker, Ancestral Automaton |
| Stay · assist | 5/3/8 | Lullabot, Emerald Proto-Whelp, Aureate Laureate | — | Tavern Dish Banana, Emerald Proto-Whelp, Aureate Laureate | Emerald Proto-Whelp, Aureate Laureate | — |
| Upgrade · assist | 1/7/7 | Lullabot, Ancestral Automaton, Scarlet Survivor, Them Apples | — | Tavern Dish Banana, Ancestral Automaton, Scarlet Survivor, Them Apples | Ancestral Automaton, Scarlet Survivor | Wandering Willbreaker, Ancestral Automaton |

### 19001 · T4–8 free · hall 0

Turn 6 · price 0 · tier 1 · health + armor / units / stats 30+10 / 5 / 66 · model / alternative action IDs 203/203. [Raw trajectories](raw/19001-0000.json.gz)

| Arm | Ranks | Bought | Sold | Played | Played and retained | Shown above starting tier |
| --- | --- | --- | --- | --- | --- | --- |
| Stay · model | 7/6/6 | Scarlet Survivor, Harmless Bonehead, Pointy Arrow, Patron Gatherer … | Harmless Bonehead, Zoatroid, Cord Puller, Aberrant Tentacle … | Scarlet Survivor, Harmless Bonehead, Pointy Arrow, Patron Gatherer … | Scarlet Survivor, Patron Gatherer | — |
| Upgrade · model | 7/6/7 | Scarlet Survivor, Harmless Bonehead, Patron Gatherer, Might of Stormwind … | Harmless Bonehead, Zoatroid, Cord Puller, Aberrant Tentacle | Scarlet Survivor, Harmless Bonehead, Might of Stormwind, Patron Gatherer … | Scarlet Survivor, Patron Gatherer | Patient Scout, Wandering Willbreaker, Decoy Conjurer, Bilgewater Breakout … |
| Stay · assist | 7/7/6 | Scarlet Survivor, Zoatroid, Patron Gatherer, Pointy Arrow | — | Scarlet Survivor, Zoatroid, Pointy Arrow | Scarlet Survivor, Zoatroid | — |
| Upgrade · assist | 5/1/8 | Scarlet Survivor, Zoatroid, Emerald Proto-Whelp, Lullabot … | — | Scarlet Survivor, Zoatroid, Emerald Proto-Whelp, Triple Reward … | Scarlet Survivor, Zoatroid, Emerald Proto-Whelp, Amber Guardian | Patient Scout, Decoy Conjurer, Bilgewater Breakout, Ancestral Automaton … |

### 29003 · T1–3 legal · hall 0

Turn 2 · price 4 · tier 1 · health + armor / units / stats 30+10 / 1 / 6 · model / alternative action IDs 2/2. [Raw trajectories](raw/29003-0000.json.gz)

| Arm | Ranks | Bought | Sold | Played | Played and retained | Shown above starting tier |
| --- | --- | --- | --- | --- | --- | --- |
| Stay · model | 7/8/8 | Scarlet Survivor, Fortify | — | Scarlet Survivor, Fortify | Scarlet Survivor | — |
| Upgrade · model | 8/8/8 | Cord Puller, Leaf Through the Pages | — | Cord Puller, Leaf Through the Pages | Cord Puller | Strike Oil, Leaf Through the Pages, Free Travel Winner, Wandering Willbreaker … |
| Stay · assist | 7/8/7 | Risen Rider, Scarlet Survivor | — | Risen Rider, Scarlet Survivor | Risen Rider, Scarlet Survivor | — |
| Upgrade · assist | 8/8/7 | Risen Rider, Cut-rate Crewman | — | Risen Rider, Cut-rate Crewman | Risen Rider, Cut-rate Crewman | — |

### 29003 · T4–5 paid · hall 0

Turn 4 · price 2 · tier 1 · health + armor / units / stats 30+10 / 2 / 12 · model / alternative action IDs 2/2. [Raw trajectories](raw/29003-0000.json.gz)

| Arm | Ranks | Bought | Sold | Played | Played and retained | Shown above starting tier |
| --- | --- | --- | --- | --- | --- | --- |
| Stay · model | 7/8/7 | Cord Puller, Tavern Coin, Tavern Dish Banana | — | Cord Puller, Tavern Coin, Tavern Dish Banana, Risen Rider | Cord Puller, Risen Rider | — |
| Upgrade · model | 7/8/8 | Patron Gatherer, Scarlet Survivor | — | Patron Gatherer, Consolation Coin, Scarlet Survivor | Patron Gatherer, Scarlet Survivor | Mechagnome Interpreter, Obsessive Artisan, Invocation of Earth, Nerubian Deathswarmer … |
| Stay · assist | 8/7/8 | Cord Puller, Lullabot, Zoatroid | — | Cord Puller, Lullabot, Zoatroid | Cord Puller, Lullabot, Zoatroid | — |
| Upgrade · assist | 6/7/7 | Cord Puller, Tavern Coin, Emerald Proto-Whelp, Joyous | — | Cord Puller, Tavern Coin, Future Fighter, Emerald Proto-Whelp … | Cord Puller, Future Fighter, Emerald Proto-Whelp, Joyous | Wandering Willbreaker, Invocation of Earth |

### 29003 · T6–8 paid · hall 0

Turn 7 · price 6 · tier 2 · health + armor / units / stats 23+0 / 7 / 44 · model / alternative action IDs 4/4. [Raw trajectories](raw/29003-0000.json.gz)

| Arm | Ranks | Bought | Sold | Played | Played and retained | Shown above starting tier |
| --- | --- | --- | --- | --- | --- | --- |
| Stay · model | 7/8/8 | Zoatroid, Pointy Arrow, Scarlet Skull, Tavern Coin … | — | Pointy Arrow, Tavern Coin, Cord Puller, Zoatroid … | Cord Puller, Zoatroid | — |
| Upgrade · model | 8/8/7 | Zoatroid, Pointy Arrow, Tavern Coin | — | Pointy Arrow, Tavern Coin | — | Handless Forsaken, Peggy Sturdybone, Timecap'n Hooktail, Disguised Graverobber … |
| Stay · assist | 8/8/8 | Zoatroid, Pointy Arrow, Scarlet Skull, Tavern Coin … | — | Pointy Arrow, Tavern Coin, Cord Puller, Scarlet Skull … | Cord Puller, Scarlet Skull | — |
| Upgrade · assist | 7/8/7 | Zoatroid, Pointy Arrow, Tavern Coin, Surfing Sylvar | Scarlet Survivor | Pointy Arrow, Tavern Coin, Surfing Sylvar | Surfing Sylvar | Handless Forsaken, Timecap'n Hooktail, Tricky Trousers, Robust Evolution … |

### 29003 · T4–8 free · hall 0

Turn 6 · price 0 · tier 1 · health + armor / units / stats 30+3 / 7 / 43 · model / alternative action IDs 3/0. [Raw trajectories](raw/29003-0000.json.gz)

| Arm | Ranks | Bought | Sold | Played | Played and retained | Shown above starting tier |
| --- | --- | --- | --- | --- | --- | --- |
| Stay · model | 8/8/8 | Zoatroid, Pointy Arrow, Cut-rate Crewman, A New Sprout | — | Pointy Arrow, A New Sprout | — | — |
| Upgrade · model | 7/8/8 | Zoatroid, Pointy Arrow, Scarlet Skull, Tavern Coin | — | Pointy Arrow, Tavern Coin | — | Nerubian Deathswarmer, Scarlet Skull, Winner's Bread, Hostile Haggler … |
| Stay · assist | 8/8/8 | Zoatroid, Pointy Arrow, Cut-rate Crewman, A New Sprout | Risen Rider | Pointy Arrow, A New Sprout, Zoatroid, Triple Reward | Zoatroid | — |
| Upgrade · assist | 7/8/8 | Zoatroid, Pointy Arrow, Scarlet Skull, Tavern Coin | — | Pointy Arrow, Tavern Coin | — | Nerubian Deathswarmer, Scarlet Skull, Winner's Bread, Hostile Haggler … |

## Reading the experiment

The timing contrast estimates a one-action deviation under the selected policy. The helper contrast measures this visible two-turn rule. A weak or harmful helper, sparse state groups, survivorship and a fixed opponent bank limit further attribution. Neither contrast isolates the effect of any individual card. The two policies visit different states.

[Calculation details](stats.json) · [Statistical protocol](statistics-protocol.json)
