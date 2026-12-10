"""Score same-state four-arm upgrade forks, clustering uncertainty on the original lobby."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/upgrade-forks"
ARMS = (("stay", False), ("up", False), ("stay", True), ("up", True))
ARM_NAMES = ("stay_model", "up_model", "stay_assist", "up_assist")
OUTCOMES = ("placement", "first", "top4", "eighth")
CONTRASTS = {
    "up_minus_stay_model": [-1, 1, 0, 0],
    "up_minus_stay_assist": [0, 0, -1, 1],
    "assist_after_stay": [-1, 0, 1, 0],
    "assist_after_up": [0, -1, 0, 1],
    "interaction": [1, -1, -1, 1],
}
WINDOWS = ("early_paid_or_free", "middle_paid", "late_paid", "free")
METRICS = ("health", "armor", "tier", "board_size", "total_atk_hp")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, contents):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(contents)
    tmp.replace(path)


@dataclass
class State:
    meta: dict
    rows: dict
    shard: str


def load_seed(root, seed):
    manifest = read(root / f"states-{seed}.json")
    protocol_path = root / "protocol.json"
    config = read(protocol_path)
    required_protocol = sha(protocol_path)
    states = {m["state_id"]: State(m, {}, "") for m in manifest["states"]}
    halls = {h["hall"]: h["hall_native_seed"] for h in manifest["source_games"]}
    if (len(manifest["states"]) != len(states) or manifest["seed"] != seed or
            len(halls) != manifest["original_hall_count"] or len(halls) != config["halls_per_policy"] or
            len(set(halls.values())) != len(halls)):
        raise ValueError("State/hall identities are not unique")
    receipts = {}
    for path in sorted((root / "raw").glob(f"{seed}-*.receipt.json")):
        seal = read(path)
        raw = path.with_name(path.name.replace(".receipt.json", ".json.gz"))
        if (sha(raw) != seal["sha256"] or seal["seed"] != seed or
                seal["policy_sha256"] != config["policy_sha256"][str(seed)] or seal["protocol_sha256"] != required_protocol):
            raise ValueError(f"Wrong raw checksum/seed at {raw}")
        batch = json.loads(gzip.decompress(raw.read_bytes()))
        if len(batch) != seal["rows"] or set(seal["state_ids"]) != {r["state_id"] for r in batch}:
            raise ValueError(f"Incomplete shard {raw}")
        receipts[path.name] = {"receipt_sha256": sha(path), "raw_sha256": seal["sha256"],
                               "protocol_sha256": seal["protocol_sha256"], "rows": len(batch)}
        for row in batch:
            state = states[row["state_id"]]
            key = row["future"], ARMS.index((row["immediate"], row["assist"]))
            if (key in state.rows or not 1 <= row["placement"] <= 8 or row["seed"] != seed
                    or row["hall_native_seed"] != halls[row["hall"]]
                    or row["root_action"] != (3 if row["immediate"] == "up" else row["best_non_upgrade_action"])
                    or row["best_non_upgrade_action"] == 3
                    or row["preferred_upgrade"] != (row["preferred_action"] == 3)):
                raise ValueError(f"Invalid pairing, intervention or placement in {raw}")
            for field in ("state_id", "hall", "window", "turn", "price", "preferred_upgrade", "state_sha256"):
                if row[field] != state.meta[field]:
                    raise ValueError(f"Source manifest disagrees on {field}")
            state.rows[key] = row
            state.shard = raw.relative_to(root).as_posix()
    if not states or len({(s.meta["hall"], s.meta["window"]) for s in states.values()}) != len(states):
        raise ValueError("Empty or duplicate targets in a source lobby and window")
    for state in states.values():
        if set(state.rows) != {(f, a) for f in range(3) for a in range(4)}:
            raise ValueError(f"Incomplete quartets at {state.meta['state_id']}")
        for f in range(3):
            if len({state.rows[f, a]["fork_sha256"] for a in range(4)}) != 1:
                raise ValueError("Four arms did not start from the same fork")
        refs = state.rows[0, 0]
        for row in state.rows.values():
            for key in ("root", "native_mask_sha256", "filtered_mask_sha256", "score_sha256",
                        "preferred_action", "best_non_upgrade_action"):
                if row[key] != refs[key]:
                    raise ValueError(f"Different pre-action inputs within state on {key}")
    if len({r["protocol_sha256"] for r in receipts.values()}) != 1:
        raise ValueError("Shards have different protocol digests")
    return list(states.values()), receipts


def outcome_row(place):
    return [place, place == 1, place <= 4, place == 8]


def bootstrap(values):
    """Rows are equally weighted, independent hall clusters. Columns retain all pairings."""
    n = len(values)
    estimate = values.mean(axis=0)
    if n == 1:
        return estimate, None
    draws = np.random.Generator(np.random.PCG64(179)).integers(n, size=(10000, n))
    weights = np.zeros((len(draws), n))
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1.0 / n)
    samples = weights @ values.reshape(n, -1)
    bounds = np.quantile(samples, [.025, .975], axis=0).reshape((2,) + values.shape[1:])
    return estimate, bounds


def summarize(states, futures=(0, 1, 2)):
    if not states:
        return {"halls": 0, "states": 0}
    by_hall = defaultdict(list)
    raw = np.zeros((4, 4), dtype=np.int64)
    for state in states:
        rows = np.asarray([[outcome_row(state.rows[f, a]["placement"]) for a in range(4)] for f in futures])
        by_hall[state.meta["hall"]].append(rows.mean(axis=0))
        raw += rows.sum(axis=0)
    halls = np.asarray([np.mean(by_hall[h], axis=0) for h in sorted(by_hall)])
    contrasts = np.einsum("ca,hao->hco", list(CONTRASTS.values()), halls)
    scores, bounds = bootstrap(np.concatenate((halls, contrasts), axis=1))
    stats = {}
    for j, name in enumerate((*ARM_NAMES, *CONTRASTS)):
        stats[name] = {key: {"estimate": float(scores[j, k]),
                            "ci95": bounds[:, j, k].tolist() if bounds is not None else None}
                       for k, key in enumerate(OUTCOMES)}
    return {"halls": len(halls), "states": len(states), "futures": list(futures),
            "episodes_per_arm": len(states) * len(futures), "estimates": stats,
            "raw_counts": {name: dict(zip(OUTCOMES[1:], raw[a, 1:].tolist()))
                           for a, name in enumerate(ARM_NAMES)}}


def canonical_card(item):
    return item["card"] if isinstance(item, dict) else item


def subgroups(states):
    result = {"all": states}
    for win in WINDOWS:
        result[win] = [s for s in states if s.meta["window"] == win]
    for wanted in (True, False):
        result["preferred_up" if wanted else "preferred_stay"] = [s for s in states if s.meta["preferred_upgrade"] == wanted]
    return result


def coverage(states):
    records = [s.rows[0, 0] for s in states]
    res = {}
    for field in ("health", "armor", "tier", "board_size", "total_atk_hp"):
        values = [r["root"][field] for r in records]
        res[field] = {"min": min(values), "median": float(np.median(values)), "max": max(values)}
    for key in ("turn", "price", "preferred_action"):
        res[key] = dict(sorted(Counter(r[key] for r in records).items()))
    res["existing_growth"] = dict(Counter(canonical_card(c) for r in records for c in r["root"]["growth_sources"]))
    res["states_with_any_known_growth"] = sum(bool(r["root"]["growth_sources"]) for r in records)
    return res


def trace_summaries(states):
    counts = Counter(s.meta["hall"] for s in states)
    result = {}
    for a, arm in enumerate(ARM_NAMES):
        turns = {}
        for lag in (0, 1, 2):
            stats, sums = {}, {}
            reach = end_count = 0
            reach_mass = end_mass = 0.
            onsets = Counter()
            endings = Counter()
            cards = defaultdict(Counter)
            totals = Counter()
            policy_changes = Counter()
            for s in states:
                weight = 1. / (len(counts) * counts[s.meta["hall"]] * 3)
                for future in range(3):
                    row = s.rows[future, a]
                    trace = row["trace"]
                    obs = trace["turns"].get(str(row["turn"] + lag)) if lag < 2 else None
                    begin = obs["start"] if obs else (trace["next_turn_entry"] if lag == 2 else None)
                    end = obs["end"] if obs else None
                    if begin is not None:
                        reach += 1
                        reach_mass += weight
                        for key in METRICS:
                            onsets[key] += weight * begin[key]
                    if end is not None:
                        end_count += 1
                        end_mass += weight
                        for key in METRICS:
                            endings[key] += weight * end[key]
                    if not obs:
                        continue
                    totals["assisted_changes"] += obs["assisted_changes"]
                    if obs["assisted_changes"]:
                        policy_changes["affected_paths"] += 1
                    for view in obs["shop_views"]:
                        for c in view["cards"]:
                            source = view["source"]
                            cards["shown_" + source][c["card"]] += 1
                            if c["above_start_tier"]:
                                cards["shown_above_root_tier_" + source][c["card"]] += 1
                    for evt in obs["events"]:
                        kind, card = evt["kind"], evt.get("card")
                        totals[kind] += 1
                        if card:
                            cards[kind][card] += 1
                            if evt.get("retained_at_end") is True:
                                cards[kind + "_retained"][card] += 1
                            elif evt.get("retained_at_end") is None:
                                cards[kind + "_retention_unknown"][card] += 1
            for key in METRICS:
                stats[key] = onsets[key] / reach_mass if reach_mass else None
                sums[key] = endings[key] / end_mass if end_mass else None
            turns[lag] = {"path_count": 3 * len(states), "entry_observed": reach, "end_observed": end_count,
                          "entry_weighted_fraction": reach_mass, "end_weighted_fraction": end_mass,
                          "entry_conditional_mean": stats, "end_conditional_mean": sums,
                          "raw_events": dict(totals), "paths_with_assist_change": policy_changes["affected_paths"],
                          "card_event_counts": {k: dict(v.most_common()) for k, v in cards.items()}}
        result[arm] = turns
    return result


def component_flow(states):
    """Count individual paths and matched entity IDs across two recruit turns, before looking at scores."""
    result = {}
    for ai, arm in enumerate(ARM_NAMES):
        totals = Counter()
        named = defaultdict(Counter)
        later_upgrade = Counter()
        for state in states:
            for future in range(3):
                row = state.rows[future, ai]
                turns = row["trace"]["turns"]
                final = turns.get(str(row["turn"] + 1), {}).get("end")
                stats = Counter()
                encountered, buyable = set(), set()
                growth_encountered = set()
                seen_eids, played = {}, set()
                stats["paths"] = 1
                stats["window_end_snapshots"] = int(final is not None)
                totals["helper_changed_paths"] += int(any(t["assisted_changes"] for t in turns.values()))
                for t in turns.values():
                    buyable_this_turn = set()
                    for view in t["shop_views"]:
                        if view["source"] != "normal" or view["tier"] <= row["root"]["tier"]:
                            continue
                        for c in view["cards"]:
                            if c["minion"] and c["above_start_tier"]:
                                encountered.add(c["card"])
                                if c["buyable"]:
                                    buyable.add(c["card"])
                                    buyable_this_turn.add(c["card"])
                                if c["growth"]:
                                    growth_encountered.add(c["card"])
                    upgraded = t["start"]["tier"] > row["root"]["tier"]
                    for event in t["events"]:
                        if event["kind"] == "upgrade":
                            upgraded = True
                        if event["kind"] == "play" and event.get("eid") is not None:
                            played.add(event["eid"])
                        if (event["kind"] != "buy" or event.get("is_fork") or not event["minion"]
                                or event["tier"] <= row["root"]["tier"]):
                            continue
                        card = event["card"]
                        if not upgraded or card not in buyable_this_turn:
                            stats["higher_buys_without_higher_shop_evidence"] += 1
                            continue
                        stats["bought_higher_units"] += 1
                        named["bought"][card] += 1
                        if event["eid"] is not None:
                            seen_eids[event["eid"]] = (card, event["retained_at_window_end"])
                        else:
                            stats["bought_without_eid"] += 1
                for card in encountered:
                    named["shown_in_paths"][card] += 1
                for cid in seen_eids.keys() & played:
                    card, retained = seen_eids[cid]
                    named["bought_and_played"][card] += 1
                    stats["bought_and_played_units"] += 1
                    if retained is True:
                        named["bought_played_retained"][card] += 1
                        stats["bought_played_retained_units"] += 1
                    elif retained is None:
                        stats["bought_played_retention_unknown"] += 1
                stats.update({"higher_shown_paths": int(bool(encountered)), "higher_buyable_paths": int(bool(buyable)),
                              "tracked_growth_shown_paths": int(bool(growth_encountered)),
                              "bought_higher_paths": int(stats["bought_higher_units"] > 0),
                              "bought_played_higher_paths": int(stats["bought_and_played_units"] > 0),
                              "bought_played_retained_higher_paths": int(stats["bought_played_retained_units"] > 0)})
                sequence = [stats[k] for k in ("higher_shown_paths", "higher_buyable_paths", "bought_higher_paths",
                                               "bought_played_higher_paths", "bought_played_retained_higher_paths")]
                if sequence != sorted(sequence, reverse=True):
                    raise ValueError("A recruitment funnel included a path not eligible for the previous step")
                if "next_upgrade" in row:
                    item = row["next_upgrade"]
                    later_upgrade["any"] += 1
                    later_upgrade["same_recruit_turn"] += int(item["turn"] == row["turn"])
                    later_upgrade["next_decision"] += int(item["action_index_after_split"] == 1)
                totals.update(stats)
        result[arm] = {"path_and_entity_counts": dict(totals), "higher_tier_cards": {k: dict(v.most_common()) for k,v in named.items()},
                       "later_upgrade": dict(later_upgrade)}
    return result


def stay_followup(states):
    counts = Counter()
    for s in states:
        for f in range(3):
            row = s.rows[f, 0]
            counts["paths"] += 1
            nxt = row.get("next_upgrade")
            if nxt is not None:
                counts["upgraded_later"] += 1
                counts["same_turn"] += int(nxt["turn"] == row["turn"])
                counts["next_click"] += int(nxt["action_index_after_split"] == 1)
    return dict(counts)


def examples(states):
    result = []
    for window in WINDOWS:
        choices = [s for s in states if s.meta["window"] == window]
        if not choices:
            continue
        state = min(choices, key=lambda s: (s.meta["hall"], s.meta["state_id"]))
        base = state.rows[0, 0]
        arms = {}
        for i, arm in enumerate(ARM_NAMES):
            row = state.rows[0, i]
            turns = row["trace"]["turns"]
            arms[arm] = {
                "placements_original_then_reseeded": [state.rows[f, i]["placement"] for f in range(3)],
                "original_stream_turns": {k: {"start": t["start"], "end": t["end"],
                    "assisted_changes": t["assisted_changes"], "events": t["events"],
                    "above_start_tier_offers": sorted({c["card"] for v in t["shop_views"]
                                                       for c in v["cards"] if c["above_start_tier"]})}
                                             for k, t in turns.items()},
                "next_turn_entry": row["trace"]["next_turn_entry"],
            }
        result.append({**{k: base[k] for k in ("state_id", "hall", "turn", "price", "window", "preferred_upgrade",
                                              "best_non_upgrade_action", "preferred_action", "root", "state_sha256")},
                       "arms": arms, "shard": state.shard})
    return result


def describe_seed(states, receipts):
    groups = subgroups(states)
    return {"shards": receipts, "all": summarize(states),
            "subgroups": {group: summarize(sub) for group, sub in groups.items() if group != "all"},
            "futures_sensitivity": {"original_only": summarize(states, (0,)), "rerandomized_only": summarize(states, (1, 2))},
            "initial_state_coverage": {group: coverage(sub) for group, sub in groups.items() if sub},
            "two_turn_mechanisms": trace_summaries(states), "component_flow": component_flow(states),
            "unassisted_stay_followup": {group: stay_followup(sub) for group, sub in groups.items()},
            "examples": examples(states)}


def table(head, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |"
    return "\n".join((line(head), line(["---"] * len(head)), *(line(r) for r in rows)))


def estimate(rec, *, interval=True, diff=False, rate=False):
    scale = 100 if rate else 1
    precision = 1 if rate else 3
    def fmt(v):
        if abs(v) < .5 * 10 ** -precision / scale:
            v = 0.
        return f"{v * scale:{'+' if diff else ''}.{precision}f}"
    value = fmt(rec["estimate"])
    if interval and rec["ci95"] is not None:
        return value + " [" + ", ".join(fmt(v) for v in rec["ci95"]) + "]"
    return value


def render(result, zh):
    def tr(en, cn):
        return cn if zh else en

    def compact(obs):
        if obs is None:
            return "—"
        return f"{obs['health']}+{obs['armor']} / {obs['board_size']} / {obs['total_atk_hp']}"

    language = "zh" if zh else "en"
    catalogue = Path.home() / ".local/share/heartstone-37.2/inputs" / f"258741-{language}.json"
    card_names = {c["id"]: c["name"] for c in read(catalogue) if c.get("name")} if catalogue.is_file() else {}
    def card_name(key, with_id=False):
        name = card_names.get(key)
        return f"{name} ({key})" if with_id and name and name != key else (name or key)

    names = dict(zip(ARM_NAMES, tr(["Stay · model", "Upgrade · model", "Stay · assist", "Upgrade · assist"],
                                   ["留本一步 · 模型", "立即升本 · 模型", "留本一步 · 辅助", "立即升本 · 辅助"])))
    names.update(dict(zip(CONTRASTS, tr(
        ["Upgrade − stay, model", "Upgrade − stay, assist", "Assist effect after stay", "Assist effect after upgrade", "Interaction"],
        ["升本减留本，模型续局", "升本减留本，辅助续局", "留本后辅助减模型", "升本后辅助减模型", "两种起手的辅助收益差"]))))
    win_names = dict(zip((*WINDOWS, "preferred_up", "preferred_stay"), tr(
        ["T1–3 legal", "T4–5 paid", "T6–8 paid", "T4–8 free", "Model prefers upgrade", "Model prefers another action"],
        ["第 1–3 回合合法", "第 4–5 回合付费", "第 6–8 回合付费", "第 4–8 回合免费", "模型首选升本", "模型首选其他动作"])))
    seed_col, mean_col = tr("Seed", "种子"), tr("Mean placement", "均名")
    sets = result["seeds"]
    performance, contrast_rows, stratum_rows, sensitivity, middle, summary_states = [], [], [], [], [], []
    components = []
    for seed, data in sets.items():
        all_data = data["all"]
        for arm, entry in all_data["estimates"].items():
            is_diff = arm not in ARM_NAMES
            cells = [seed, names[arm], estimate(entry["placement"], diff=is_diff)]
            cells.extend(estimate(entry[k], diff=is_diff, rate=True, interval=False) for k in OUTCOMES[1:])
            if is_diff:
                contrast_rows.append(cells)
            else:
                performance.append(cells)
        for group, info in data["subgroups"].items():
            if info["states"] == 0:
                stratum_rows.append([seed, win_names[group], 0, 0, "—", "—", "—"])
                continue
            follow = data["unassisted_stay_followup"][group]
            stratum_rows.append([seed, win_names[group], info["halls"], info["states"],
                                 estimate(info["estimates"]["up_minus_stay_model"]["placement"], diff=True),
                                 estimate(info["estimates"]["interaction"]["placement"], diff=True),
                                 f"{follow.get('same_turn',0)}/{follow['paths']}"])
        for stream, sub in data["futures_sensitivity"].items():
            sensitivity.append([seed, (tr("Parent stream", "原续局") if stream == "original_only" else
                                       tr("Two new streams", "两次重设随机性")),
                                estimate(sub["estimates"]["up_minus_stay_model"]["placement"], diff=True),
                                estimate(sub["estimates"]["interaction"]["placement"], diff=True)])
        cv = data["initial_state_coverage"]["all"]
        def spread(key):
            d = cv[key]
            return f"{d['min']}/{d['median']:g}/{d['max']}"
        summary_states.append([seed, all_data["halls"], all_data["states"], all_data["episodes_per_arm"],
                               spread("health"), spread("board_size"), spread("total_atk_hp"), cv["states_with_any_known_growth"]])
        for arm in ARM_NAMES:
            trade = data["component_flow"][arm]
            d = trade["path_and_entity_counts"]
            kept = trade["higher_tier_cards"].get("bought_played_retained", {})
            components.append([seed, names[arm], d["paths"], d["higher_shown_paths"], d["higher_buyable_paths"],
                               d["bought_higher_paths"], d["bought_played_higher_paths"], d["bought_played_retained_higher_paths"],
                               d["window_end_snapshots"], d["helper_changed_paths"], trade["later_upgrade"].get("next_decision", 0),
                               ", ".join(f"{card_name(key, with_id=True)} ×{n}" for key,n in sorted(kept.items(), key=lambda kv: (-kv[1], kv[0]))[:3]) or "—"])
            turns = data["two_turn_mechanisms"][arm]
            for lag in (0, 1, 2):
                d = turns[lag]
                t = d["entry_conditional_mean"] if lag == 2 else d["end_conditional_mean"]
                cnt = d["entry_observed"] if lag == 2 else d["end_observed"]
                base = [seed, names[arm], ("T" if lag == 0 else f"T+{lag}"), f"{d['entry_observed']}/{d['path_count']}",
                        f"{cnt}/{d['path_count']}"]
                cells = [f"{t[m]:.1f}" if t[m] is not None else "—" for m in ("health", "armor", "tier", "board_size", "total_atk_hp")]
                middle.append([*base, *cells, d["raw_events"].get("assisted_changes", 0) if lag < 2 else "—"])
    col_rates = [tr("First %", "第一 %"), tr("Top four %", "前四 %"), tr("Eighth %", "第八 %")]
    text = ["# " + tr("Upgrade now or take one alternative action", "同一局面立即升本或先走另一手"),
            "[English](RESULTS.md)" if zh else "[<kbd>简体中文</kbd>](RESULTS.zh-CN.md)",
            tr("Both frozen 6M policies visit their own diagnostic lobbies under full 37.2 rules. Each selected legal "
               "state supplies the same initial choices in four arms and three paired futures. Stay takes the model’s "
               "highest-scoring legal non-upgrade action once. All continuations can upgrade later. The temporary "
               "helper can change recruitment actions during the remaining part of the fork turn and the following turn.",
               "两颗冻结的 600 万次模型各自在 37.2 完整规则大厅访问局面。每个入选局面都允许升本，四组分支共用三种后续随机性。"
               "留本一步指只在分叉当步采用模型评分最高的合法非升本动作，之后仍可升本。辅助覆盖分叉当步之后的本回合及下一回合。"),
            "## " + tr("Starting states", "决策点覆盖"),
            tr("The ranges give minimum / median / maximum among selected states. The growth tag matches recurring "
               "stat-gain wording in public card text for a minion already on the board. Its effect need not be active.",
               "血量、随从数和场面总攻血依次给出决策点的最低值、中位数和最高值。已有成长按起始场上随从的公开卡牌文本筛选，"
               "要求含持续触发和属性增长的措辞。这些效果是否已实际触发需分别判断。"),
            table([seed_col, tr("Halls","大厅"), tr("States","局面"), tr("Episodes/arm","每臂续局"), tr("Health","血量"),
                   tr("Board size","随从数"), tr("Board stats","总攻血"), tr("States with tracked growth","有已标注成长的局面")],
                  summary_states),
            "## " + tr("Final placements", "整局名次"),
            tr("Rates and means give each original hall equal weight. The analysis first averages paired futures within "
               "a state and states within a hall. Placement measures the completed game. The 95% intervals resample "
               "whole halls 10,000 times and condition on the checkpoint and the fixed Firestone validation bank of 40 "
               "source games. All subgroup comparisons are descriptive. Raw event counts are available in the JSON.",
               "先在一个局面内平均三组配对续局，再平均同一源大厅的入选局面，最后给予各源大厅相同权重。名次取实际终局。"
               "95% 区间对整座源大厅进行 10,000 次重抽样，只反映固定权重与 40 个源局组成的 Firestone 验证库条件下的大厅波动。"
               "分层结果用于描述。逐臂原始局数见 JSON。"),
            table([seed_col, tr("Arm","分支"), mean_col + " [95%]", *col_rates], performance),
            "## " + tr("Paired effects", "同局面配对效果"),
            tr("Negative placement favors the first action or treatment in the contrast. Rate differences are "
               "percentage points. The interaction subtracts the helper gain after stay from its gain after upgrade. "
               "Its direction and uncertainty measure whether this specific helper changes the relative value of upgrading.",
               "名次差为负表示该行前者名次更靠前，后三列为百分点差。交互项是升本后“辅助减模型”的名次差再减去留本后的对应差。"
               "它衡量这套具体辅助是否改变了立即升本的相对收益。"),
            table([seed_col, tr("Contrast","比较"), tr("Placement Δ [95%]","名次差 [95%]"), tr("First Δpp","第一百分点差"),
                   tr("Top four Δpp","前四百分点差"), tr("Eighth Δpp","第八百分点差")], contrast_rows),
            "## " + tr("Fork window and policy preference", "回合、价格与模型首选"),
            table([seed_col, tr("Subset","条件"), tr("Halls","大厅"), tr("States","局面"),
                   tr("Upgrade − stay, model [95%]","模型续局升本减留本 [95%]"),
                   tr("Interaction [95%]","交互项 [95%]"), tr("Stay/model later upgraded same turn","留本后模型在同回合升本")], stratum_rows),
            "## " + tr("Continuation sensitivity", "后续随机性核对"),
            tr("The original stream can be related to which eligible decision was selected. The two reseeded futures "
               "share new continuation randomness across arms. Resampling still uses the original hall.",
               "原续局的随机性可能与入选决策点相关，两组另设随机性的续局在四个干预臂之间分别配对。两种算法的重抽样单位都是原始大厅。"),
            table([seed_col, tr("Streams","后续随机性"), tr("Upgrade − stay, model [95%]","模型续局升本减留本 [95%]"),
                   tr("Interaction [95%]","交互项 [95%]")], sensitivity),
            "## " + tr("Health and board development", "后两回合的血量与场面"),
            tr("T and T+1 use recorded recruitment-end snapshots. T+2 uses the first recruit decision. Counts give "
               "eligible or observed branch continuations / all continuations. Numeric means are hall-weighted, "
               "conditional on an observed snapshot; terminal and unobserved paths remain in the counts.",
               "T 和 T+1 按招募结束快照统计，T+2 取首个招募决策。到场和快照分别列出实际续局数／全部续局数。"
               "数值按源大厅加权，在有快照的续局中计算。各臂终局时间和缺失快照均可影响这些条件均值。"),
            table([seed_col, tr("Arm","分支"), tr("When","时点"), tr("Reached","到场"), tr("Observed","快照"),
                   tr("HP","血量"), tr("Armor","护甲"), tr("Tier","酒馆等级"), tr("Board size","随从数"),
                   tr("Board stats","总攻血"), tr("Helper changes","辅助改动次数")], middle),
            "## " + tr("Higher-tier minions over two turns", "两回合内高本随从的出现和转化"),
            tr("Counts refer to branch continuations. An offer counts once per path when the normal shop is at a higher tier than "
               "the starting state and displays an above-start-tier minion. Logged shop views can repeat a card when its buyability "
               "or the tavern tier changes. A purchase must follow the fork action and a known upgrade, with the card "
               "recorded as buyable in that turn's higher shop. "
               "Played and retained require the purchased minion's exact entity ID, traced to the board at the end of T+1. "
               "Missing end snapshots, triples, and entity transformations limit this lower bound. The card column counts "
               "retained entities. The final JSON also gives card-specific sales, plays, shop views and Timewarp choices.",
               "各列为出现对应事件的续局数，同一续局有多次机会时计一次。可见和可买限定普通商店已升级且显示高于起始本数的随从。"
               "同张牌可因可买状态或酒馆等级变化出现在多个视图。买入须在分叉动作后，已主动升本或以更高等级进入本回合，且该牌曾在本回合高本商店中可买。"
               "打出、留场按所购随从的同一实体 ID 连接至 T+1 回合结束，缺快照、三连或实体转换都可能使留场数低估。"
               "卡牌列按留场实体个数排序。逐卡出售、打出、商店与时空选择均记在完整统计和逐局记录中。"),
            table([seed_col, tr("Arm","分支"), tr("Paths","续局"), tr("Shown","见到"), tr("Buyable","可买"),
                   tr("Bought","买入"), tr("Bought+played","买入打出"), tr("Still on board","打出留场"), tr("End T+1 seen","T+1 结束快照"),
                   tr("Used helper","辅助改动的续局"), tr("Upgrade on next click","下一手就升本"), tr("Most retained","留场最多")], components),
            "## " + tr("Representative states", "代表局面")]
    text.append(tr("Each window uses its lowest source-hall index with an eligible state. Final placements appear "
                   "for the original and the two reseeded futures. The card traces below use the original future. "
                   "Card names identify visible offers and actual actions. Canonical card IDs and complete traces for all arms and futures "
                   "are linked in the raw shard.",
                   "每个窗口固定取有合格局面的最小大厅编号。每臂列出原续局及两次重设随机性的最终名次。"
                   "下面的卡牌变动取原续局。原始分片保留原生卡牌 ID、四臂和三种随机性的完整轨迹。"))
    for seed, data in sets.items():
        for ex in data["examples"]:
            details = []
            for arm, arm_data in ex["arms"].items():
                timeline = arm_data["original_stream_turns"]
                cells = [names[arm], "/".join(map(str, arm_data["placements_original_then_reseeded"]))]
                for k in ("buy", "sell", "play", "retained", "shown"):
                    ids = []
                    for payload in timeline.values():
                        if k == "shown":
                            ids += payload["above_start_tier_offers"]
                        elif k == "retained":
                            ids += [e["card"] for e in payload["events"] if e.get("card") and e["kind"] in ("play", "magnetize")
                                    and e.get("retained_at_end") is True]
                        else:
                            ids += [e["card"] for e in payload["events"] if e.get("card") and e["kind"] == k]
                    distinct = list(dict.fromkeys(ids))
                    cells.append(", ".join(card_name(cid) for cid in distinct[:4]) + (" …" if len(distinct) > 4 else "") or "—")
                details.append(cells)
            text.extend(["### " + f"{seed} · {win_names[ex['window']]} · " + tr("hall ", "大厅 ") + str(ex["hall"]),
                         tr("Turn", "回合") + f" {ex['turn']} · " + tr("price", "价格") + f" {ex['price']} · "
                         + tr("tier", "酒馆等级") + f" {ex['root']['tier']} · " + tr("health + armor / units / stats", "血量+护甲／随从数／总攻血") +
                         f" {compact(ex['root'])} · " + tr("model / alternative action IDs", "模型首选／留本替代动作 ID") +
                         f" {ex['preferred_action']}/{ex['best_non_upgrade_action']}. ["
                         + tr("Raw trajectories", "原始轨迹") + f"]({ex['shard']})",
                         table([tr("Arm","分支"), tr("Ranks","三次名次"), tr("Bought","买入"), tr("Sold","卖出"),
                                tr("Played","打出"), tr("Played and retained","打出并留场"),
                                tr("Shown above starting tier","高于起始本数的可见牌")], details)])
    text.extend(["## " + tr("Reading the experiment", "解释范围"),
                 tr("The timing contrast estimates a one-action deviation under the selected policy. The helper "
                    "contrast measures this visible two-turn rule. A weak or harmful helper, sparse state groups, "
                    "survivorship and a fixed opponent bank limit further attribution. Neither contrast isolates the "
                    "effect of any individual card. The two policies visit different states.",
                    "同一模型续局的配对差估计在这些决策点只更改第一步的影响。辅助效果限于这套只用可见信息、持续两回合的规则。"
                    "辅助自身的强弱、局面覆盖、存活者差异和固定对手库都会限制归因。两颗模型访问的局面也不同，单卡的因果收益需要另做对照。"),
                 "[" + tr("Calculation details", "完整统计") + "](stats.json) · [" + tr("Statistical protocol", "预登记统计口径") +
                 "](statistics-protocol.json)"])
    return "\n\n".join(text) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    root = args.root
    result = {"statistics_protocol_sha256": sha(root / "statistics-protocol.json"), "protocol_sha256": sha(root / "protocol.json"),
              "report_code_sha256": sha(Path(__file__)), "seeds": {}}
    catalogs = Path.home() / ".local/share/heartstone-37.2/inputs"
    result["card_name_catalog_sha256"] = {p.name:sha(p) for p in (catalogs / "258741-en.json", catalogs / "258741-zh.json") if p.is_file()}
    for seed in (19001, 29003):
        states, seals = load_seed(root, seed)
        result["seeds"][str(seed)] = describe_seed(states, seals)
        del states
    write(root / "stats.json", (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    for zh, name in ((False, "RESULTS.md"), (True, "RESULTS.zh-CN.md")):
        write(root / name, render(result, zh).encode())
    print("Computed paired hall-level outcomes from all verified state quartets.")


if __name__ == "__main__":
    main()
