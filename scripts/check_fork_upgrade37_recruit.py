"""CPU check of legal routing, entity retention and the two-turn intervention window."""
import json
from pathlib import Path

import orjson
import train_curriculum37 as parent
from bgagent import layout as L

import fork_upgrade37_recruit as tool


def exercise(catalog, seed, target_turn):
    env = parent.taverngym.BatchEnv(1, seed=seed, controlled=(0,),
                                    config={"turn_action_caps": [50], "timewarp_enabled": True}, threads=1)
    trace = None
    counts = dict(model_upgrade_passed=0, pending_passed=0, helper_changes=0)
    for _ in range(1000):
        obs = env.observe()
        f, cards, mask = [obs[key][0] for key in ("features", "cards", "action_mask")]
        default = env.game(0).bot_action(0)
        turn = round(float(f[0]) * 20)
        if turn >= target_turn and not f[1] and trace is None:
            trace = tool.RecruitTrace(catalog, target_turn, round(float(f[10]) * 6))
        action = default
        if trace is not None:
            fork = trace.first
            if not fork and turn <= target_turn + 1:
                if mask[L.A_UPGRADE]:
                    assert tool.assisted_action(f, cards, mask, L.A_UPGRADE, catalog) == L.A_UPGRADE
                    counts["model_upgrade_passed"] += 1
                if not mask[L.A_END]:
                    assert tool.assisted_action(f, cards, mask, default, catalog) == default
                    counts["pending_passed"] += 1
                # Use an intentionally weak legal END to exercise visible purchases and plays.
                default = L.A_END if mask[L.A_END] else default
                action = tool.assisted_action(f, cards, mask, default, catalog)
                counts["helper_changes"] += int(action != default)
            own = (orjson.loads(env.save(0))["game"]["players"][0]
                   if turn <= target_turn + 1 and tool.needs_entity_snapshot(action) else None)
            trace.observe(f, cards, mask, action, default, player=own)
            if turn == target_turn + 2:
                break
        assert mask[action]
        _, done, info = env.step([action])
        assert not info["rejected"][0]
        if done[0]:
            break
    report = trace.finish()
    assert report["next_turn_entry"]["turn"] == target_turn + 2
    assert sum(r["assisted_changes"] for r in report["turns"].values()) == counts["helper_changes"]
    result = dict(seed=seed, fork_turn=target_turn, **counts, buy=0, play=0, sell=0,
                  same_eid_buy_play=0, exact_retained=0, timewarp_views=0)
    bought = set()
    final_eids = set(report["turns"][str(target_turn+1)]["end"]["board_eids"])
    for s, row in report["turns"].items():
        assert row["end_timing"] == "chosen_end" and int(s) == row["start"]["turn"]
        end_eids = set(row["end"]["board_eids"])
        for e in row["events"]:
            if e["kind"] in ("buy","sell","play"):
                result[e["kind"]] += 1
                if e["minion"]:
                    assert e["eid"] is not None
                    if e["kind"] in ("buy","play"):
                        assert e["retained_at_end"] == (e["eid"] in end_eids)
                        assert e["retained_at_window_end"] == (e["eid"] in final_eids)
                        result["exact_retained"] += int(e["retained_at_window_end"])
                    if e["kind"] == "buy":
                        bought.add(e["eid"])
                    elif e["kind"] == "play":
                        result["same_eid_buy_play"] += int(e["eid"] in bought)
        result["timewarp_views"] += sum(v["source"] == "timewarp" for v in row["shop_views"])
    return result


def test_replacement(catalog):
    """Controlled native board with seven small minions and a superior shop minion."""
    env = parent.taverngym.BatchEnv(1, seed=1_777_009_999, controlled=(0,),
                                    config={"turn_action_caps": [50], "timewarp_enabled": True}, threads=1)
    while not env.observe()["action_mask"][0, L.A_END]:
        env.step([env.game(0).bot_action(0)])
    before = orjson.loads(env.save(0))
    game = env.game(0)
    for zone in ("board","hand","shop"):
        game.debug(json.dumps(dict(cmd="clear_zone", p=0, zone=zone)))
    available = [c["id"] for c in catalog.cards.values()
                 if c["kind"] == "minion" and c["in_pool"] and c["tier"] == 1 and not c["normal_id"]]
    for card in available[:7]:
        game.debug(json.dumps(dict(cmd="add_minion", p=0, zone="board", card=card, atk=1, hp=1)))
    target = "BG28_590"
    game.debug(json.dumps(dict(cmd="add_minion", p=0, zone="shop", card=target, atk=75, hp=75)))
    before["game"] = json.loads(game.state_json())
    env.load(0, orjson.dumps(before).decode())
    trace = tool.RecruitTrace(catalog, before["game"]["turn"], 1)
    actions = []
    for _ in range(4):
        obs = env.observe()
        f, cards, mask = [obs[key][0] for key in ("features","cards","action_mask")]
        act = tool.assisted_action(f, cards, mask, L.A_END, catalog)
        player = orjson.loads(env.save(0))["game"]["players"][0]
        trace.observe(f, cards, mask, act, L.A_END, player=player)
        actions.append(int(act))
        _, done, info = env.step([act])
        assert not done[0] and not info["rejected"][0]
    row, = trace.turns.values()
    events = row["events"]
    assert [e["kind"] for e in events] == ["buy","sell","play"] and actions[-1] == L.A_END
    assert events[0]["eid"] == events[2]["eid"] and events[0]["card"] == events[2]["card"] == target
    assert events[0]["retained_at_end"] and events[2]["retained_at_end"]
    return dict(actions=actions, events=events, initial_board_size=7, final_board_size=row["end"]["board_size"])


if __name__ == "__main__":
    catalog = tool.RecruitCatalog(json.loads(parent.taverngym.catalog_json()))
    checks = [exercise(catalog, 1_777_000_123 + i, turn) for i, turn in enumerate((1, 4, 5, 6))]
    for key in ("helper_changes","same_eid_buy_play","exact_retained","model_upgrade_passed","pending_passed","timewarp_views"):
        assert sum(x[key] for x in checks) > 0, key
    out = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/upgrade-forks/recruit-smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(build=parent.taverngym.game_version(), native=parent.taverngym.build_info()["source_hash"],
                source_sha256=parent.digest(Path(tool.__file__)), evidence="CPU native-script lobbies; deliberately "
                "pass legal END as base during the two-turn window to exercise intervention and lineage.",
                checks=checks, native_replacement=test_replacement(catalog))
    parent.write_json(out, data)
    print(json.dumps(data))
