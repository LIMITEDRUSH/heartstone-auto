"""Replay selected 37.2 route trials and record recruit action state changes."""
import argparse
from itertools import product
from pathlib import Path
from unittest.mock import patch

import test_upgrade_routes37 as routes


SOURCE = routes.OUT
OUTPUT = SOURCE.parent / "transition-followup" / "recruit-trace"
CASES = ("19001.16.ready.t7", "19001.45.ready.t7", "19001.43.ready.t8")
ARMS = ("hold-growth", "up-growth")


def unit_view(unit, catalog):
    card = catalog.cards[unit["card"] + 1]
    return {
        "entity": unit["eid"], "card": card["id"], "name": card["name"],
        "attack": unit["atk"], "health": unit["hp"], "golden": unit["golden"],
        "mission": unit["mission"], "mission_done": unit["mission_done"],
        "counter": unit["counter"], "gems": unit["gems"],
        "activations": unit["activations"], "attachments": unit["attached"],
    }


def inspect(env, lane, catalog):
    game = routes.c.orjson.loads(env.save(lane))["game"]
    player = game["players"][0]
    shop = [offer.get("minion") for offer in player["shop"] if isinstance(offer, dict)]
    return {
        "turn": game["turn"], "health": player["health"], "armor": player["armor"],
        "gold": player["gold"], "next_gold": player["gold_next_turn"],
        "tier": player["tier"], "upgrade_cost": player["upgrade_cost"],
        "actions_this_turn": player["actions_this_turn"],
        "board": [unit_view(unit, catalog) for unit in player["board"]],
        "shop_minions": [unit_view(unit, catalog) for unit in shop if unit],
        "turn_events": player["turn_events"],
        "log": game["log"][-30:],
        "combat": dict(routes.prior.latest_combat(game, game["turn"] - 2)),
    }


def run(with_events):
    engine, bank, catalog, paths, digest = routes.items_and_bank()
    manifest, archive = routes.capture(19001, engine, None, bank, catalog, digest)
    selected = {row["id"]: row for row in manifest["items"] if row["id"] in CASES}
    configs = list(product(selected.values(), routes.SCREEN, ARMS))
    records = [[] for _ in configs]
    native_step = routes.c.step
    native_pair_seal = routes.pair_seal
    decisions = [0] * len(configs)

    def pair_with_logging(states, item, future):
        seal = native_pair_seal(states, item, future)
        game = seal["native"]["game"]
        game["cfg"] = dict(game["cfg"], record_log=True)
        return seal

    def trace_step(env, live, actions, obs):
        pending = []
        for lane in routes.np.flatnonzero(live & obs["ready"][::routes.c.WIDTH]):
            slot = lane * routes.c.WIDTH
            turn = routes.recruit._int(obs["features"][slot, 0], 20)
            action = int(actions[slot])
            step = decisions[lane]
            decisions[lane] += 1
            if turn <= configs[lane][0]["root"]["turn"] + 2:
                detail = routes.prior.action_detail(
                    action, obs["features"][slot], obs["cards"][slot], catalog
                )
                pending.append((lane, step, detail, inspect(env, lane, catalog)))
        ended, info = native_step(env, live, actions, obs)
        for lane, step, detail, before in pending:
            after = inspect(env, lane, catalog) if live[lane] else None
            records[lane].append(dict(step=step, action=detail, before=before, after=after))
        return ended, info

    wanted = {(m["id"], future, arm) for m, future, arm in configs}
    original = {}
    for path in sorted((SOURCE / "raw").glob("screen-19001-*.json.gz")):
        receipt = routes.read(path.with_suffix(".receipt.json"))
        if receipt["sha256"] != routes.store.FINGERPRINT(path):
            raise ValueError(f"Damaged original shard {path}")
        for row in routes.c.read_gz(path):
            key = (row["id"], row["future"], row["arm"])
            if key in wanted:
                original[key] = row

    model = routes.c.load_policy(paths[19001][0], "cuda")
    with patch.object(routes.c, "step", trace_step), patch.object(
        routes, "pair_seal", pair_with_logging if with_events else native_pair_seal
    ):
        replayed = routes.terminal_routes(engine, model, bank, catalog, archive, configs)
    for row, trace in zip(replayed, records, strict=True):
        reference = original[row["id"], row["future"], row["arm"]]
        comparable = dict(row, root_sha=reference["root_sha"]) if with_events else row
        if comparable != reference:
            raise ValueError(f"Replay differs from original: {row['id']}, {row['future']}, {row['arm']}")
        if not trace or not all(item["before"]["turn"] for item in trace):
            raise ValueError("Missing recruit trace")
        row["actions_with_state"] = trace
    destination = OUTPUT / "with-native-events" if with_events else OUTPUT
    output = destination / "traces.json.gz"
    destination.mkdir(parents=True, exist_ok=True)
    fingerprint = routes.c.gzip_write(output, replayed)
    routes.store.freeze(
        destination / "receipt.json",
        dict(protocol_sha256=digest, archive_sha256=fingerprint, cases=list(CASES),
             continuations=len(replayed), original_rows_equal=len(replayed), native_events=with_events)
        if with_events else
        dict(protocol_sha256=digest, archive_sha256=fingerprint, cases=list(CASES),
             continuations=len(replayed), original_rows_equal=len(replayed)),
    )
    print(f"Reproduced {len(replayed)} continuations with recruit traces: {Path(output)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-events", action="store_true")
    run(parser.parse_args().with_events)
