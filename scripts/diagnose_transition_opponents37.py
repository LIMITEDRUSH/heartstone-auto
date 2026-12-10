"""Measure frozen-policy survival and encountered boards under three opponent mixes."""
from statistics import mean, median
from pathlib import Path

import test_upgrade_routes37 as routes


OUT = routes.OUT.parent / "transition-followup" / "opponent-diagnostic"
MIXES = {"script": (), "mixed": (1, 2), "recorded": tuple(range(1, 8))}
START = 1_909_000_000
COUNT = 64
TURNS = range(6, 13)
L, np, c = routes.L, routes.np, routes.c


def battle_rows(game, opponents):
    player = game["players"][0]
    for combat in game["last_combats"]:
        turn = combat["turn"]
        if turn not in TURNS or 0 not in (combat["a"], combat["b"]):
            continue
        ghost = combat["b"] is None
        scouts = [(seat, info["board"]) for seat, info in enumerate(player["scouted"]) if info["turn"] == turn]
        if not scouts and ghost:
            yield turn, dict(group="ghost-unresolved", strength=None, damage=0)
            continue
        if len(scouts) != 1:
            raise ValueError("Ambiguous actual opponent")
        seat, board = scouts[0]
        if seat == 0 or (not ghost and seat not in (combat["a"], combat["b"])):
            raise ValueError("Scouted opponent differs from combat opponent")
        outcome = dict(routes.prior.latest_combat(game, turn)).get(str(turn))
        if outcome is None:
            raise ValueError("No placement-compatible combat record")
        yield turn, dict(
            group="ghost" if ghost else ("recorded" if seat in opponents else "script"),
            strength=sum(m["atk"] + m["hp"] for m in board),
            damage=outcome["damage"] if outcome["outcome"] == "loss" else 0,
        )


def rollout(engine, model, bank, opponents, start):
    controls = (0, *opponents)
    width = len(controls)
    env = engine.BatchEnv(COUNT, seed=start, controlled=controls,
                          config=routes.store.old.full_rules(), threads=6)
    seats = c.RecordedSeats(env, opponents, bank, start) if opponents else None
    filt = c.action_filter(model, env.n_slots)
    alive = np.ones(COUNT, dtype=bool)
    rows = []
    for game in range(COUNT):
        raw = env.save(game).encode()
        state = c.orjson.loads(raw)
        if state["index"] or any(x["previous_warband"] for x in state["game"]["players"]):
            raise ValueError("Expected untouched first lobbies")
        rows.append(dict(game=game, native_seed=state["game"]["seed"], initial_sha256=c.sha(raw),
                         last_recruit=0, combats={}, upgrades=[], max_tier=1))
    for _ in range(4000):
        active = np.repeat(alive, width)
        obs = env.observe()
        if seats and seats.prepare(obs, active):
            obs = env.observe()
        ready = obs["ready"] & active
        learner = np.flatnonzero(ready[::width]) * width
        mask, scores = c.policy_scores(model, obs, learner, filt)
        actions = np.zeros(env.n_slots, dtype=np.int64)
        actions[learner] = scores.argmax(axis=1)
        filt.record(learner, actions[learner])
        ready_other = ready.copy()
        ready_other[::width] = False
        if seats:
            other = np.flatnonzero(ready_other)
            actions[other] = seats.actions(obs, other)
        for slot in learner:
            lane = int(slot) // width
            features = obs["features"][slot]
            turn = routes.recruit._int(features[0], 20)
            tier = routes.recruit._int(features[10], 6)
            row = rows[lane]
            row["max_tier"] = max(row["max_tier"], tier)
            if turn > row["last_recruit"]:
                row["last_recruit"] = turn
                if 7 <= turn <= 13:
                    lane_state = c.orjson.loads(env.save(lane))["game"]
                    row["combats"].update(battle_rows(lane_state, opponents))
            if actions[slot] == L.A_UPGRADE:
                row["upgrades"].append(turn)
                row["max_tier"] = max(row["max_tier"], tier + 1)
        if not obs["action_mask"][np.flatnonzero(ready), actions[ready]].all():
            raise ValueError("Illegal chosen action")
        _, done, info = env.step(actions)
        if info["rejected"][active].any():
            raise ValueError("Rejected action")
        for lane in np.flatnonzero(alive & done[::width]):
            if env.episode_index(int(lane)) == 0:
                state = c.orjson.loads(env.save(int(lane)))["game"]
                rows[lane]["combats"].update(battle_rows(state, opponents))
            place = int(info["placement"][lane * width])
            if not 1 <= place <= 8:
                raise ValueError("Missing terminal placement")
            rows[lane]["placement"] = place
            alive[lane] = False
        if not alive.any():
            return rows
    raise ValueError("Incomplete opponent diagnostic")


def summarize(rows):
    ranks = [row["placement"] for row in rows]
    turns = {}
    for turn in TURNS:
        reached = [row for row in rows if row["last_recruit"] >= turn]
        battles = [row["combats"].get(str(turn), row["combats"].get(turn)) for row in reached]
        strengths = [b["strength"] for b in battles if b and b["strength"] is not None]
        turns[str(turn)] = dict(reached=len(reached), known_strength=len(strengths),
                                median_opponent=median(strengths) if strengths else None)
    return dict(n=len(rows), mean=mean(ranks), first=ranks.count(1), top4=sum(r<=4 for r in ranks),
                last=ranks.count(8), voluntary_upgrade=sum(bool(r["upgrades"]) for r in rows),
                tier3=sum(r["max_tier"]>=3 for r in rows), turns=turns)


def run():
    routes.torch.set_num_threads(2)
    engine, bank, _, paths, digest = routes.items_and_bank()
    protocol = dict(parent_protocol=digest, driver_sha256=routes.store.FINGERPRINT(Path(__file__)),
                    models={str(seed): paths[seed][1] for seed in routes.MODELS},
                    initial_batch_seed=START, lobbies_per_seed_per_mix=COUNT, mixes=MIXES,
                    combat_scope="Observed native scout opponent in turns 6-12. Final combats may be absent "
                                 "after an episode resets. Report both observed and reached denominators.",
                    source="Frozen original weights and recorded opponent draws from the 185 training sources.")
    routes.store.freeze(OUT / "protocol.json", protocol)
    protocol_sha = routes.store.FINGERPRINT(OUT / "protocol.json")
    initial = None
    result = {}
    for seed in routes.MODELS:
        model = c.load_policy(paths[seed][0], "cuda")
        result[str(seed)] = {}
        for label, opponents in MIXES.items():
            raw = routes.replay_shard(
                OUT / "raw" / f"{seed}-{label}.json.gz",
                dict(protocol_sha256=protocol_sha, seed=seed, mix=label, rows=COUNT),
                lambda: [
                    dict(row, illegal=0, rejected=0)
                    for row in rollout(engine, model, bank, opponents, START)
                ],
            )
            identity = [row["native_seed"] for row in raw]
            if initial is None:
                initial = identity
            if len(set(identity)) != COUNT or identity != initial:
                raise ValueError("Opponent arms did not start with matched native lobby seeds")
            result[str(seed)][label] = summarize(raw)
            print(f"{seed} {label}: {result[str(seed)][label]}", flush=True)
        del model
    routes.store.freeze(OUT / "summary.json", dict(protocol_sha256=protocol_sha, results=result))


if __name__ == "__main__":
    run()
