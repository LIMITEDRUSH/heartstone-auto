"""Follow previously verified higher-tier acquisitions through subsequent recruit ends."""
from collections import Counter
from pathlib import Path

import trace_compact_payments37 as prior


c, core, L, np, r, store, mix = prior.c, prior.core, prior.L, prior.np, prior.r, prior.store, prior.mix
OUT = prior.OUT.parent / "deployment-followup"


def tracked(game):
    units = []
    for item in game["purchases"]:
        observed = item["observed_board"]
        payment = game["payments"][item["paid_index"]]
        if (item["played"] is not None and observed and observed[1] <= payment["turn"] + 1
                and item["printed_tier"] > payment["tier"]):
            units.append(dict(eid=item["eid"], card_index=item["card_index"], card=item["card"],
                              paid_turn=payment["turn"], previous_tier=payment["tier"],
                              printed_tier=item["printed_tier"], deployment=observed, ends={}, sales=[]))
    return units


def replay(engine, field, key, games, traces):
    count = len(games)
    env = engine.BatchEnv(count, seed=key, controlled=tuple(range(8)),
                          config=mix.dev.exam.fnd.store.old.full_rules(), threads=2)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    filt = c.action_filter(core.p.filter_spec(), env.n_slots)
    live = np.ones(count, bool)
    cursor = np.zeros(count, int)
    rows = []
    for i, (g, t) in enumerate(zip(games, traces, strict=True)):
        seed = c.orjson.loads(env.save(i))["game"]["seed"]
        if seed != g["native_seed"] or seed != t["native_seed"] or g["placement"] != t["placement"]:
            raise ValueError("Different opening or historical placement")
        rows.append(dict(native_seed=seed, placement=g["placement"], units=tracked(t)))
    total_steps = 0
    for batch in range(1, 4001):
        obs, own, moves = c.observation(env, seats, live)
        if len(own):
            lanes = own // 8
            f = obs["features"][own]
            mask = filt.apply(f, obs["action_mask"][own], own)
            actions = np.array([games[i]["actions"][cursor[i]] for i in lanes])
            if not mask[np.arange(len(own)), actions].all():
                raise ValueError("Stored accepted action is no longer available")
            for j, i in enumerate(lanes):
                action = int(actions[j])
                sell = L.A_SELL <= action < L.A_SELL + L.N_BOARD
                if action != 0 and not sell:
                    continue
                turn = int(round(f[j, 0] * 20))
                ix = int(cursor[i])
                active = [u for u in rows[i]["units"] if u["deployment"][0] <= ix
                          and 0 <= turn - u["deployment"][1] <= 2]
                if not active:
                    continue
                board = c.orjson.loads(env.save(int(i)))["game"]["players"][0]["board"]
                if sell:
                    sold = board[action - L.A_SELL]
                    for u in active:
                        if (sold["eid"], sold["card"]) == (u["eid"], u["card_index"]):
                            u["sales"].append([ix, turn])
                    continue
                bodies = {(b["eid"], b["card"]): b for b in board}
                if len(bodies) != len(board):
                    raise ValueError("Duplicate board identity")
                total = sum(b["atk"] + b["hp"] for b in board)
                for u in active:
                    delta = str(turn - u["deployment"][1])
                    if delta in u["ends"]:
                        raise ValueError("Duplicate recruit end")
                    b = bodies.get((u["eid"], u["card_index"]))
                    u["ends"][delta] = dict(decision=ix, board_total=total,
                                            stats=[b["atk"], b["hp"]] if b else None)
            moves[own] = actions
            filt.record(own, actions)
            cursor[lanes] += 1
        total_steps += int(live.sum())
        stopped, info = c.step(env, live, moves, obs)
        for i in stopped:
            if (cursor[i] != len(games[i]["actions"]) or rows[i]["placement"] != info["placement"][8 * i]
                    or seats.exposures[i] != games[i]["sources"]):
                raise ValueError("Different action count, terminal rank or opponent-source sequence")
        if not live.any():
            return dict(rows=rows, steps=total_steps, batches=batch)
    raise RuntimeError("Unfinished recorded game")


def describe(games):
    counts = Counter()
    stats_gain = []
    for g in games:
        counts["games"] += 1
        counts["games_with_eligible_deployment"] += bool(g["units"])
        for u in g["units"]:
            counts["eligible_deployments"] += 1
            counts["direct_sale_in_horizon"] += bool(u["sales"])
            for offset in ("0", "1", "2"):
                end = u["ends"].get(offset)
                status = "no_observed_end" if end is None else "absent" if end["stats"] is None else "present"
                counts[f"end_plus_{offset}_{status}"] += 1
            initial = u["ends"].get("0", {}).get("stats")
            later = u["ends"].get("2", {}).get("stats")
            if initial is not None and later is not None:
                gain = sum(later) - sum(initial)
                stats_gain.append(gain)
                counts["same_unit_at_both_ends"] += 1
                counts["higher_attack_plus_health_at_later_end"] += gain > 0
        counts["games_with_unit_present_at_later_end"] += any(
            u["ends"].get("2", {}).get("stats") is not None for u in g["units"])
    return dict(counts=dict(counts), mean_body_change=float(np.mean(stats_gain)) if stats_gain else None,
                median_body_change=float(np.median(stats_gain)) if stats_gain else None)


def main():
    tapes = mix.read(prior.probe.OUT / "tapes.json")
    paths = {(s, k): prior.OUT / str(s) / f"{k}.json.gz" for s in core.KEYS for k in prior.probe.KEYS}
    store.freeze(OUT / "protocol.json", dict(driver=r.train.sha(Path(__file__)),
        action_manifest=r.train.sha(prior.probe.OUT / "tapes.json"),
        acquisition_hashes={f"{s}/{k}": r.train.sha(p) for (s, k), p in paths.items()},
        design="Replay all 512 already-scored ordinary update-64 games. Follow each previously verified "
               "bought and deployed unit printed above its prior paid tier and observed on board by the "
               "following turn. Link by matching native card and entity. Sample the visible own board "
               "immediately before accepted END on deployment turn and two following turns. Missing END "
               "is unobserved. Absence is not classified as sale without an actual SELL of that identity. "
               "Count direct sales separately and growth only on the units present at both endpoints. "
               "Continuity between snapshots, causal value and optimality are not inferred."))
    core.torch.set_num_threads(1)
    with mix.research.run_lock(OUT), core.p.replay.recover.deferred_opponent_discover():
        engine, bank, _, _, _ = r.train.field.inputs()
        field = mix.fields(bank, mix.read(c.direct.pilot.DATA / "banks/train.json"))[0][0]
        results = {}
        for s in core.KEYS:
            rows = []
            for key in prior.probe.KEYS:
                if core.paused():
                    return
                src = tapes[f"{s}/{key}/natural"]
                path = prior.probe.OUT / src["path"]
                r.train.old.expect_sha(path, src["sha256"])
                dest = OUT / str(s) / path.name
                if not dest.exists():
                    c.gzip_write(dest, replay(engine, field, key, c.read_gz(path)["rows"],
                                              c.read_gz(paths[s, key])["rows"]))
                rows.extend(c.read_gz(dest)["rows"])
            if len(rows) != 256 or len({g["native_seed"] for g in rows}) != len(rows):
                raise ValueError("Missing or duplicated original games")
            results[s] = describe(rows)
        store.freeze(OUT / "results.json", dict(by_seed=results, new_games=0))


if __name__ == "__main__":
    main()
