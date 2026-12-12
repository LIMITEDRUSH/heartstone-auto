"""Did a verified newly bought, higher-tier minion remain in hand through a voluntary recruit end?"""
from collections import Counter
from pathlib import Path

import trace_native_investment37 as audit

train, study, base, c, r, mix, store = audit.train, audit.study, audit.base, audit.c, audit.r, audit.mix, audit.store
L, np = train.L, train.np
OUT = audit.OUT / "initial-hand-use"


def replay(field, key, games, purchases):
    n = len(games)
    env = study.engine.BatchEnv(n, seed=key, controlled=tuple(range(8)),
                                config=mix.dev.exam.fnd.store.old.full_rules(), threads=2)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    live, cursor = np.ones(n, bool), np.zeros(n, int)
    records = []
    for i, (g, t) in enumerate(zip(games, purchases, strict=True)):
        if c.orjson.loads(env.save(i))["game"]["seed"] != t["native_seed"] or t["native_seed"] != g["native_seed"]:
            raise ValueError("Buy and opening identity mismatch")
        units = []
        for u in t["purchases"]:
            p = t["payments"][u["paid_index"]]
            if u["turn"] <= p["turn"] + 1 and u["printed_tier"] > p["tier"]:
                units.append(dict(buy=u["index"], turn=u["turn"], pay_turn=p["turn"], eid=u["eid"], cid=u["card_index"],
                                  printed=u["printed_tier"], confirmed_play=u["observed_board"], magnetic=u["magnetic"],
                                  first=None, closes=[]))
        records.append(dict(native_seed=g["native_seed"], units=units))
    for _ in range(4000):
        obs, own, moves = c.observation(env, seats, live)
        for slot in own:
            lane = int(slot) // 8
            j = int(cursor[lane])
            act = games[lane]["actions"][j]
            mask = obs["action_mask"][slot]
            if not mask[act]:
                raise ValueError("Historical action outside native support")
            moves[slot] = act
            cursor[lane] += 1
            f = obs["features"][slot]
            turn = round(float(f[0]) * 20)
            units = [u for u in records[lane]["units"] if j > u["buy"] and
                     (j == u["buy"] + 1 or (act == L.A_END and turn <= u["pay_turn"] + 1))]
            if not units:
                continue
            player = c.orjson.loads(env.save(lane))["game"]["players"][0]
            board = {(m["eid"], m["card"]) for m in player["board"]}
            hand = {(m["eid"], m["card"]): k for k, h in enumerate(player["hand"])
                    if (m := h["item"].get("Minion")) is not None}
            for u in units:
                identity = (u["eid"], u["cid"])
                position = hand.get(identity)
                local_slot = None if position is None else position - L.N_HAND * player.get("hand_page", 0)
                visible = local_slot is not None and 0 <= local_slot < L.N_HAND
                placements = []
                if visible:
                    if obs["cards"][slot, L.C["hand"][0] + local_slot] != u["cid"] + 1:
                        raise ValueError("Active hand page and public card disagree")
                    start = L.A_PLAY + local_slot * L.N_POS
                    placements = np.flatnonzero(mask[start:start + L.N_POS]).tolist()
                snapshot = dict(turn=turn, index=j, action=act,
                    zone="board" if identity in board else "hand" if position is not None else "unresolved",
                    visible_hand=visible, legal_position=placements, board_size=len(board),
                    seller_options=int(mask[L.A_SELL:L.A_ACTIVATE].sum()), legal_count=int(mask.sum()),
                    used=player["actions_this_turn"], capped=not player["uncapped"] and player["actions_this_turn"] >= 50)
                if j == u["buy"] + 1:
                    u["first"] = snapshot
                if act == L.A_END:
                    u["closes"].append(snapshot)
        stopped, info = c.step(env, live, moves, obs)
        for lane in stopped:
            if (int(info["placement"][8 * lane]) != games[lane]["placement"] or
                    cursor[lane] != len(games[lane]["actions"]) or seats.exposures[lane] != games[lane]["sources"]):
                raise ValueError("Terminal, accepted actions or opponent path changed")
        if not live.any():
            return records
    raise ValueError("Incomplete replay")


def describe(rows):
    counts = Counter()
    for g in rows:
        events = g["units"]
        counts["games"] += 1
        counts["high_purchase_games"] += bool(events)
        counts["purchases"] += len(events)
        at_ends = [x for u in events for x in u["closes"] if x["zone"] == "hand" and x["visible_hand"]]
        voluntary = [x for x in at_ends if x["legal_count"] > 1 and not x["capped"]]
        counts["still_visible_at_end_games"] += bool(at_ends)
        counts["held_at_forced_cap_games"] += any(x["capped"] for x in at_ends)
        counts["voluntary_end_with_direct_play_games"] += any(x["legal_position"] for x in voluntary)
        counts["voluntary_end_with_full_board_and_sale_games"] += any(x["board_size"] == 7 and x["seller_options"] for x in voluntary)
        counts["actionable_voluntary_end_games"] += any(x["legal_position"] or (x["board_size"] == 7 and x["seller_options"])
                                                      for x in voluntary)
        for u in events:
            counts["first_" + (u["first"]["zone"] if u["first"] else "no_observation")] += 1
            counts["no_end_observed_in_horizon"] += not u["closes"]
            counts["ever_confirmed_play"] += bool(u["confirmed_play"])
            counts["ever_confirmed_magnetic"] += u["magnetic"] is not None
    return dict(counts)


def main():
    field, _, _, _ = study.inputs()
    parent = audit.OUT / "initial"
    store.freeze(OUT / "protocol.json", dict(code=r.train.sha(Path(__file__)), evidence=r.train.sha(parent / "results.json"),
        design="Original B0 ordinary 192 openings per seed, no new outcomes. Only purchased exact minion instance "
        "with higher printed tier than the most recent paid tier and bought by that payment's next round. "
        "At next learner observation and every accepted END through payment+1, distinguish original instance on "
        "board, in full own hand, visible page, unavailable/unresolved or terminal missing. Check actual native mask, "
        "50-action counter, slots, legal sales and individual play placements. Require >=16 different ordinary roots "
        "per seed with visible retained item at non-cap voluntary END and a legal immediate play or full-board sale "
        "to prioritize a conditional end-of-turn purchase-retention intervention on this phenotype. "
        "No automatic reward for deploying. Unresolved is not a sale or an error."))
    result = {}
    for s in train.KEYS:
        collected = []
        for key in mix.DEV_BLOCKS:
            if base.paused():
                return
            dest = OUT / str(s) / f"{key}.json.gz"
            if not dest.exists():
                games = c.read_gz(train.OUT / "evaluation/development-tapes" / f"{s}-initial" / dest.name)
                buys = c.read_gz(parent / str(s) / "purchases" / dest.name)["rows"]
                c.gzip_write(dest, replay(field, key, games, buys))
            collected.extend(c.read_gz(dest))
        if len({g["native_seed"] for g in collected}) != 192:
            raise ValueError("Missing or duplicate original opening")
        result[s] = describe(collected)
    store.freeze(OUT / "results.json", dict(seeds=result, new_openings=0,
        eligible_for_conditional_comparison=all(v["actionable_voluntary_end_games"] >= 16 for v in result.values())))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    train.torch.set_num_threads(1)
    with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
        main()
