"""Check whether production opponent seat closure changes an injected combat-start board."""
from collections import Counter
from pathlib import Path

import capture_recruit_tech_offers37 as capture

study, mix, c, np = capture.study, capture.mix, capture.c, capture.np
OUT = mix.research.OUT / "recorded-close-v1"


def visible(board):
    return [[m[k] for k in ("card", "golden", "atk", "hp", "kw", "bonus_kw")] for m in board]


def recover(engine, field, block, seed):
    cases, key = block["cases"], block["key"]
    n = len(cases)
    env = mix.dev.exam.fnd.env_at(engine, n, key)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    arm = np.random.default_rng(np.random.SeedSequence([seed, key, 113])).integers(0, 4, n)
    tapes = [r["games"][i] for r, i in zip(cases, arm, strict=True)]
    cursor = np.zeros(n, int)
    live = np.ones(n, bool)
    rows = []
    checked = set()
    targets = [1 + (k + key//1000) % 13 for k in range(n)]
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        for slot in own:
            lane = int(slot) // 8
            actions[slot] = tapes[lane]["actions"][cursor[lane]]
            cursor[lane] += 1
        pending = {}
        for lane in np.flatnonzero(live):
            lane = int(lane)
            turn = targets[lane]
            slots = [8*lane+s for s in range(1, 8) if (lane,s) not in checked
                     and seats.done.get(8*lane+s) == (0, turn) and obs["ready"][8*lane+s]
                     and round(float(obs["features"][8*lane+s,0])*20) == turn
                     and actions[8*lane+s] == 0]
            if not slots:
                continue
            game = c.orjson.loads(env.save(lane))["game"]
            if game["turn"] != turn:
                raise ValueError("Wrong round")
            band = turn if turn in seats.bank else min(seats.turns, key=lambda v: (abs(v-turn), -v))
            selected = []
            for slot in slots:
                seat = slot % 8
                index = c.MappedSeats.draw(seats, lane, 0, seat, turn, "board", len(seats.bank[band]))
                expected = visible(seats.bank[band][index]["board"])
                before = visible(game["players"][seat]["board"])
                selected.append(dict(seat=seat, source=field[1][band][index], source_turn=band,
                                     bank_index=index, expected=expected, before=before))
                checked.add((lane, seat))
            pending[lane] = selected
        done, info = c.step(env, live, actions, obs)
        for lane, data in pending.items():
            game = c.orjson.loads(env.save(lane))["game"]
            for row in data:
                turn, seat = targets[lane], row["seat"]
                row.update(lane=lane, native=tapes[lane]["native_seed"], turn=turn)
                if game["seed"] != row["native"] or game["turn"] != turn:
                    row["status"] = "batch_advanced_round_or_game"
                elif not game["players"][seat]["ended_turn"]:
                    row["status"] = "seat_did_not_close"
                else:
                    p = game["players"][seat]
                    row["after"] = visible(p["last_board"])
                    if visible(p["board"]) != row["after"]:
                        raise ValueError("Unexpected intervening board change after closure")
                    row["status"] = "comparable" if row["before"] == row["expected"] else "already_different_before_end"
                rows.append(row)
        for lane in done:
            tape = tapes[lane]
            if (len(tape["actions"]) != cursor[lane] or tape["sources"] != seats.exposures[lane]
                    or tape["placement"] != int(info["placement"][lane*8])):
                raise ValueError("Source, action or terminal tape mismatch")
        if not live.any():
            return dict(targets=targets, native=[t["native_seed"] for t in tapes], rows=rows)
    raise ValueError("Unfinished native replay")


def describe(rows):
    good = [r for r in rows if r["status"] == "comparable"]
    changed = [r for r in good if r["after"] != r["before"]]
    power = lambda b: sum(m[2]+m[3] for m in b)
    diffs = [power(r["after"])-power(r["before"]) for r in good]
    return dict(attempted=len(rows), status=dict(Counter(r["status"] for r in rows)),
        compared=len(good), distinct_halls=len({r["native"] for r in good}),
        distinct_sources=len({r["source"] for r in good}), changed=len(changed),
        changed_sources=len({r["source"] for r in changed}), changed_halls=len({r["native"] for r in changed}),
        higher=sum(d>0 for d in diffs), lower=sum(d<0 for d in diffs),
        sum_atk_hp_delta=sum(diffs), max_delta=max(diffs, default=None), min_delta=min(diffs, default=None))


def main():
    engine, bank, _, _, ref = study.train.field.inputs()
    fields, _ = mix.fields(bank, mix.read(c.direct.pilot.DATA/"banks/train.json"))
    files = {(s,i):study.OUT/str(s)/f"block-{i:03d}.json.gz" for s in study.KEYS for i in (1,2)}
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        study.store.freeze(OUT/"protocol.json", dict(driver=study.train.sha(Path(__file__)),
            engine=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"],
            traces={f"{s}/{i}":study.train.sha(p) for (s,i),p in files.items()},
            observation="128 existing normal training openings, one original action tape per lane. One prospective turn per lane distributed T1..13. Compare actual production opponent slot's ordered card, golden, atk, hp, native keyword and bonus keyword masks immediately before and after its first ready END at that turn. Require before to match the keyed original training board. Omit changed-round batches where same-recruit poststate cannot be established. Retain all missing/omitted denominators. No policy changes, no new performance games. Descriptive of available snapshots, no rank inference."))
        all_rows = []
        native = set()
        for (s,i), p in files.items():
            if (mix.research.RUN/"pause.requested").exists():
                return
            dest = OUT/f"batch-{s}-{i}.json.gz"
            if not dest.exists():
                b = c.read_gz(p)
                if b["partition"] != "fit":
                    raise ValueError("Expected training-fit games")
                c.gzip_write(dest, recover(engine, fields[b["field"]], b, s))
            data = c.read_gz(dest)
            all_rows.extend(data["rows"])
            if native.intersection(data["native"]):
                raise ValueError("Repeated native opening")
            native.update(data["native"])
        result = dict(planned_lobbies=len(native), nominal_seat_opportunities=7*len(native),
                      no_candidate_end=7*len(native)-len(all_rows), overall=describe(all_rows),
                      by_turn={t:describe([r for r in all_rows if r["turn"]==t]) for t in range(1,14)})
        study.store.freeze(OUT/"results.json", result)
        print(result["overall"], flush=True)


if __name__ == "__main__":
    main()
