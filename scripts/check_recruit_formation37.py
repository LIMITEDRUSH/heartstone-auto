"""Check learned board moves on actual post-investment opportunities and unseen combat opponents."""
from pathlib import Path

import train_recruit_formation37 as form
from evaluate_native_tech_trades37 import minion

study, mix, c, np = form.study, form.mix, form.c, form.np
OUT, L = form.OUT, form.tech.capture.L


def projected_board(f, ids):
    rows = f[slice(*L.F["board"])].reshape(L.N_BOARD, L.MINION_F)
    cards = ids[slice(*L.C["board"])]
    return [dict(**minion(row), card=int(card)-1) for row, card in zip(rows, cards, strict=True) if row[0] > 0]


def recover(engine, field, block, seed):
    key = block["key"]
    cases = block["cases"]
    n = len(cases)
    arm = np.random.default_rng(np.random.SeedSequence([seed, key, 113])).integers(0, 4, n)
    tapes = [case["games"][a] for case, a in zip(cases, arm, strict=True)]
    targets = np.random.default_rng(np.random.SeedSequence([seed, key, 709])).choice([7, 9, 11], n)
    env = mix.dev.exam.fnd.env_at(engine, n, key)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    cursors, moves, previous_turn = [np.zeros(n, int) for _ in range(3)]
    paid = np.zeros(n, bool)
    live = np.ones(n, bool)
    found = {}
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        for slot in own:
            lane = int(slot) // 8
            f, ids = obs["features"][slot], obs["cards"][slot]
            t = round(float(f[0])*20)
            if previous_turn[lane] != t:
                previous_turn[lane], moves[lane] = t, 0
            j = int(cursors[lane])
            a = tapes[lane]["actions"][j]
            mask = obs["action_mask"][slot]
            if not mask[a]:
                raise ValueError("Original native action no longer legal")
            actions[slot] = a
            if a > L.A_MOVE:
                moves[lane] += 1
                if paid[lane] and t == targets[lane] and moves[lane] == 6:
                    p = c.orjson.loads(env.save(lane))["game"]["players"][0]
                    public = projected_board(f, ids)
                    if any(any(m[k] != b[k] for k in m) for m, b in zip(public, p["board"], strict=True)):
                        raise ValueError("Projection disagrees with own board or slot")
                    legal = (np.flatnonzero(mask[L.A_MOVE+1:]) + L.A_MOVE+1).tolist()
                    for code in legal:
                        form.insert_order(len(public), code)
                    found[lane] = dict(native=tapes[lane]["native_seed"], chosen_arm=int(arm[lane]),
                        turn=t, tier=p["tier"], board=p["board"], original=a, legal=legal, action_index=j,
                        visible_sha=c.array_sha(f), cards_sha=c.array_sha(ids), panel_key=key, lane=lane)
            if a == L.A_UPGRADE and f[11] > 0:
                paid[lane] = True
            cursors[lane] += 1
        done, info = c.step(env, live, actions, obs)
        for lane in done:
            r = tapes[lane]
            if (len(r["actions"]) != cursors[lane] or r["sources"] != seats.exposures[lane]
                    or r["placement"] != int(info["placement"][lane*8])):
                raise ValueError("Training tape, source or terminal mismatch")
        if not live.any():
            return dict(key=key, targets=targets.tolist(), arm=arm.tolist(),
                        lobbies=[r["native_seed"] for r in tapes], roots=list(found.values()))
    raise ValueError("Training tape incomplete")


def check(engine, template, coding, pool, models, root, key):
    rng = np.random.default_rng(key)
    b, t, a = root["board"], root["turn"], root["original"]
    legal = root["legal"]
    choices = [a, form.choose(coding, b, legal, a, None),
               *[form.choose(coding, b, legal, a, w) for w in models]]
    distinct = sorted(set(choices))
    perms = [form.insert_order(len(b), i) for i in distinct]
    scores = np.zeros(len(perms))
    kept, pairs = 0, []
    for _ in range(12):
        s, opp = pool[t][rng.integers(len(pool[t]))]
        future = int(rng.integers(2**62))
        v, k = form.combats(engine, template, form.tech.entry(b, root["tier"]), opp, perms, t, future, 8)
        scores += v
        kept += k
        pairs.append([s, future, k])
    return dict(key=key, native=root["native"], turn=t, choices=choices,
                scores=[float(scores[distinct.index(i)] / kept) for i in choices] if kept else None,
                kept=kept, opponents=pairs, physical_combats=len(perms)*96)


def main():
    with mix.research.run_lock(OUT):
        if (OUT / "local-results.json").exists():
            return
        engine, bank, catalog, _, ref = study.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA / "banks/train.json")
        fields, _ = mix.fields(bank, raw)
        spec = mix.read(OUT / "protocol.json")
        pool = form.pools(bank, raw, spec["split"])["held"]
        template = c.orjson.dumps(c.orjson.loads(mix.dev.exam.fnd.env_at(engine, 1, 677_001_112).save(0))["game"])
        models = [mix.read(OUT / str(s) / "model.json")["weights"] for s in form.KEYS]
        blocks = {(s, i): study.OUT / str(s) / f"block-{i:03d}.json.gz" for s in form.KEYS for i in range(1, 5)}
        study.store.freeze(OUT / "capture-and-combat.json", dict(driver=study.train.sha(Path(__file__)),
            learning=study.train.sha(OUT / "protocol.json"), training_bank=ref["replay_banks"]["warmstart"],
            fits={s: study.train.sha(OUT / str(s) / "model.json") for s in form.KEYS},
            root_inputs={f"{s}/{i}":study.train.sha(path) for (s,i),path in blocks.items()},
            scope="Choose one training action tape per native lobby with independent prior draw, and preassign 7/9/11 equally in probability. Capture only its sixth legal actual board move after a paid upgrade. Validate native IDs, visible attributes, every executed action and full terminal rank. No substitution for missing roots. Twelve held-27-source opponents by eight paired combats for the actually proposed parent/static/both learned moves. Postpayment trigger uses own accepted actions only."))
        results, denom = [], 0
        for (s, i), path in blocks.items():
            if (mix.research.RUN / "pause.requested").exists():
                return
            original = c.read_gz(path)
            if original["partition"] != "fit":
                raise ValueError("Unexpected development tape in formation collection")
            f = OUT / "capture" / f"{s}-{i}.json.gz"
            if not f.exists():
                c.gzip_write(f, recover(engine, fields[original["field"]], original, s))
            roots = c.read_gz(f)
            denom += len(roots["lobbies"])
            checked = OUT / "combat" / f"{s}-{i}.json.gz"
            if not checked.exists():
                coding = form.Formation(catalog)
                c.gzip_write(checked, [check(engine, template, coding, pool, models, root,
                    677_200_000 + (s-19001)*100 + i*100 + root["lane"]) for root in roots["roots"]])
            results.extend(c.read_gz(checked))
        valid = [r for r in results if r["scores"] is not None]
        if len({r["native"] for r in results}) != len(results):
            raise ValueError("Multiple roots from one lobby")
        vals = np.array([r["scores"] for r in valid])
        reports = {}
        for j, s in enumerate(form.KEYS, 2):
            if len(vals):
                gains = vals[:,j,None] - vals[:,:2]
                ci = np.quantile(gains[np.random.default_rng(677300000).integers(len(vals),size=(8000,len(vals)))].mean(1),
                                 [.025, .975], axis=0).T.tolist()
                changed = sum(r["choices"][j] != r["choices"][0] for r in valid)
                est = gains.mean(0).tolist()
                passed = len(valid)>=48 and est[0]>.005 and est[1]>=-.005 and changed>0 and (gains[:,0]>0).any()
                reports[s] = dict(mean_gain_vs_parent_vs_attack=est, fixed_pool_root_95=ci, changed=changed,
                                  passed=bool(passed))
            else:
                reports[s] = dict(changed=0,passed=False)
        study.store.freeze(OUT / "local-results.json", dict(scheduled=denom,eligible=len(results),retained=len(valid),
            fitted_seeds=list(form.KEYS), by_seed=reports,passed_both=all(r["passed"] for r in reports.values()),
            physical_combats=sum(r["physical_combats"] for r in results),new_rank_games=0))
        print(reports, flush=True)


if __name__ == "__main__":
    main()
