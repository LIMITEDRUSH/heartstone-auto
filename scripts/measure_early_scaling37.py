"""Measure access to affordable permanent-bonus producers and later outlets on existing early investment tapes."""
from collections import Counter
from pathlib import Path

import train_sequential_payment37 as fit

train, base, study, mix, r, c, np, L, store = fit.train, fit.base, fit.study, fit.mix, fit.r, fit.c, fit.np, fit.L, fit.store
OUT = fit.OUT / "early-scaling"
PRODUCERS = {"gem": ("BG26_159", "BG26_160", "BG30_123"), "spell": ("BG32_860", "BG32_237", "BG33_924")}
OUTLETS = {"gem": ("BG20_100", "BG20_101", "BG20_104", "BG28_582", "BG28_583"),
           "spell": ("BG28_168", "BG28_503", "BG28_520", "BG28_825", "BG28_845", "BG28_888",
                     "BG28_897", "BG35_951", "BG36_624", "EBG_Spell_014")}


def replay(field, table, key, original):
    env = study.engine.BatchEnv(32, seed=key, controlled=tuple(range(8)),
        config=mix.dev.exam.fnd.store.old.full_rules(), threads=2)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    live = np.ones(32, bool)
    tick = np.zeros(32, int)
    games = [dict(native_seed=g["native_seed"], shift=g["training_shift"], placement=g["placement"],
                  gem={}, spell={}) for g in original]
    for i, g in enumerate(games):
        if c.orjson.loads(env.save(i))["game"]["seed"] != g["native_seed"]:
            raise ValueError("Opening identity mismatch")
    for _ in range(4000):
        obs, own, moves = c.observation(env, seats, live)
        f, cards, mask = (obs[k][own] for k in ("features", "cards", "action_mask"))
        turns = (20*f[:, 0]).round().astype(int)
        shop = cards[:, slice(*L.C["shop"])]
        groups = table[shop] * mask[:, L.A_BUY:L.A_SELL] * (f[:, L.F["pending"][0]] > 0)[:, None]
        for j, slot in enumerate(own):
            h = int(slot) // 8
            i = int(tick[h]); tick[h] += 1
            a = original[h]["actions"][i]
            if not mask[j, a]:
                raise ValueError("Illegal recorded action")
            moves[slot] = a
            t = int(turns[j])
            if t > 12:
                continue
            for tag, source, outlet in (("gem", 1, 2), ("spell", 3, 4)):
                row = games[h][tag]
                if t <= 10 and source in groups[j]:
                    row.setdefault("first_offer", [t, i])
                    if L.A_BUY <= a < L.A_SELL and groups[j, a-L.A_BUY] == source:
                        row.setdefault("first_buy", [t, i])
                if "first_offer" in row and i > row["first_offer"][1] and outlet in groups[j]:
                    row.setdefault("later_outlet_offer", [t, i])
            if a == L.A_END:
                stats = c.orjson.loads(env.save(h))["game"]["players"][0]["stats"]
                for family, keys in (("gem", ("gem_atk", "gem_hp")), ("spell", ("spell_atk", "spell_hp"))):
                    games[h][family].setdefault("bonus_at_ends", {})[str(t)] = [stats[k] for k in keys]
        stopped, info = c.step(env, live, moves, obs)
        for h in stopped:
            if (tick[h] != len(original[h]["actions"]) or seats.exposures[h] != original[h]["sources"] or
                    int(info["placement"][8*h]) != original[h]["placement"]):
                raise ValueError("Historical lobby did not reproduce")
        if not live.any():
            return games
    raise ValueError("Incomplete historical lobby")


def summary(rows, tag):
    counts = Counter(games=len(rows))
    for g in rows:
        z = g[tag]
        counts["offered_by_T10"] += "first_offer" in z
        counts["bought_by_T10"] += "first_buy" in z
        counts["offered_never_bought_with_later_outlet"] += ("first_offer" in z and "first_buy" not in z and "later_outlet_offer" in z)
        counts["at_least_one_actual_bonus_by_T10"] += any(int(t)<=10 and max(b)>0 for t,b in z.get("bonus_at_ends",{}).items())
    return dict(counts)


def main():
    field, cat, _, _ = study.inputs()
    files = {(s, i):fit.receipt(s, i) for s in train.KEYS for i in range(65, 81)}
    store.freeze(OUT / "protocol.json", dict(code=r.train.sha(Path(__file__)), parents={f"{s}/{i}":r.train.sha(p) for (s,i),p in files.items()},
        sources=PRODUCERS, outlets=OUTLETS, evidence=r.train.sha(fit.OUT/"exploration/updates-001-016.json"),
        use="Re-enact the already sampled first sixteen joint-policy training updates. Higher randomized investment "
        "produced many early high-tier states but worse raw mean rank in that window. Count named low/mid-tier "
        "ordinary affordable legal producer offers through T10, actual buys, later affordable ordinary outlet offers "
        "through T12, and real native permanent bonuses before END. Presence of a named source never identifies "
        "the cause of a bonus. Distinguish exposure from purchase or causal gain. For each mechanic to warrant "
        "conditional testing require >=48 offered roots and >=24 first-offered/never-bought with later outlet roots "
        "in each seed, plus a naturally positive bonus by T10 on >=16 origins per seed. No re-optimization or "
        "change of this trial's weights. Unit is the whole ordinary training opening, not repeated shop views."))
    table = np.zeros(max(cat.cards)+1, int)
    for ix, family, names in ((1,"gem",PRODUCERS),(2,"gem",OUTLETS),(3,"spell",PRODUCERS),(4,"spell",OUTLETS)):
        for card in names[family]:
            v = cat.by_id[card]
            if not (v["in_pool"] and v["implemented"] and v["tier"] <= 4):
                raise ValueError(f"Unsupported source/outlet: {card}")
            table[v["cid"]+1] = ix
    results = {}
    for s in train.KEYS:
        rows = []
        for i in range(65,81):
            if base.paused():
                return
            record = mix.read(files[s,i])
            dest = OUT / str(s) / f"observed-{i:03}.json.gz"
            if not dest.exists():
                path = Path(record["tape"]["path"])
                r.train.old.expect_sha(path, record["tape"]["sha256"])
                c.gzip_write(dest, replay(field, table, record["key"], c.read_gz(path)))
            rows.extend(c.read_gz(dest))
        if len({g["native_seed"] for g in rows}) != 512:
            raise ValueError("Expected all 512 recorded starts")
        results[s] = {tag:dict(all=summary(rows,tag), by_shift={str(i):summary([g for g in rows if np.sign(g["shift"])==i],tag)
                                                  for i in (-1,0,1)}) for tag in PRODUCERS}
    def supported(x):
        return (x["offered_by_T10"]>=48 and x["offered_never_bought_with_later_outlet"]>=24 and
                x["at_least_one_actual_bonus_by_T10"]>=16)
    store.freeze(OUT / "results.json",dict(seeds=results,new_independent_games=0,
        available={tag:all(supported(v[tag]["all"]) for v in results.values()) for tag in PRODUCERS}))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    train.torch.set_num_threads(1)
    with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
        main()
