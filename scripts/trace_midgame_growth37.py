"""Account for the T8-to-T10 change in public native board stats using recorded action intervals."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import profile_reachable_strength37 as profile

d, r, c, mix, np, L, store = profile.d, profile.r, profile.c, profile.mix, profile.np, profile.L, profile.store
OUT = profile.OUT/"action-accounting"


def category(action, ids, pending, cat):
    if action == L.A_END:
        return "round_boundary", None
    if L.A_PLAY <= action < L.A_MAGNETIZE or L.A_MAGNETIZE <= action < L.A_MOVE:
        slot = (action-L.A_PLAY)//L.N_POS if action < L.A_MAGNETIZE else (action-L.A_MAGNETIZE)//L.N_BOARD
        card = cat.cards[int(ids[L.N_BOARD+slot])]
        name = "magnetize" if action >= L.A_MAGNETIZE else "play_minion" if card["kind"] == "minion" else "cast_or_use_item"
        return name, card["id"]
    if L.A_BUY <= action < L.A_SELL:
        return "buy", None
    if L.A_SELL <= action < L.A_ACTIVATE:
        return "sell", None
    if L.A_ACTIVATE <= action < L.A_CHOOSE:
        return "activate_board", None
    if L.A_CHOOSE <= action < L.A_PLAY:
        return f"prompt_{pending}", None
    if action in (4, 5):
        return "hero_power", None
    return ("other" if action < L.A_MOVE else "move_or_flip"), None


def tally(s, i, cat):
    p = d.OUT/str(s)/f"block-{i:03d}.json"
    meta = mix.read(p)
    r.train.old.expect_sha(Path(meta["arrays"]), meta["sha256"])
    r.train.old.expect_sha(p.with_suffix(".json.gz"), meta["tapes_sha256"])
    games = c.read_gz(p.with_suffix(".json.gz"))["games"]
    with np.load(meta["arrays"]) as archive:
        f, ids, tag, side, act = [archive[k] for k in ("f","ids","tag","side","act")]
    board = f[:,slice(*L.F["board"])].reshape(len(f),L.N_BOARD,L.MINION_F)
    body = np.rint(10*board[:,:,1:3].sum((1,2))).astype(int)
    pending = f[:,slice(*L.F["pending"])].argmax(1)
    rows = []
    amounts = defaultdict(Counter)
    totals = Counter()
    for branch, members in enumerate(games):
        for lane, game in enumerate(members):
            totals["all_trajectories"] += 1
            ix = np.flatnonzero((side == branch) & (tag[:,0] == lane) & (tag[:,1] >= 8) & (tag[:,1] <= 10))
            ends = [ix[(act[ix] == L.A_END) & (tag[ix,1] == t)] for t in (8,10)]
            if any(len(v) != 1 for v in ends):
                totals["missing_unique_archived_end"] += 1
                continue
            ix = ix[(ix >= ends[0][0]) & (ix <= ends[1][0])]
            steps = tag[ix,2]
            actions = np.asarray(game["actions"])
            if not np.array_equal(actions[steps], act[ix]) or (np.diff(steps) <= 0).any():
                raise ValueError("Decision chronology differs from accepted native tape")
            stats = defaultdict(Counter)
            j = 0
            while j < len(ix)-1:
                a = int(act[ix[j]])
                name, card = category(a, ids[ix[j]], int(pending[ix[j]]), cat)
                k = j+1
                # A targeted play is one operation through the final sequential
                # choose prompt, if every intervening accepted code is a choice
                # and the next observation is ordinary in the same turn.
                if name in ("play_minion", "cast_or_use_item", "magnetize", "activate_board", "hero_power", "buy"):
                    next_k = k
                    while next_k < len(ix)-1 and pending[ix[next_k]] != 0 and tag[ix[next_k],1] == tag[ix[j],1]:
                        next_k += 1
                    intermediate = actions[steps[j]+1:steps[next_k]]
                    if tag[ix[next_k],1] == tag[ix[j],1] and pending[ix[next_k]] == 0 and (
                            (intermediate >= L.A_CHOOSE) & (intermediate < L.A_PLAY)).all():
                        k = next_k
                    elif steps[k]-steps[j] != 1:
                        name, card = "unresolved_gap", None
                elif steps[k]-steps[j] != 1:
                    name, card = "unresolved_gap", None
                diff = int(body[ix[k]]-body[ix[j]])
                counters = dict(intervals=1, steps=int(steps[k]-steps[j]), gain=max(diff,0), loss=max(-diff,0),
                    positive=int(diff > 0), negative=int(diff < 0))
                stats[name].update(counters)
                if card:
                    amounts[(name, card)].update(counters)
                j = k
            expected = int(body[ends[1][0]]-body[ends[0][0]])
            if sum(v["gain"]-v["loss"] for v in stats.values()) != expected:
                raise ValueError("Action-interval accounting does not telescope to observed totals")
            rows.append(dict(root=game["native_seed"], side=branch, block=i, rank=game["placement"], end8=int(body[ix[0]]),
                end10=int(body[ix[-1]]), distinct_sources=len({v[2] for v in game["sources"]}), by_operation=dict(stats)))
    return totals, rows, amounts


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), supporting=r.train.sha(profile.OUT/"results.json"),
            blocks=profile.FIT, seed_keys=d.SEEDS,
            question="Separate where the large gap between T8 and T10 arises in actual learner-visible trajectories. For each fitting game of each frozen randomized economic policy, require unique archived explicit ENDs at T8 and T10. Tally actual intervening accepted steps, public stat additions and removals, including the recruit-combat boundaries. Resolve plays through adjacent target choices only if tape verifies every intermediate action; unresolved/missing actions form their own category. Stat changes after a purchase, play, spell, combat or hero ability are changes associated with an action interval and can include effects of multiple cards. The minion play amount includes the new unit's own stats. Rankings are descriptive only. No new simulator outcomes or deployment inputs.",
            use="Test whether targeted study of spell and special-item use is supported: >=100 distinct fitting roots with positive associated change and >=10 percent of all measured positive visible board stat additions from these actual use intervals in each seed. Denominator includes unresolved and boundary gains and all eligible roots irrespective of placement. An affirmative result only justifies a causal new-root operating comparison; a negative result retires this specific scaling hypothesis."))
        if register:
            return
        _, _, cat, _, _ = r.train.field.inputs()
        results = {}
        for s in d.SEEDS:
            if (OUT/f"{s}.json").exists():
                results[s] = mix.read(OUT/f"{s}.json")
                continue
            rows, totals, amounts = [], Counter(), defaultdict(Counter)
            for i in profile.FIT:
                count, new, by_card = tally(s, i, cat)
                rows.extend(new)
                totals.update(count)
                for k, values in by_card.items():
                    amounts[k].update(values)
            by = defaultdict(Counter)
            for row in rows:
                for k, v in row["by_operation"].items():
                    by[k].update(v)
            gross = sum(v["gain"] for v in by.values())
            roots = {v["root"] for v in rows if v["by_operation"].get("cast_or_use_item", {}).get("gain",0) > 0}
            share = by["cast_or_use_item"]["gain"]/gross if gross else 0.
            c.gzip_write(OUT/f"{s}-roots.json.gz", rows)
            result = dict(**totals, included=len(rows), independent_included=len({v["root"] for v in rows}),
                groups=dict(by), gross_positive=gross, spell_item_positive_roots=len(roots), spell_item_share=share,
                qualified=len(roots) >= 100 and share >= .10,
                cards=[dict(operation=k, card=id_, **v) for (k,id_),v in sorted(amounts.items())])
            store.freeze(OUT/f"{s}.json", result)
            results[s] = result
        store.freeze(OUT/"results.json", dict(qualified=all(v["qualified"] for v in results.values()),
            seeds={s:{k:v for k,v in rec.items() if k!="cards"} for s,rec in results.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    main(parser.parse_args().register)
