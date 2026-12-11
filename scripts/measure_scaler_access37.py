"""Measure actual opportunities, acquisitions and fielding of train-identified growing minions."""
import argparse
from collections import Counter
from pathlib import Path

import learn_recruit_round_growth37 as growth

np, L, d, mix, r, c, store = growth.np, growth.L, growth.d, growth.mix, growth.r, growth.c, growth.store
OUT = growth.OUT/"access"


def inspect(seed, i, chosen):
    p = d.OUT/str(seed)/f"block-{i:03d}.json"
    meta = mix.read(p)
    r.train.old.expect_sha(Path(meta["arrays"]), meta["sha256"])
    tape = p.with_suffix(".json.gz")
    r.train.old.expect_sha(tape, meta["tapes_sha256"])
    games = c.read_gz(tape)["games"][0]
    with np.load(meta["arrays"]) as a:
        take = (a["side"] == 0) & (a["tag"][:, 1] <= 12)
        f, ids, tags, act, ref = [a[k][take] for k in ("f", "ids", "tag", "act", "reference")]
    start = L.C["board"][0]
    def zone(name):
        lo, hi = L.C[name]
        return ids[:, lo-start:hi-start]
    b, h = zone("board"), zone("hand")
    on_board, in_hand = np.isin(b, chosen), np.isin(h, chosen)
    cards_shown = np.column_stack((zone("shop"), zone("choice")))
    menu, legal = f[:, slice(*L.F["pending"])], np.isfinite(ref)
    avail = np.column_stack((legal[:, L.A_BUY:L.A_SELL] & (menu[:, :1] > 0),
                             legal[:, L.A_CHOOSE:L.A_PLAY] & ((menu[:, 2:3] > 0) | (menu[:, 8:9] > 0))))
    avail &= np.isin(cards_shown, chosen)
    rows = []
    for lane, game in enumerate(games):
        ix = np.flatnonzero(tags[:, 0] == lane)
        if np.any(np.diff(tags[ix, 2]) <= 0):
            raise ValueError("Native action tape not chronological")
        offers = ix[avail[ix].any(1)]
        bought, per_turn, alternatives = [], {}, set()
        seen = set(b[ix][on_board[ix]].tolist())
        for j in offers:
            _, t, step = map(int, tags[j])
            if int(act[j]) != game["actions"][step]:
                raise ValueError("Actual acquisition action not aligned")
            source = "shop" if menu[j, 0] else "timewarp" if menu[j, 8] else "discover"
            for k in np.flatnonzero(avail[j]):
                card = int(cards_shown[j, k])
                target = L.A_BUY+k if k < L.N_SHOP else L.A_CHOOSE+k-L.N_SHOP
                per_turn.setdefault((t, source, card), int(step))
                if int(act[j]) == target:
                    later = ix[tags[ix, 2] > step]
                    bought.append(dict(turn=t, source=source, card=card, step=step,
                        later_hand=bool((h[later] == card).any()), later_board=bool((b[later] == card).any()),
                        same_turn_end_board=bool(np.any((b[later] == card).any(1) & (act[later] == L.A_END) & (tags[later, 1] == t)))))
                was_paid = any(u["price"] > 0 and u["decision"] < step for u in game["upgrades"])
                if was_paid and 6 <= t <= 10 and not on_board[j].any() and not in_hand[j].any():
                    alternatives.add((t, source, card))
        missed = []
        for t, src, card in sorted(alternatives):
            end = ix[(tags[ix, 1] == t) & (act[ix] == L.A_END) & (menu[ix, 0] > 0) &
                     (tags[ix, 2] > per_turn[t, src, card])]
            if len(end) and not (b[end[-1]] == card).any():
                missed.append([t, src, card])
        rows.append(dict(root=game["native_seed"], block=i, paid=any(u["price"] > 0 for u in game["upgrades"]),
            observed_offers=[[t, src, cid, step] for (t, src, cid), step in sorted(per_turn.items())],
            accepted=bought, visible_board_cards=sorted(seen), foregone=missed))
    return rows


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        coeff = {}
        for s in d.SEEDS:
            p = growth.OUT/str(s)/"weights.json"
            r.train.old.expect_sha(p, mix.read(growth.OUT/"locked.json")[str(s)])
            w = mix.read(p)
            coeff[s] = dict(zip(w["supported"], w["models"]["with_card_ids"][len(w["models"]["public_summary"]):], strict=True))
        chosen = sorted(k for k in coeff[19001] if min(co.get(k, 0.) for co in coeff.values()) >= .5)
        store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), archive=r.train.sha(d.OUT/"data-protocol.json"),
            weights=mix.read(growth.OUT/"locked.json"), chosen_from_fit=chosen,
            population="Use only the first native behavior sibling in each of the 36 original fitting blocks per seed (1152 independent openings). T4..12 recorded multi-legal decisions, first visible card identities shared by both forecast fits with per-card coefficient >=0.50. This is an explicitly training-selected candidate list and coverage diagnostic, not an evaluation of optimality or ranks.",
            count="A shop offer requires regular recruiting and finite effective BUY; a Discover or Timewarp option requires the correct visible prompt and finite CHOOSE. Track a matching accepted action, and whether that identity is later visible in hand/on board through T12. Aggregate per independent root; no assumption that later identical card is the same entity. Among T6..10 offers with prior positive payment and no tracked scaler yet visible in either hand or board, count distinct roots ending that same round without the offered card on the board. Missing explicit END is not counted as a missed acquisition. Always retain no-opportunity games. No source files outside the 185 training bank.",
            decision="Only if at least 40 independent fit roots per seed had such a feasible but unfielded opportunity, consider a future native test of acquisition followed by active deployment/operation. The fixed shortlist does not grant a terminal benefit or provide a teacher."))
        if register:
            return
        results = {}
        for s in d.SEEDS:
            rows = []
            for i in range(d.BLOCKS):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                if i % 4 != 3:
                    rows.extend(inspect(s, i, chosen))
            if len({v["root"] for v in rows}) != len(rows):
                raise ValueError("Duplicate fit opening")
            by_source = {}
            for src in ("shop", "discover", "timewarp"):
                by_source[src] = dict(offered=sum(any(q[1] == src for q in v["observed_offers"]) for v in rows),
                    accepted=sum(any(q["source"] == src for q in v["accepted"]) for v in rows),
                    subsequently_fielded=sum(any(q["source"] == src and q["later_board"] for q in v["accepted"]) for v in rows),
                    foregone=sum(any(q[1] == src for q in v["foregone"]) for v in rows))
            c.gzip_write(OUT/f"{s}-roots.json.gz", rows)
            results[s] = dict(roots=len(rows), paid=sum(v["paid"] for v in rows),
                offered=sum(bool(v["observed_offers"]) for v in rows), accepted=sum(bool(v["accepted"]) for v in rows),
                accepted_then_body=sum(any(q["later_board"] for q in v["accepted"]) for v in rows),
                ever_visible_on_board=sum(bool(v["visible_board_cards"]) for v in rows),
                foregone=sum(bool(v["foregone"]) for v in rows), by_source=by_source,
                foregone_id_counts=dict(Counter(k for v in rows for k in {q[2] for q in v["foregone"]})))
        store.freeze(OUT/"results.json", dict(seeds=results, sufficient=all(v["foregone"] >= 40 for v in results.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    main(p.parse_args().register)
