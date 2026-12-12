"""Learn whether forgoing a specific early purchase pays using already paired full games."""
import argparse
from collections import Counter
from pathlib import Path

import test_routed_payment37 as paid
import score_routed_stopping37 as stopping
from fit_observed_acquisitions37 import CardFeatures

market, base, mix, c, L, np = paid.market, paid.base, paid.mix, paid.c, paid.L, paid.np
store, sha = paid.store, paid.r.train.sha
OUT = market.OUT.parent / "competing-purchase-value-v1"
ECON = ("turn", "fee", "cash_after_fee", "purchase_price", "board_size", "board_strength")
ITEM = ("hand_size", "health", "armor", "other_affordable_after_fee", "forgone_attack",
        "forgone_health", "board_copies", "hand_copies", "board_tribe_overlap", "empty_board")
ROLES = ("economy", "specific")


def register():
    prior = mix.read(paid.OUT / "results.json")
    if not prior["gates"]["advance"]:
        raise ValueError("Missing paired evidence that blanket early investment hurts rank")
    store.freeze(OUT / "protocol.json", dict(
        code=sha(Path(__file__)), original=sha(paid.OUT / "protocol.json"), evidence=sha(paid.OUT / "results.json"),
        ridge_implementation=sha(Path(stopping.__file__)), printed=sha(Path(__file__).with_name("fit_observed_acquisitions37.py")),
        comparisons=ROLES, seeds=market.SEEDS, native=market.order.study.repair.NEW,
        keys=paid.KEYS, fit_blocks=[i for i in range(len(paid.KEYS)) if i%8<5],
        question="Does the actual card forgone and the current owned board distinguish exceptions to buying when the successful ordinary trader and an immediate cash upgrade compete? Globally buying won on mean rank, while forced investment had more firsts in both previously exposed seeds. Earlier low-dimensional two-opportunity timing fit used the weaker continuer, an earlier board summary and no identity or properties of the forgone item. The ongoing two-offer wait model only defers charges the trader would already make.",
        data="Use the completed 1024 original shared 185-bank roots and two existing native terminal potential outcomes per seed. Exposure includes previously published aggregate rank effects. Fit blocks i modulo 8 = 0..4 (640), remaining 384 internal only. Both seeds, both endpoints and all actions for an opening in the same partition. Reproduce original natural action tape in unchanged corrected native engine. Require identical origin, complete accepted decisions, all original opposed sources and rank. Require exact charged alternative, turn, visible price/gold and common prefix at the original pivot. Choosing to advance on a root without a pivot is impossible. Do not estimate outcomes from observational choices.",
        features=dict(economy=ECON, specific=ITEM, other="Use printed mechanics/tribes of the actual foregone minion, and one-hot printed identifiers with >=12 fitting occurrences, unknowns all zero. Copies are same raw printed identity. Opponent, source, seed, instance ID, action index, future draws and outcomes are excluded from inputs. No hero or card-specific label based on held outcomes."),
        learning="Fit independent regularized linear models by training seed, using fixed class of predictors for economy and specific. Paired response U(advance)-U(buy), U=4.5-rank+2.1*first. Standardization and vocabulary fitted only on training rows; scaling floor .1 and ridge .08*n with intercept penalty 1. Only act on expected utility improvement >.05. Lock both models before scoring held. Same non-pivot policy and same downstream free trader as original; no extra suppression of other payment decisions.",
        screen="All 384 internally held roots per seed. Need >=12 actually advanced and >=32 actual opportunities kept each seed. Specific versus natural positive rank gain per seed and pooled >=.03. Specific versus economy nonnegative each and pooled >=.02. Per seed no loss of firsts or >2pp degradation in top4 or eighth vs natural. Report first, top4, eighth, charged, linked higher-tier played and every paired root. No selection by subgroup, resplitting or cutoff tuning. Only passing merits new normal 185-bank openings; these old endings cannot confirm independently. Failure closes this feature/response family on this archive."))


class PurchaseFeatures:
    def __init__(self, cat):
        printed = CardFeatures(cat)
        self.tags = {k: printed.tags[v["id"]] for k, v in cat.cards.items()}
        self.tribes = {k: printed.tribe[v["id"]] for k, v in cat.cards.items()}

    def describe(self, f, ids, mask, action):
        shop = f[slice(*L.F["shop"])].reshape(L.N_SHOP, L.ITEM_F)
        board = f[slice(*L.F["board"])].reshape(L.N_BOARD, L.MINION_F)
        hand = f[slice(*L.F["hand"])].reshape(L.N_HAND, L.ITEM_F)
        slot = action - L.A_BUY
        if not 0 <= slot < len(shop) or not mask[action] or not mask[L.A_UPGRADE]:
            raise ValueError("Missing legal matched competing purchase or fee")
        card = int(ids[L.C["shop"][0] + slot])
        board_ids = ids[slice(*L.C["board"])][board[:, 0] > 0]
        hand_ids = ids[slice(*L.C["hand"])][hand[:, 1] > 0]
        turn, gold, fee = round(20*float(f[0])), round(10*float(f[7])), round(10*float(f[11]))
        prices = np.rint(5*shop[:, 2])
        price = int(prices[slot])
        if not (shop[slot, 1] > 0 and 2 <= turn <= 9 and round(6*float(f[10])) == 1
                and price > 0 and 0 < fee <= gold < fee+price):
            raise ValueError("Opportunity differs from registered treatment")
        available = mask[L.A_BUY:L.A_SELL] & (shop[:, 1] > 0) & (prices <= gold-fee)
        economy = [turn, fee, gold-fee, price, len(board_ids), np.log1p(10*board[:, 1:3].sum())]
        specific = [float(hand[:, 0].sum()), float(f[5]), float(f[6]), int(available.sum()),
                    10*float(shop[slot, 10]), 10*float(shop[slot, 11]), int((board_ids==card).sum()),
                    int((hand_ids==card).sum()), sum(bool(self.tribes[int(k)] & self.tribes[card]) for k in board_ids),
                    not len(board_ids)]
        return dict(card=card, economy=list(map(float, economy)), extra=np.r_[specific, self.tags[card]].tolist())


def recover(field, encoder, seed, block):
    path = OUT / str(seed) / f"block-{block:03}.json"
    if path.exists():
        return mix.read(path)
    key = paid.KEYS[block]
    ref = mix.read(paid.OUT / str(seed) / f"{key}.json")
    arms = market.archive(Path(ref["path"]), ref["sha256"])
    paid.verify(arms)
    natural = arms["natural"]
    env = market.order.study.engine.BatchEnv(32, seed=key, controlled=tuple(range(8)),
        config=mix.dev.exam.fnd.store.old.full_rules(), threads=2)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    filt = c.action_filter(base.p.filter_spec(), env.n_slots)
    live, cursor = np.ones(32, bool), np.zeros(32, int)
    nodes = [None]*32
    physical = 0
    for h, g in enumerate(natural):
        if c.orjson.loads(env.save(h))["game"]["seed"] != g["native_seed"]:
            raise ValueError("Different native origin")
    for batch in range(1, 4001):
        obs, own, moves = c.observation(env, seats, live)
        if len(own):
            masks = filt.apply(obs["features"][own], obs["action_mask"][own], own)
            for j, slot in enumerate(own):
                h = slot//8
                g, at = natural[h], cursor[h]
                action = g["actions"][at]
                if not masks[j, action]:
                    raise ValueError("Archived action is now illegal")
                event = g["pivots"]["advance"]
                if event and at == event["at"]:
                    node = encoder.describe(obs["features"][slot], obs["cards"][slot], masks[j], action)
                    if node["economy"][:4] != [event["turn"],event["fee"],event["gold"]-event["fee"],event["price"]]:
                        raise ValueError("Current pre-action economy does not match the archive")
                    nodes[h] = node
                moves[slot] = action
                cursor[h] += 1
            filt.record(own, moves[own])
        physical += int(live.sum())
        stopped, info = c.step(env, live, moves, obs)
        for h in stopped:
            g = natural[h]
            if (cursor[h]!=len(g["actions"]) or seats.exposures[h]!=g["sources"]
                    or info["placement"][8*h]!=g["placement"] or bool(nodes[h])!=bool(g["pivots"]["advance"])):
                raise ValueError("Native trajectory failed final identity verification")
        if not live.any():
            break
    if live.any() or physical != ref["cost"]["natural"]["physical_steps"] or batch != ref["cost"]["natural"]["batches"]:
        raise ValueError("Replay incomplete or step schedule changed")
    rows = []
    for h, a in enumerate(natural):
        metrics = []
        for g in (a, arms["advance"][h]):
            metrics.append(dict(rank=g["placement"], fee=bool(g["first_fee"]),
                fielded=any(item.get("board") and item["printed"]>item["paid"]["tier"]
                            and item["board"][1]<=item["paid"]["turn"]+1 for item in g["acquisitions"])))
        rows.append(dict(origin=a["native_seed"], node=nodes[h], endpoints=metrics))
    record = dict(key=key, original_archive=ref["sha256"], physical=physical, batches=batch, rows=rows)
    store.freeze(path, record)
    return record


def inputs(row, role, vocab):
    node = row["node"]
    if node is None:
        return None
    features = node["economy"]
    if role == "specific":
        features = features + node["extra"] + [float(k==node["card"]) for k in vocab]
    return dict(features=features)


def fit_models(panels):
    fitted = {}
    for seed, rows in panels.items():
        counts = Counter(v["node"]["card"] for v in rows if v["node"])
        vocab = sorted(k for k, n in counts.items() if n>=12)
        models = {}
        for role in ROLES:
            examples = []
            for row in rows:
                node = inputs(row, role, vocab)
                if node is not None:
                    a, b = [g["rank"] for g in row["endpoints"]]
                    examples.append((node["features"], a-b+2.1*(int(b==1)-int(a==1))))
            models[role] = stopping.fit(examples)
        fitted[str(seed)] = dict(models=models, vocab=vocab, origins=len(rows))
    store.freeze(OUT/"models.json", dict(design=sha(OUT/"protocol.json"), seeds=fitted))
    return fitted


def assess(panels, fitted):
    detail, joint, gates = {}, {"natural":[], "economy":[]}, {}
    for seed, rows in panels.items():
        p = fitted[str(seed)]
        metrics = {}
        for role in ("natural","advance",*ROLES):
            if role in ROLES:
                chosen = [stopping.defer(p["models"][role], inputs(v,role,p["vocab"])) for v in rows]
            else:
                chosen = [role=="advance" and v["node"] is not None for v in rows]
            outcomes = [v["endpoints"][int(t)] for v,t in zip(rows,chosen,strict=True)]
            ranks = np.array([v["rank"] for v in outcomes])
            metrics[role] = dict(changed=sum(chosen),rank=ranks.tolist(), mean=float(ranks.mean()),
                first=int((ranks==1).sum()),top4=int((ranks<=4).sum()),eighth=int((ranks==8).sum()),
                paid=sum(v["fee"] for v in outcomes),higher_fielded=sum(v["fielded"] for v in outcomes))
        rich, natural = metrics["specific"], metrics["natural"]
        contrasts = {}
        for other in joint:
            diff = np.array(metrics[other]["rank"])-rich["rank"]
            contrasts[other] = paid.interval(diff)
            joint[other].append(diff)
        reached = sum(v["node"] is not None for v in rows)
        gates[str(seed)] = dict(coverage=rich["changed"]>=12 and reached-rich["changed"]>=32,
            natural=contrasts["natural"]["mean"]>0, economy=contrasts["economy"]["mean"]>=0,
            protection=rich["first"]>=natural["first"] and rich["top4"]>=natural["top4"]-.02*len(rows)
                       and rich["eighth"]<=natural["eighth"]+.02*len(rows))
        detail[str(seed)] = dict(origins=[v["origin"] for v in rows], reached=reached, arms=metrics, gains=contrasts)
    pooled = {k:paid.interval(np.mean(v,axis=0)) for k,v in joint.items()}
    passed = all(all(v.values()) for v in gates.values()) and pooled["natural"]["mean"]>=.03 and pooled["economy"]["mean"]>=.02
    store.freeze(OUT/"internal.json", dict(models=sha(OUT/"models.json"), previously_exposed=True,
        detail=detail, equal=pooled, gates=gates, enter_new_field=bool(passed), new_outcomes=0, sealed=0))


def run(mode):
    register()
    if mode=="register" or (OUT/"internal.json").exists():
        return
    field, cat, _, _ = market.order.study.inputs()
    encoder = PurchaseFeatures(cat)
    fitted = None
    for part in ("fit","held"):
        panels = {}
        for seed in market.SEEDS:
            rows = []
            for i in range(len(paid.KEYS)):
                if (i%8<5) != (part=="fit"):
                    continue
                if base.paused():
                    return
                rows.extend(recover(field, encoder, seed, i)["rows"])
            ids = [v["origin"] for v in rows]
            if len(set(ids))!=len(ids) or (panels and ids != [v["origin"] for v in next(iter(panels.values()))]):
                raise ValueError("Duplicate or unpaired opening")
            panels[seed] = rows
        if part=="fit":
            fit_ids = set(ids)
            fitted = fit_models(panels)
        else:
            if fit_ids.intersection(ids):
                raise ValueError("Fit and internal origins overlap")
            assess(panels, fitted)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register","run"))
    mode = cli.parse_args().mode
    market.torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), market.order.native_support():
        run(mode)
