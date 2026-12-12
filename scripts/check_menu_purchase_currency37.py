"""Verify the actual native wallet charge of posted-price comparison actions on saved trajectories."""
import argparse
from collections import Counter
from pathlib import Path

import collect_midgame_stopping37 as mid

c, mix, order, store, np, r = mid.c, mid.mix, mid.order, mid.store, mid.np, mid.r


def wallet(env, lane, original):
    state = c.orjson.loads(env.save(int(lane)))["game"]
    if state["seed"] != original:
        return None
    return state["players"][0]["stats"]["gold_spent_total"]


def check(field, key, rows, pivots):
    env = order.study.engine.BatchEnv(len(rows), seed=key, controlled=tuple(range(8)),
            config=mix.dev.exam.fnd.store.old.full_rules(), threads=2)
    seats = mix.games.SourceSeats(env,field[0],key,field[1])
    live = np.ones(len(rows),bool)
    at = np.zeros(len(rows),np.int32)
    ledger = []
    for _ in range(4000):
        obs, own, moves = c.observation(env,seats,live)
        samples = []
        for slot in own:
            lane = slot//8
            k = int(at[lane])
            row = rows[lane]
            a = row["actions"][k]
            if not obs["action_mask"][slot,a]:
                raise ValueError("Historical action no longer legal")
            moves[slot] = a
            if k in pivots[lane]:
                event = pivots[lane][k]
                if event["action"] != a:
                    raise ValueError("Audit pivot differs from submitted action")
                samples.append((lane, event, wallet(env,lane,row["native_seed"])))
            at[lane] += 1
        done, info = c.step(env,live,moves,obs)
        for lane, event, before in samples:
            row = rows[lane]
            after = wallet(env,lane,row["native_seed"])
            amount = None if after is None or before is None else after-before
            kind = "unknown" if amount is None else "matched_debit" if amount==event["price"] else "no_debit" if amount==0 else "other_debit"
            ledger.append(dict(native=row["native_seed"], **event, change_in_gold_spent=amount, classification=kind))
        for lane in done:
            row = rows[lane]
            if (at[lane]!=len(row["actions"]) or info["placement"][lane*8]!=row["placement"]
                or row["sources"]!=seats.exposures[lane]):
                raise ValueError("Trajectory or original terminal failed to reproduce")
        if not live.any():
            break
    if live.any() or len(ledger) != sum(map(len,pivots)):
        raise ValueError("Incomplete currency audit")
    return ledger


def probe(mode):
    if mode == "attribution":
        dest = mid.prior.OUT / "currency"
    elif mode == "engineering":
        dest = mid.OUT / "currency"
    else:
        if not (mid.OUT/"models.json").exists():
            raise ValueError("Lock the midgame fits before auditing the complete panel")
        dest = mid.OUT / "currency-panel"
    if (dest/"results.json").exists():
        return
    field = order.study.inputs()[0]
    all_stats = {}
    for s in mid.SEEDS:
        stats = {}
        if mode=="attribution":
            indices = list(enumerate(mid.prior.KEYS, 1))
        elif mode=="engineering":
            indices = [(0,mid.prior.KEYS[0])]
        else:
            indices = list(enumerate(mix.read(mid.OUT/"inputs.json")["keys"],1))
        for i, key in indices:
            if mid.base.paused():
                return
            dst = dest/str(s)/f"block-{i:03}.json"
            if not dst.exists():
                if mode=="attribution":
                    idx=mid.prior.OUT/"exact-inference"/str(s)/"natural"/f"{key}.json"
                else:
                    idx=mid.OUT/str(s)/("engineering.json" if mode=="engineering" else f"block-{i:03}.json")
                ref=mix.read(idx)
                path=Path(ref["path"])
                mid.fit.offline.checked(path,ref["sha256"])
                data=c.read_gz(path)
                if mode=="attribution":
                    rows=data["rows"]
                    pivots=[]
                    for g in rows:
                        items={}
                        for name in ("alternative_buy","natural_paid"):
                            e=g[name]
                            if e:
                                items[e["at"]]=dict(turn=e["turn"], at=e["at"], action=e["action"], kind=name,
                                                    price=e["price"] if name=="alternative_buy" else e["fee"])
                        pivots.append(items)
                else:
                    rows=data["arms"]["natural"]
                    pivots=[{p["at"]:dict(turn=int(t),at=p["at"], action=p["action"],kind="midgame_buy",
                                          price=round(5*p["features"][5])) for t,p in g["pivots"].items()} for g in rows]
                store.freeze(dst,dict(source=r.train.sha(idx), rows=check(field,key,rows,pivots)))
            for row in mix.read(dst)["rows"]:
                stats.setdefault(row["kind"],Counter())[row["classification"]]+=1
        all_stats[str(s)]={k:dict(v) for k,v in stats.items()}
    store.freeze(dest/"results.json",dict(code=r.train.sha(Path(__file__)), by_seed=all_stats,
        scope="Reproduced actual historical actions, terminal and opponent source stream. Compare posted "
              "amount to the own native player's cumulative gold_spent_total change across exactly one "
              "submitted action. Any compound payment with a different total remains separate. No input "
              "to a policy, root exclusion, new sampled future or change of outcome."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("attribution","engineering","cohort"))
    mode=parser.parse_args().mode
    mid.torch.set_num_threads(1)
    with mid.base.p.replay.recover.deferred_opponent_discover(), order.native_support():
        probe(mode)
