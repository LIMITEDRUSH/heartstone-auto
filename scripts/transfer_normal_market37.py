"""Evaluate the locked early-market operators and both original parents on fresh validation openings."""
import argparse
from pathlib import Path

import check_normal_market_operator37 as market
import transfer_native_menu_exits37 as transfer

base, order, r, c, store, mix = market.base, market.order, market.r, market.c, market.store, market.mix
OUT, RUN = market.OUT / "transfer", market.RUN / "transfer"
KEYS = tuple(1699735037 + 64*i for i in range(32))
ROLES = ("early1536", "early768", "incumbent", *transfer.PARENTS)


def register():
    if not mix.read(market.OUT/"results.json")["qualifies"]:
        raise ValueError("The normal-market development experiment did not qualify")
    _, _, parents, _ = order.study.inputs()
    fields = mix.read(transfer.OUT/"validation/fields.json")
    old = mix.read(market.OUT/"protocol.json")
    if set(KEYS) & set(fields["keys"] + old["keys"]):
        raise ValueError("Repeated opening keys")
    store.freeze(OUT/"protocol.json", dict(
        experiment=r.train.sha(Path(__file__)), policy=r.train.sha(Path(market.__file__)),
        parent_rollout=r.train.sha(Path(transfer.__file__)), qualification=r.train.sha(market.OUT/"results.json"),
        native=old["engine"], clones=old["clones"], heads=old["heads"], operators=old["operators"],
        parents={s:h for s,(_,h) in parents.items()}, bank=fields["bank"], groups=fields["groups"],
        keys=KEYS, roles=ROLES, seeds=market.SEEDS, streams="32 normal origins per key, exactly the same openings and per-seat source schedule across all ten actors",
        design="Fresh openings on the historically exposed 40 development sources. 16 blocks drawn from their usual mixed bank and two per each of eight disjoint five-source panels. Report the panels separately. No search, forced upgrades, labels or private opponent inputs. Candidate and early768 use identical full native market delegation from the first nonrepeated ordinary economic decision. Incumbent is the unmodified prior menu actor. Canonical originals use their historical inference filters; native_parent sensitivity uses the same original weights with unrestricted native support. Early768 controls historical training maturity, not equal total training budget.",
        scoring="Report per-seed mean rank, first/top4/eighth, paid/free, tier and same-instance acquisitions. Disclose genuine wallet debits for hybrid roles. Primary contrasts against BOTH original parents, then against incumbent, early768 and both unfiltered parents. Positive placement gain is control minus candidate. Paired percentile 95% intervals by 512 independent simulated openings or the eight complete disjoint groups. Equal own-seed contrast within each shared unit before bootstrap. These estimates are development diagnostics, not sequential confirmation.",
        readiness="On each field both candidates must improve mean rank vs both canonical parents, incumbent and early768. Equal-seed gain vs matched original >=0.20 with lower 95% bound >0. Each candidate needs autonomous verified payment and timely higher-tier fielding, absolute top4 >=50%, first gain vs own canonical >=2pp with lower>0, top4 lower>=-2pp, eighth upper<=2pp. This cannot replace matched-budget evaluation, independent attribution or one-time sealed confirmation.",
        sealed_sources=0))


def load_block(index):
    ref = mix.read(index)
    path = Path(ref["path"])
    market.fit.offline.checked(path, ref["sha256"])
    return c.read_gz(path)["rows"]


def summarize(start, grouped):
    ranks, absolute, identity = {}, {}, None
    for seed in market.SEEDS:
        for role in ROLES:
            blocks = [load_block(OUT/str(seed)/role/f"{key}.json") for key in KEYS[start:start+16]]
            if grouped:
                blocks = [a+b for a,b in zip(blocks[::2],blocks[1::2],strict=True)]
            rows = sum(blocks, [])
            roots = [g["native_seed"] for g in rows]
            if len(set(roots)) != 512 or (identity is not None and roots != identity):
                raise ValueError("Incomplete paired opening cohort")
            identity = roots
            stats = market.exam.assess.summarize(blocks)
            if role not in transfer.PARENTS:
                stats.update(wallet_paid=sum(bool(g["first_fee"]) for g in rows),
                    changed_before_fee=sum(any(not x["post_fee"] for x in g["changes"]) for g in rows))
            absolute[f"{seed}/{role}"] = stats
            ranks[seed,role] = [[{"native_seed":g["native_seed"], "placement":g["placement"]} for g in block] for block in blocks]
    diffs, paired, gates = {}, {}, {}
    for seed in market.SEEDS:
        for other,role in [(s,k) for s in market.SEEDS for k in transfer.PARENTS]+[(seed,"early768"),(seed,"incumbent")]:
            delta = r.compare.compare(ranks[seed,"early1536"], ranks[other,role], grouped)
            diffs[seed,other,role] = delta
            paired[f"{seed}/vs-{other}-{role}"] = r.compare.interval(delta)
        own = paired[f"{seed}/vs-{seed}-canonical"]
        actual = absolute[f"{seed}/early1536"]
        gates[seed] = dict(both_originals=all(diffs[seed,s,"canonical"][:,0].mean()>0 for s in market.SEEDS),
            both_market_controls=all(diffs[seed,seed,k][:,0].mean()>0 for k in ("early768","incumbent")),
            coverage=actual["wallet_paid"]>0 and actual["paid_then_higher_tier_fielded"]>0,
            absolute_top4=actual["top4"]/actual["games"]>=.50,
            first=own["estimate"][1]>=.02 and own["interval"][1][0]>0,
            top4=own["interval"][2][0]>=-.02, eighth=own["interval"][3][1]<=.02)
    equal = {role:r.compare.interval(market.np.mean([diffs[s,s,role] for s in market.SEEDS],axis=0))
             for role in ROLES if role!="early1536"}
    ok = equal["canonical"]["estimate"][0]>=.20 and equal["canonical"]["interval"][0][0]>0
    gates = {s:{k:bool(v) for k,v in g.items()} for s,g in gates.items()}
    return dict(absolute=absolute,paired=paired,equal=equal,gates=gates,
                quality_ready=bool(ok and all(all(g.values()) for g in gates.values())))


def run():
    if (OUT/"results.json").exists(): return
    _,cat,parents,_ = order.study.inputs()
    fields = transfer.field_set()
    actors = {s:market.mid.actors(cat,s) for s in market.SEEDS}
    donors = {(s,i):order.study.restore(cat,"ordinary",s,i)[0].eval() for s in market.SEEDS for i in (768,1536)}
    originals = {}
    for s,(path,sha) in parents.items():
        market.fit.offline.checked(path,sha)
        originals[s] = c.load_policy(path,"cuda" if market.torch.cuda.is_available() else "cpu")
    for i,(key,field) in enumerate(zip(KEYS,fields,strict=True)):
        paired = {}
        for s in market.SEEDS:
            for role in ROLES:
                if base.paused(): return
                index = OUT/str(s)/role/f"{key}.json"
                if not index.exists():
                    if role in transfer.PARENTS:
                        rows,cost = transfer.roll(field,cat,originals[s],role,None,key,s)
                    else:
                        rows,cost = market.play(field,cat,actors[s],donors[s,768 if role=="early768" else 1536],role,s,key)
                    path = RUN/str(s)/role/f"{key}.json.gz"
                    sha = c.gzip_write(path,dict(rows=rows,cost=cost))
                    store.freeze(index,dict(path=str(path),sha256=sha,key=key,count=len(rows),cost=cost))
                rows = load_block(index)
                if len(rows)!=32 or any(not 1<=g["placement"]<=8 for g in rows):
                    raise ValueError("Incomplete normal terminal")
                paired[s,role] = [[{"native_seed":g["native_seed"],"sources":g["sources"]} for g in rows]]
        base.source_parity(paired)
        print("verified",i,key,flush=True)
    standard,groups = summarize(0,False),summarize(16,True)
    store.freeze(OUT/"results.json",dict(normal=standard,source_groups=groups,
        quality_ready=standard["quality_ready"] and groups["quality_ready"],sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    market.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    if mode=="run" and market.torch.cuda.is_available():
        market.torch.cuda.set_per_process_memory_fraction(.22)
    with mix.research.run_lock(OUT):
        register()
        if mode=="run":
            with base.p.replay.recover.deferred_opponent_discover(),order.native_support(),transfer.serialized_parents():
                run()
