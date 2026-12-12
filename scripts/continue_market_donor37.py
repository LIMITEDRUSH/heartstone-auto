"""Continue an improving economic donor, assessing each prespecified endpoint inside its actual router."""
import argparse
import time
from pathlib import Path

import check_normal_market_operator37 as market

study,base,c,r,mix,store,torch,np=market.order.study,market.base,market.c,market.r,market.mix,market.store,market.torch,market.np
OUT,RUN=market.OUT.parent/"market-donor-continuation-v1",market.RUN.parent/"market-donor-continuation-v1"
START=1536
STAGES=(1920,2304)
DEV={stage:tuple(1749735037+j*1000000+64*i for i in range(32)) for j,stage in enumerate(STAGES)}


def register():
    previous=mix.read(market.OUT/"results.json")
    if not previous["qualifies"] or previous["equal"]["early768"]["ci"][0]<=0:
        raise ValueError("No measured return from added donor training")
    protocol=mix.read(market.OUT/"protocol.json")
    frozen=mix.read(study.OUT/"runs/ordinary/lock-1536.json")
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),native=study.repair.NEW,
        original_trainer=r.train.sha(Path(study.__file__)),original_optimizer=r.train.sha(Path(base.__file__)),
        original_training=r.train.sha(study.OUT/"protocol.json"),original_market=r.train.sha(Path(market.__file__)),
        original_gain=previous["equal"]["early768"],heads=protocol["heads"],clones=protocol["clones"],donors=frozen,
        bank=protocol["bank"],origins_per_update=32,keys=base.KEYS,start=START,stages=STAGES,dev=DEV,
        reason="A complete unchanged historical stand-alone policy did not qualify as a new whole policy. However, the same market component from twice as many updates improved inside a materially different full-native investment router: +.110 placement with a positive simultaneous lower bound and both seed gains positive. Continue its original optimizer and independent keyed ordinary environments to test whether continued training transfers through the successful decomposition. No imitation or fee quotas. Separate from two newly reset routed PPO experiments. This study specifically preserves the historical restricted filter DURING TRAINING; at all evaluations use the unrestricted original composite.",
        testing="At cumulative update 1920 lock both traders then use 1024 matched new 185-source normal roots per seed, warm 1536 and new 1920. Require each mean rank gain >0, equal-seed gain >=.05, lower 97.5% paired bootstrap above zero, first count >=warm and >=1 in each, top4/eighth counts within 2pp, >=32 genuine paid and >=16 same higher-tier unit fieldings. Stop this continuation on failure. On pass continue to 2304. New 2304 panel uses distinct 1024 roots and must meet identical incremental conditions vs 1920 and gains vs 1536 >=.10 pooled with positive lower and positive points both seeds. Report original rank, first/top4/eighth, wallet payments, tier, and fieldings on all roots for all roles. Descriptive development, no protected data. The two exposures and comparisons are logged; independent confirmation still required. No checkpoint selection within blocks."))


def index(s,i): return OUT/str(s)/f"update-{i:04}.json"


def restore(cat,s,i):
    net,opt,_=study.restore(cat,"ordinary",s,START)
    if i>START:
        ref=mix.read(index(s,i))["checkpoint"]
        path=Path(ref["path"])
        market.fit.offline.checked(path,ref["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["i"],state["next_key"],state["design"])!=(s,i,base.KEYS[s]+128*(i+1),r.train.sha(OUT/"protocol.json")):
            raise ValueError("Donor resume mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    if not opt.state or not all(v["step"].item()>0 for v in opt.state.values()):
        raise ValueError("Lost original donor optimizer")
    return net,opt


def fitting(field,cat,start,end):
    nets={}
    for i in range(start+1,end+1):
        for s in market.SEEDS:
            if base.paused(): return
            dst=index(s,i)
            if dst.exists(): continue
            if s not in nets: nets[s]=restore(cat,s,i-1)
            net,opt=nets[s]
            key=base.KEYS[s]+128*i
            before=time.monotonic()
            rows,cost,data=base.play(study.engine,field,net,key,32,True,s)
            metrics=base.update(net,opt,data,key,32)
            del data
            tape=RUN/str(s)/f"update-{i:04}.json.gz"
            sha=c.gzip_write(tape,rows)
            path=tape.with_suffix("").with_suffix(".pt")
            store.durable(path,lambda fd:torch.save(dict(s=s,i=i,next_key=key+128,design=r.train.sha(OUT/"protocol.json"),
                model=net.state_dict(),optimizer=opt.state_dict()),fd))
            store.freeze(dst,dict(s=s,i=i,key=key,trajectory=dict(path=str(tape),sha256=sha),
                checkpoint=dict(path=str(path),sha256=r.train.sha(path)),absolute=mix.dev.score(rows),
                cost=cost,seconds=time.monotonic()-before,metrics=metrics))
            print("train",s,i,metrics["decisions"],flush=True)
    store.freeze(OUT/f"lock-{end}.json",{s:mix.read(index(s,end))["checkpoint"] for s in market.SEEDS})


def interval(x):
    rng=np.random.default_rng(17641307)
    b=np.concatenate([x[rng.integers(len(x),size=(250,len(x)))].mean(1) for _ in range(80)])
    return dict(mean=float(x.mean()),ci=np.quantile(b,[.0125,.9875]).tolist())


def evaluate(field,cat,start,end):
    dest=OUT/f"dev-{end}"
    if (dest/"results.json").exists(): return
    locks=mix.read(OUT/f"lock-{end}.json")
    if locks!={str(s):mix.read(index(s,end))["checkpoint"] for s in market.SEEDS}: raise ValueError("Unmatched donor endpoints")
    keys=DEV[end]
    absolute,paired,gates,identity={},{},{},None
    contrasts={level:[] for level in sorted({start,START})}
    for s in market.SEEDS:
        actors=market.mid.actors(cat,s)
        panels={}
        for i in sorted({START,start,end}):
            donor=restore(cat,s,i)[0].eval()
            panels[i]=[]
            for key in keys:
                if base.paused(): return
                idx=dest/str(s)/str(i)/f"{key}.json"
                if not idx.exists():
                    rows,cost=market.play(field,cat,actors,donor,"early1536",s,key)
                    path=RUN/f"dev-{end}"/str(s)/str(i)/f"{key}.json.gz"
                    sha=c.gzip_write(path,rows)
                    store.freeze(idx,dict(path=str(path),sha256=sha,cost=cost))
                ref=mix.read(idx)
                panels[i].append(market.archive(Path(ref["path"]),ref["sha256"]))
        base.source_parity(panels)
        ranks={}
        for i,blocks in panels.items():
            rows=sum(blocks,[])
            ids=[g["native_seed"] for g in rows]
            if len(set(ids))!=1024 or (identity is not None and ids!=identity): raise ValueError("Inexact donor cohort")
            identity=ids
            ranks[i]=np.array([g["placement"] for g in rows])
            absolute[f"{s}/{i}"]=dict(market.exam.assess.summarize(blocks),wallet_paid=sum(bool(g["first_fee"]) for g in rows))
        for old in contrasts:
            d=ranks[old]-ranks[end]
            paired[f"{s}/vs-{old}"]=interval(d)
            contrasts[old].append(d)
        warm,now=absolute[f"{s}/{start}"],absolute[f"{s}/{end}"]
        gates[s]=dict(points=all(paired[f"{s}/vs-{k}"]["mean"]>0 for k in contrasts),first=now["first"]>=max(1,warm["first"]),
            top4=now["top4"]>=warm["top4"]-.02*1024,eighth=now["eighth"]<=warm["eighth"]+.02*1024,
            coverage=now["wallet_paid"]>=32 and now["paid_then_higher_tier_fielded"]>=16)
    equal={k:interval(np.mean(v,axis=0)) for k,v in contrasts.items()}
    ok=all(all(row.values()) for row in gates.values()) and all(v["mean"]>=(.05 if k==start else .10) and v["ci"][0]>0 for k,v in equal.items())
    store.freeze(dest/"results.json",dict(absolute=absolute,paired=paired,equal=equal,gates=gates,qualifies=bool(ok),sealed=0))


def run():
    field,cat,_,_=study.inputs()
    for start,end in zip((START,*STAGES[:-1]),STAGES,strict=True):
        if base.paused(): return
        if not (OUT/f"lock-{end}.json").exists(): fitting(field,cat,start,end)
        if base.paused() or not (OUT/f"lock-{end}.json").exists(): return
        with market.order.native_support(): evaluate(field,cat,start,end)
        res=OUT/f"dev-{end}/results.json"
        if not res.exists(): return
        passed=mix.read(res)["qualifies"]
        if not passed or end==STAGES[-1]:
            store.freeze(OUT/"closed.json",dict(update=end,qualifies=passed,results=r.train.sha(res)))
            return


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        register()
        if mode=="run" and not (OUT/"closed.json").exists():
            with base.p.replay.recover.deferred_opponent_discover(): run()
