"""Measure complete historically trained operators from the incumbent's actual first cash upgrade."""
import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import train_postpaid_targets37 as prior
import check_menu_purchase_currency37 as cash
from fit_postpaid_targets37 import interval

mid,exam,fit,c,base,order,mix,store,r,torch,np,L=(prior.mid,prior.exam,prior.fit,prior.c,prior.base,prior.order,
    prior.mix,prior.store,prior.r,prior.torch,prior.np,prior.L)
OUT,RUN=mid.OUT.parent/"mature-paid-continuation-v1",mid.RUN.parent/"mature-paid-continuation-v1"
BLOCKS=tuple(i for i in range(1,97) if i%4)[:32]
OPERATORS=(768,1536)


def protocol():
    store.freeze(OUT/"protocol.json",dict(
        code=r.train.sha(Path(__file__)), donor_locks={n:mix.read(order.study.OUT/f"runs/ordinary/lock-{n:04}.json") for n in OPERATORS},
        originals=r.train.sha(prior.OUT/"data-lock.json"), horizon=r.train.sha(prior.OUT/"horizon/results.json"),
        limited_transfer=r.train.sha(prior.OUT/"results.json"), menu=mid.mix.read(fit.OUT/"locked.json"),
        clones={s:mix.read(fit.offline.receipt(s,"bc",fit.offline.ACTOR))["checkpoint"] for s in mid.SEEDS},
        native=order.study.repair.NEW, bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        historical_policy_constraints=base.p.FILTER, native_rules=mix.dev.exam.fnd.store.old.full_rules(), blocks=BLOCKS,
        collection="First 32 fitting blocks by original index, 1024 ordinary openings per seed. Unmodified normal baseline is "
                   "already exposed; reproduce all previously observed moves, acquisitions, opponent streams and ranks. "
                   "The two new continuation treatments have never been run on these paths. Through the first positive-price "
                   "elective upgrade replay the original actor's accepted prefix, checking all elective public menu hashes; "
                   "verify the actual native wallet debit. Never-paying games stay in all arms. After payment, either "
                   "same-seed 768 or same-seed 1536 controls every remaining eligible native action without lookahead. "
                   "Their own historical no-refreeze, six move and two cancel policy restrictions start from actual public "
                   "action counts since the start of the turn, including the prefix. These are operator restrictions only, "
                   "not native rules. The earlier target router never changed a family or repeated menu; the present "
                   "teacher qualification directly tests when to spend, refresh, sell, buy, place, upgrade again and end.",
        test="Fixture with full donor control from the first action must reproduce all legal accepted actions, opponents, "
             "costed/free upgrades and placements on 32 archived ordinary development games per seed and version. "
             "Qualification uses all 1024 assigned normal openings per seed and keeps failed/no-change continuations. "
             "Both mature seeds must beat their natural normal actor AND matched earlier operator on mean rank. "
             "Each needs >=64 actual changed opening paths and >=16 paid then fielded higher-tier acquisitions. "
             "No fewer firsts and top4/eighth protections 2pp vs its natural baseline. Equal-seed gains >=.10 vs natural "
             "and >=.05 vs 768, with lower bound >0 in both paired 97.5% opening bootstrap intervals (20000 draws, "
             "seeds share sampled openings). No optional stopping, subsetting, or teacher training on null results. "
             "This tests a constrained teacher on prior train-library openings only, not independent development or "
             "promotion. A pass supports a separate trainable native learner; the cutoff and historical filter are not "
             "to be passed off as learner decisions. No 40 or sealed sources, no change to incumbent policy."))


class Continuation(torch.nn.Module):
    def __init__(self,donor,prefix,menus):
        super().__init__()
        self.donor=donor
        self.prefix=prefix
        self.menus=menus
        spec=SimpleNamespace(cfg=SimpleNamespace(**base.p.FILTER))
        self.policy_filter=c.action_filter(spec,32*8)
        self.at=np.zeros(32,dtype=int)
        self.event=[None]*32
        self.origins={}
        self.restrictions=[Counter() for _ in range(32)]
        self.difference=[None]*32

    def bind(self,orig,env,seats,live):
        obs,self.own,actions=orig(env,seats,live)
        if not self.origins:
            self.origins={h:c.orjson.loads(env.save(h))["game"]["seed"] for h in range(32)}
        own=self.own
        raw=obs["action_mask"][own]
        effective=self.policy_filter.apply(obs["features"][own],raw,own)
        active=raw.sum(1)>1
        self.slots=own[active]
        self.effective=effective[active]
        return obs,own,actions

    def forward(self,f,ids,mask,hero):
        lanes=self.slots//8
        actions=np.zeros(len(lanes),np.int64)
        active=[]
        for j,h in enumerate(lanes):
            at=int(self.at[h])
            if self.prefix is not None and self.difference[h] is None:
                sig=fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
                if sig!=self.menus[h][at][0]:
                    raise ValueError("Counterfactual left baseline observation before the first action difference")
            if self.prefix is not None and self.event[h] is None:
                actions[j]=self.prefix[h]["actions"][at]
                if not mask[j,actions[j]]: raise ValueError("Illegal action in unmodified prefix")
                continue
            if not self.effective[j].any() or (self.effective[j]&~mask[j].numpy()).any():
                raise ValueError("Historical operator support exceeds native legal actions")
            count=self.restrictions[h]
            count["elective_suffix"]+=1
            count["policy_narrowed"]+=int((self.effective[j]!=mask[j].numpy()).any())
            count["policy_singleton"]+=int(self.effective[j].sum()==1)
            if self.effective[j].sum()==1:
                actions[j]=self.effective[j].argmax()
            else: active.append(j)
        if active:
            z=self.donor(f[active],ids[active],torch.from_numpy(self.effective[active]),hero[active])
            actions[active]=z.log_softmax(1).argmax(1).numpy()
        if self.prefix is not None:
            for j,h in enumerate(lanes):
                at=int(self.at[h])
                if self.difference[h] is None and actions[j]!=self.prefix[h]["actions"][at]:
                    self.difference[h]=dict(at=at,turn=round(20*float(f[j,0])),base=self.prefix[h]["actions"][at],
                                            chosen=int(actions[j]))
        return torch.zeros_like(mask,dtype=torch.float32).scatter_(1,torch.from_numpy(actions[:,None]),1.)

    def advance(self,orig,env,live,moves,obs):
        debits=[]
        for slot in self.own:
            h=slot//8
            if self.prefix is not None and self.difference[h] is None and moves[slot]!=self.prefix[h]["actions"][self.at[h]]:
                raise ValueError("Missing actual first divergence")
            fee=round(10*float(obs["features"][slot,11]))
            if self.event[h] is None and moves[slot]==L.A_UPGRADE and fee>0 and obs["action_mask"][slot].sum()>1:
                debits.append((h,cash.wallet(env,h,self.origins[h])))
                self.event[h]=dict(at=int(self.at[h]),turn=round(20*float(obs["features"][slot,0])),fee=fee)
        self.policy_filter.record(self.own,moves[self.own])
        self.at[self.own//8]+=1
        done,info=orig(env,live,moves,obs)
        for h,before in debits:
            after=cash.wallet(env,h,self.origins[h])
            if before is None or after is None or after-before!=self.event[h]["fee"]:
                raise ValueError("Unverified first fee")
        return done,info


def play(field,cat,donor,s,key,rows=None,menus=None):
    ctl=Continuation(donor,rows,menus)
    with exam.assess.pay.track_deployments(cat) as units,exam.assess.assess.count_native_caps() as caps:
        with patch.object(c,"observation",partial(ctl.bind,c.observation)),patch.object(c,"step",partial(ctl.advance,c.step)):
            result,used,_=base.play(order.study.engine,field,ctl,key,32,False,s)
    for h,row in enumerate(result):
        if len(row["actions"])!=ctl.at[h]: raise ValueError("Lost native action")
        fee=ctl.event[h]
        row.update(first_fee=fee,restrictions=dict(ctl.restrictions[h]),first_difference=ctl.difference[h],
                   acquisitions=list(units[h].values()),cap_closes=caps[h])
        if rows is None:continue
        orig=rows[h]; expected=orig["first_fee"]
        if (fee is None)!=(expected is None) or (fee and (fee["at"],fee["turn"],fee["fee"])!=(expected["at"],expected["turn"],expected["price"])):
            raise ValueError("Attempted handoff on different payment")
        first=ctl.difference[h]
        if first:
            if not fee or first["at"]<=fee["at"] or row["actions"][:first["at"]]!=orig["actions"][:first["at"]]:
                raise ValueError("Counterfactual changed the pre-payment history")
        elif row["actions"]!=orig["actions"] or row["placement"]!=orig["placement"]:
            raise ValueError("Unexplained different terminal")
    return result,used


def engineering(field,cat,donors):
    key=mix.DEV_BLOCKS[0]
    for (s,n),model in donors.items():
        dst=OUT/str(s)/f"fixture-{n}.json"
        if dst.exists():continue
        if base.paused():return
        p=order.study.OUT/"benchmarks/development"/f"{s}-ordinary-{n:04}"/f"{key}.json.gz"
        old=c.read_gz(p)
        rows,cost=play(field,cat,model,s,key)
        for a,b in zip(old,rows,strict=True):
            if any(a[k]!=b[k] for k in ("actions","upgrades","native_seed","end_turn","placement","sources")):
                raise ValueError("Teacher failed to reproduce intact historically filtered actor")
        store.freeze(dst,dict(origins=len(rows),cost=cost,historical=r.train.sha(p),design=r.train.sha(OUT/"protocol.json")))


def report():
    absolute,conditions,paired,root_ids={}, {}, {}, None
    contrasts={"natural":[], "768":[]}
    execution=Counter()
    for s in mid.SEEDS:
        runs={k:[] for k in ("natural","768","1536")}
        for i in BLOCKS:
            idx=mix.read(OUT/str(s)/f"block-{i:03}.json")
            p=Path(idx["path"]); fit.offline.checked(p,idx["sha256"])
            data=c.read_gz(p)
            for name in runs:runs[name].append(data["arms"][name])
            for name,cost in idx["costs"].items():
                for k,v in cost.items():
                    if k in ("physical_steps","batches","origins"):execution[f"{name}/{k}"]+=v
        base.source_parity(runs)
        ranks={}
        for name,blocks in runs.items():
            rows=sum(blocks,[]); ids=[g["native_seed"] for g in rows]
            if len(set(ids))!=1024 or len(ids)!=1024 or (root_ids is not None and ids!=root_ids):raise ValueError("Root pairing failed")
            root_ids=ids
            stats=exam.assess.summarize(blocks)
            stats["changed"]=sum(bool(g.get("first_difference")) for g in rows)
            stats["narrowed_menus"]=sum(g.get("restrictions",{}).get("policy_narrowed",0) for g in rows)
            absolute[f"{s}/{name}"]=stats
            ranks[name]=np.array([g["placement"] for g in rows])
        mature=absolute[f"{s}/1536"];nat=absolute[f"{s}/natural"]
        g=conditions[str(s)]=dict(changed=mature["changed"]>=64,higher=mature["paid_then_higher_tier_fielded"]>=16,
            first=mature["first"]>=nat["first"],top4=mature["top4"]>=nat["top4"]-.02*1024,
            eighth=mature["eighth"]<=nat["eighth"]+.02*1024)
        for name in contrasts:
            d=ranks[name]-ranks["1536"];contrasts[name].append(d)
            paired[f"{s}/{name}"]=interval(d);g["positive_vs_"+name]=bool(d.mean()>0)
    equal={k:interval(np.mean(v,axis=0)) for k,v in contrasts.items()}
    ok=all(all(g.values()) for g in conditions.values()) and all(v["mean"]>=(.10 if k=="natural" else .05) and v["ci"][0]>0
                                                                  for k,v in equal.items())
    store.freeze(OUT/"results.json",dict(design=r.train.sha(OUT/"protocol.json"),absolute=absolute,conditions=conditions,
        paired=paired,equal=equal,qualifies=ok,costs=dict(execution),sealed_sources=0))


def run():
    field,cat,_,_=order.study.inputs()
    donors={(s,n):order.study.restore(cat,"ordinary",s,n)[0].eval() for s in mid.SEEDS for n in OPERATORS}
    actors={s:mid.actors(cat,s) for s in mid.SEEDS}
    engineering(field,cat,donors)
    original=mix.read(prior.OUT/"data-lock.json")
    for i in BLOCKS:
        for s in mid.SEEDS:
            if base.paused():return
            dst=OUT/str(s)/f"block-{i:03}.json"
            if dst.exists():continue
            idx=prior.OUT/str(s)/dst.name
            fit.offline.checked(idx,original[f"{s}/{i}"])
            ref=mix.read(idx);p=Path(ref["path"]);fit.offline.checked(p,ref["sha256"])
            history=c.read_gz(p)["arms"]["natural"]
            key=ref["key"]
            natural,cost,menus=prior.play(field,cat,actors[s],{},s,key,lambda x:prior.BASE)
            for old,new in zip(history,natural,strict=True):
                if old!=new:raise ValueError("Historical normal operator did not reproduce")
            arms={"natural":natural}; costs={"natural":cost}
            for n in OPERATORS:
                arms[str(n)],costs[str(n)]=play(field,cat,donors[s,n],s,key,natural,menus)
            path=RUN/str(s)/dst.with_suffix(".json.gz").name
            sha=c.gzip_write(path,dict(arms=arms))
            store.freeze(dst,dict(seed=s,block=i,normal_reference=r.train.sha(idx),design=r.train.sha(OUT/"protocol.json"),
                                  path=str(path),sha256=sha,costs=costs))
            print(s,i,flush=True)
    report()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
        protocol()
        if mode=="run":run()
