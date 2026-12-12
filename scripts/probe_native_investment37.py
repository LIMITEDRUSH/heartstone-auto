"""Measure paying now and explicitly ending while a paid upgrade is legal under native action support."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_native_order37 as train

study,base,c,r,mix,store,np,torch=train.study,train.base,train.c,train.r,train.mix,train.store,train.np,train.torch
OUT=train.OUT/"investment-initial"
ROLES=("natural","wait_turn","pay_at_end","no_cash")
KEYS=[611_735_037+64*i for i in range(4)]


def protocol():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),native=study.repair.NEW,models="shared order initializer at 384",
        inputs=r.train.sha(train.OUT/"evaluation/initial/results.json"),keys=KEYS,roles=ROLES,block=32,
        reason="The same full-native initializer has regained autonomous payments and continued recruiting. Previously "
        "the actor depended on six trainer moves and the payment attribution only tested depriving it of its actual "
        "payments. Here also test an explicit naturally chosen End Turn while an actual positive-fee upgrade is legal.",
        arms="Natural vs first naturally selected positive payment delayed to the following recruit (highest currently "
        "legal non-payment until then), vs all voluntary payments suppressed, vs force one payment instead of the "
        "first natural explicit End Turn with a legal paid upgrade. All turns and never-exposed halls retained. "
        "There is no inference from merely declining an upgrade and then possibly buying it later in the same turn. "
        "At the end-turn contrast, force exactly one legal payment then immediately return all control to identical "
        "autonomous weights. Future streams and source draws are paired by the 128 new native openings; no hidden "
        "state for decisions. Fixed 32-row padded inference across all branches. Check actual common prefixes, natural "
        "root metadata, accepted structured upgrade and the resulting tier and wallet. Outcomes never become labels.",
        analysis="Positive = intervened placement minus natural placement. Report all openings and exposed group. "
        "Resample whole opening IDs, same indices across seeds, equal seed means; report 95% intervals. For interpreting "
        "both kinds of timing simultaneously require >=32 affected roots per seed per timing contrast, positive each "
        "seed, and positive lower 2.5% bootstrap quantile per equal-seed contrast (two directional comparisons). "
        "The small screen is descriptive, cannot qualify a trained model; a null does not rule out state subgroups."))


class Intervention(torch.nn.Module):
    def __init__(self,actor,role):
        super().__init__()
        self.actor,self.role=actor,role
        self.lanes=[]
        self.steps=np.zeros(32,dtype=int)
        self.roots=[{} for _ in range(32)]
        self.wait=np.full(32,-1)
        self.overrides=np.zeros(32,dtype=int)
        self.applied={}

    def bind(self,observation,own):
        mask=observation["action_mask"][own]
        self.lanes=(own[mask.sum(1)>1]//8).tolist()
        self.steps[own//8]+=1
        self.applied={}

    def forward(self,f,ids,mask,hero):
        n=len(f)
        if n!=len(self.lanes) or n>32:raise ValueError("Unaligned policy input")
        ix=torch.arange(32).clamp(max=n-1)
        logits=self.actor(f[ix],ids[ix],mask[ix],hero[ix])[:n].clone()
        natural=logits.log_softmax(1).argmax(1).tolist()
        for j,h in enumerate(self.lanes):
            turn,tier,gold,fee=[round(float(f[j,i])*k) for i,k in ((0,20),(10,6),(7,10),(11,10))]
            a=natural[j]
            if not mask[j,3] or fee<=0:continue
            kind="pay" if a==3 else "end" if a==0 else None
            first=kind is not None and kind not in self.roots[h]
            if first:
                root=dict(index=int(self.steps[h]-1),turn=turn,tier=tier,gold=gold,fee=fee,proposed=a)
                self.roots[h][kind]=root
            if self.role=="wait_turn" and first and kind=="pay":self.wait[h]=turn
            if a==3 and (self.role=="no_cash" or (self.role=="wait_turn" and self.wait[h]==turn)):
                alt=logits[j].clone()
                alt[3]=-torch.inf
                a=int(alt.argmax())
                if not mask[j,a] or a==3:raise ValueError("No legal alternative on a voluntary payment")
            if self.role=="pay_at_end" and first and kind=="end":a=3
            if a!=natural[j]:
                logits[j].fill_(-1e9);logits[j,a]=0;self.overrides[h]+=1
            if first:self.applied[h]=(kind,a)
        return logits


def rollout(field,actor,key,s,role):
    intervention=Intervention(actor,role)
    previous=c.observation;step=c.step
    def observe(env,seats,live):
        obs,own,moves=previous(env,seats,live)
        intervention.bind(obs,own)
        return obs,own,moves
    def accept(env,live,actions,obs):
        stopped,info=step(env,live,actions,obs)
        for h,(kind,a) in intervention.applied.items():
            if int(actions[h*8])!=a:raise ValueError("Accepted choice differs from intervention")
            record=intervention.roots[h][kind]
            record["executed"]=a
            if a==3:
                g=c.orjson.loads(env.save(h))["game"];p=g["players"][0]
                record["post"]=dict(turn=g["turn"],tier=p["tier"],gold=p["gold"])
                if p["tier"]<=record["tier"]:raise ValueError("Paid action did not advance tavern tier")
        return stopped,info
    with patch.object(c,"observation",observe),patch.object(c,"step",accept):
        rows,cost,_=base.play(study.engine,field,intervention,key,32,False,s)
    for h,row in enumerate(rows):
        if int(intervention.steps[h])!=len(row["actions"]):raise ValueError("Recorded pre-action count drift")
        row.update(roots=intervention.roots[h],overrides=int(intervention.overrides[h]))
    return {"rows":rows,"cost":cost}


def report(runs):
    base.source_parity(runs)
    scores,paired,equal={}, {}, {}
    effects={k:[] for k in ROLES[1:]}
    for s in train.KEYS:
        natural=sum(runs[s,"natural"],[])
        if len({g["native_seed"] for g in natural})!=128:raise ValueError("Missing normal starts")
        for role in ROLES:
            group=sum(runs[s,role],[]);name=f"{s}-{role}"
            scores[name]=mix.dev.score(group)
            if role=="natural":continue
            kind="end" if role=="pay_at_end" else "pay"
            differences=[];exposed=[]
            for a,b in zip(natural,group,strict=True):
                if a["native_seed"]!=b["native_seed"]:raise ValueError("Wrong native pair")
                ra,rb=a["roots"].get(kind),b["roots"].get(kind)
                if (ra is None)!=(rb is None):raise ValueError("Different exposure")
                if ra is None:
                    if a["actions"]!=b["actions"] or a["placement"]!=b["placement"] or b["overrides"]:
                        raise ValueError("Unexposed opening changed")
                else:
                    i=ra["index"]
                    if (any(ra[k]!=rb[k] for k in ("turn","tier","fee","gold","index","proposed")) or
                        a["actions"][:i]!=b["actions"][:i] or a["actions"][i]==b["actions"][i]):
                        raise ValueError("Pre-intervention trajectory or root differs")
                exposed.append(ra is not None);differences.append(b["placement"]-a["placement"])
            dx=np.array(differences,float);e=np.array(exposed,bool)
            paired[name]=dict(n=len(dx),exposed=int(e.sum()),all=r.compare.interval(dx[:,None]))
            if e.any():paired[name]["conditional"]=r.compare.interval(dx[e,None])
            effects[role].append((dx,e))
    rng=np.random.default_rng(611_735_041)
    ix=rng.integers(0,128,size=(10000,128))
    for k,values in effects.items():
        all_roots=np.mean([d for d,_ in values],axis=0)
        equal[k]=dict(all=r.compare.interval(all_roots[:,None]))
        if all(e.sum()>=8 for _,e in values):
            samples=[]
            for d,e in values:
                counts=e[ix].sum(1)
                samples.append(np.divide((d*e)[ix].sum(1),counts,out=np.full(len(ix),np.nan),where=counts>0))
            averages=np.mean(samples,axis=0);valid=averages[np.isfinite(averages)]
            equal[k]["conditional"]=dict(estimate=float(np.mean([d[e].mean() for d,e in values])),
                interval=np.quantile(valid,[.025,.975]).tolist(),valid_resamples=len(valid))
    direction=all(all(e.sum()>=32 and d[e].mean()>0 for d,e in effects[k]) and
                  equal[k].get("conditional",{}).get("interval",[-1])[0]>0 for k in ("wait_turn","pay_at_end"))
    return dict(absolute=scores,paired=paired,equal_seed=equal,both_timing_directions_supported=bool(direction))


def main(run):
    protocol()
    if not run or (OUT/"results.json").exists():return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),train.native_support():
        field,cat,_,_=study.inputs()
        runs={}
        for s in train.KEYS:
            actor=train.restore(cat,s,"whole",0)[0]
            for role in ROLES:
                blocks=runs[s,role]=[]
                for key in KEYS:
                    if base.paused():return
                    dest=OUT/str(s)/role/f"{key}.json.gz"
                    if not dest.exists():c.gzip_write(dest,rollout(field,actor,key,s,role))
                    blocks.append(c.read_gz(dest)["rows"])
        store.freeze(OUT/"results.json",report(runs))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","run"))
    main(cli.parse_args().mode=="run")
