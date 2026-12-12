"""Evaluate the two fixed learned revisit policies against each other and their unchanged native clone."""
import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import train_native_menu_exits37 as fit
import evaluate_native_iql37 as assess

np, torch, L, order, base = fit.np, fit.torch, fit.L, fit.order, fit.base
mix, store, r, c = fit.mix, fit.store, fit.r, order.c
OUT = fit.OUT/"development"
KEYS = tuple(891735037+64*i for i in range(16))
ROLES = ("clone",*fit.ROLES)


def register():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),training=r.train.sha(fit.OUT/"protocol.json"),
        keys=KEYS, roles=ROLES, origins=512, bank=185, epoch=fit.EPOCHS,
        statistic="Use paired rank differences on independent simulated normal openings. The same opening is shared "
                  "across actors and both seeds; use the opening-level mean of the two seed contrasts for the joint "
                  "interval. List every arm and cap/paid follow-through; no protected sources or test-best selection. "
                  "Any change requires a nonzero count from an already accepted action at identical actor inputs, "
                  "including hero and native legality, in that same recruit turn. Keep every planned opening."))


class MenuPolicy(torch.nn.Module):
    def __init__(self,clone,head):
        super().__init__()
        self.clone=clone
        self.head=head
        self.menus=[{} for _ in range(32)]
        self.turns=[None]*32
        self.stats=[Counter() for _ in range(32)]
        self.slots=[]
        self.previous=[]

    def forward(self,f,ids,mask,hero):
        if len(self.slots)!=len(f): raise ValueError("Lost the elective learner lane")
        z=self.clone(f,ids,mask,hero)
        ctx,seen=[],[]
        self.previous=[]
        for j,slot in enumerate(self.slots):
            h=slot//8
            t=round(float(f[j,0])*20)
            if self.turns[h]!=t:
                self.menus[h].clear()
                self.turns[h]=t
            floats=f[j].numpy()
            sig=fit.signature(floats,ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy())
            counts=self.menus[h].get(sig)
            if counts is None:
                counts=Counter()
                self.menus[h][sig]=counts
            visited=np.zeros(L.N_ACTIONS,np.uint8)
            for a,n in counts.items(): visited[a]=n
            self.stats[h]["revisited"]+=bool(counts)
            ctx.append(fit.context(floats))
            seen.append(visited)
            self.previous.append(counts)
        score=z if self.head is None else self.head(z,torch.from_numpy(np.stack(seen)),torch.from_numpy(np.stack(ctx)))
        for j in torch.where(z.argmax(1)!=score.argmax(1))[0].tolist():
            if not self.previous[j]: raise ValueError("Changed an unvisited menu")
            self.stats[self.slots[j]//8]["changed"]+=1
        return score

    def bind(self,orig,env,seats,live):
        obs,own,moves=orig(env,seats,live)
        self.slots=own[obs["action_mask"][own].sum(1)>1].tolist()
        self.previous=[]
        return obs,own,moves

    def advance(self,orig,env,live,moves,obs):
        for slot,history in zip(self.slots,self.previous,strict=True):
            history[int(moves[slot])]+=1
        return orig(env,live,moves,obs)


def play(field,cat,clone,head,key,seed):
    ctl=MenuPolicy(clone,head)
    with assess.pay.track_deployments(cat) as units,assess.assess.count_native_caps() as caps:
        with patch.object(c,"observation",partial(ctl.bind,c.observation)),patch.object(c,"step",partial(ctl.advance,c.step)):
            rows,cost,_=base.play(order.study.engine,field,ctl,key,32,False,seed)
    for g,u,cap,stat in zip(rows,units,caps,ctl.stats,strict=True):
        g.update(acquisitions=list(u.values()),cap_closes=cap,menu_history=dict(stat))
    return rows,cost


def engineering():
    field,cat,_,_=order.study.inputs()
    key=assess.KEYS[0]
    for s in fit.SEEDS:
        dest=OUT/str(s)/"engineering.json"
        if dest.exists(): continue
        reference=assess.OUT/str(s)/"bc"/f"{key}.json.gz"
        old=c.read_gz(reference)["rows"]
        rows,cost=play(field,cat,fit.clone(cat,s),fit.Head().eval(),key,s)
        for x,y in zip(rows,old,strict=True):
            if any(x[k]!=y[k] for k in ("native_seed","sources","actions","upgrades","placement","cap_closes","acquisitions")):
                raise ValueError("Zero menu adjustment did not reproduce the actual clone")
        store.freeze(dest,dict(clone_archive=r.train.sha(reference),normal_openings=len(rows),cost=cost,
            complete_accepted_actions=sum(len(g["actions"]) for g in rows),
            revisiting_openings=sum(g["menu_history"].get("revisited",0)>0 for g in rows)))


def run():
    if (OUT/"results.json").exists(): return
    locked=mix.read(fit.OUT/"locked.json")
    if locked!={f"{s}/{role}":mix.read(fit.checkpoint(s,role,fit.EPOCHS))["weight"] for s in fit.SEEDS for role in fit.ROLES}:
        raise ValueError("Final menu heads do not match preselected endpoints")
    store.freeze(OUT/"lock.json",dict(weights=locked,protocol=r.train.sha(OUT/"protocol.json")))
    field,cat,_,_=order.study.inputs()
    runs,abscores,paired,gates={}, {}, {}, {}
    differences={k:[] for k in ROLES[:-1]}
    for s in fit.SEEDS:
        clone=fit.clone(cat,s)
        for role in ROLES:
            head=None
            if role!="clone":
                head=fit.Head().eval()
                fit.restore(s,role,fit.EPOCHS,head)
            blocks=runs[s,role]=[]
            for k in KEYS:
                if base.paused(): return
                path=fit.RUN/"development"/str(s)/role/f"{k}.json.gz"
                index=OUT/str(s)/role/f"{k}.json"
                if not index.exists():
                    rows,cost=play(field,cat,clone,head,k,s)
                    c.gzip_write(path,dict(rows=rows,cost=cost))
                    store.freeze(index,dict(path=str(path),sha256=r.train.sha(path),n=len(rows),cost=cost))
                fit.offline.checked(path,mix.read(index)["sha256"])
                blocks.append(c.read_gz(path)["rows"])
            rows=sum(blocks,[])
            if len(rows)!=512 or len({z["native_seed"] for z in rows})!=512: raise ValueError("Incomplete opening set")
            stats=assess.summarize(blocks)
            stats.update(revisiting_games=sum(z["menu_history"].get("revisited",0)>0 for z in rows),
                changed_games=sum(z["menu_history"].get("changed",0)>0 for z in rows),
                changed_actions=sum(z["menu_history"].get("changed",0) for z in rows))
            abscores[f"{s}/{role}"]=stats
        candidate=abscores[f"{s}/departure"]
        clone_score=abscores[f"{s}/clone"]
        ok=(candidate["first"]>=max(1,clone_score["first"]) and candidate["paid_games"]>=32
            and candidate.get("paid_then_higher_tier_fielded",0)>=16 and candidate["funded_cap_games"]<clone_score["funded_cap_games"]
            and (candidate["top4"]-clone_score["top4"])/512>=-.02 and (candidate["eighth"]-clone_score["eighth"])/512<=.02)
        for other in ROLES[:-1]:
            d=r.compare.compare(runs[s,"departure"],runs[s,other],False)
            differences[other].append(d)
            paired[f"{s}/departure-vs-{other}"]=r.compare.interval(d)
            ok &= d[:,0].mean()>0
        gates[str(s)]=bool(ok)
    base.source_parity(runs)
    equal={role:r.compare.interval(np.mean(gains,axis=0)) for role,gains in differences.items()}
    gates["joint"]=bool(equal["clone"]["estimate"][0]>=.10 and all(v["interval"][0][0]>0 for v in equal.values()))
    store.freeze(OUT/"results.json",dict(absolute=abscores,paired=paired,equal=equal,gates=gates,
        qualifies=all(gates.values()),validation_sources=0,sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","run"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    register()
    if mode!="register":
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            engineering()
            if mode=="run": run()
