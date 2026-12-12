"""Measure paying now, choosing to buy instead, and decisions after payment under the locked menu policy."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import evaluate_native_menu_exits37 as exam

fit,base,order,mix,r,c,store,np=exam.fit,exam.base,exam.order,exam.mix,exam.r,exam.c,exam.store,exam.np
torch,L=fit.torch,fit.L
OUT=fit.OUT/"investment"
KEYS=tuple(951735037+64*i for i in range(16))
ROLES=("natural","delay","advance","postpaid_clone")


def register():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),development=r.train.sha(exam.OUT/"results.json"),
        weights=mix.read(fit.OUT/"locked.json"),keys=KEYS,roles=ROLES,sources=185,complete_openings=512,
        test="Use new normal full-native development lobbies only after both learned departure policies satisfy the "
             "original-parent rank entrance. No future evidence available to the actor. Test the actual updated "
             "policy from ordinary starts, not just all states where an upgrade is legal. Delay its first natural "
             "elective positive-price payment until its next recruit turn, choosing the next highest original "
             "score on payment menus only. Separately, at its first T2..9 tier-one elective purchase of an "
             "actual minion while a cash upgrade is legal and paying for both is unaffordable, force that "
             "legal payment instead and then hand back immediately. Exclude any game already cash-upgraded before "
             "the purchase from this advance intervention. No intervention if the nominated menu is absent. "
             "The third contrast holds the natural first cash payment fixed, then removes only the new learned "
             "menu-history score through that and the following recruit turn; clone still has free access to all "
             "actions including further upgrades, and history always advances on the submitted actions. No "
             "change before payment or in subsequent turns. All interventions are diagnostic scripts, never "
             "demonstrations or investment labels. Native prices, opponents and free/passive tier changes unaffected.",
        inference="Standardize both natural and intervention clone inference to batches of width 32, compare all "
                  "512 openings and the appropriate naturally reached subset, verifying the exact prefix including "
                  "the pivot for post-payment. List paired delays/advances/postpaid-clone minus natural rank, "
                  "raw first/top4/eighth and subsequent purchases/fielded entities; retain failures and nonchanges. "
                  "Use paired roots conditional on the 185-source bank, equal-seed within shared origins. "
                  "Evidence for all three local questions requires each seed to have >=32 eligible origins and "
                  "a positive reached-subset rank point estimate at each contrast; pooled all-opening lower "
                  "bound >0 for each, using Bonferroni 98.333% two-sided intervals for the three joint means. "
                  "Normal first/paid rates alone do not identify timing. This is a development diagnosis of "
                  "these specific alternatives and cannot open the sealed set."))


class Policy(exam.MenuPolicy):
    def __init__(self,clone,head,role):
        super().__init__(clone,head)
        self.role=role
        self.indices=np.zeros(32,int)
        self.paid=[None]*32
        self.buy=[None]*32
        self.edits=[[] for _ in range(32)]

    def bind(self,orig,env,seats,live):
        obs,own,moves=super().bind(orig,env,seats,live)
        self.own=own
        return obs,own,moves

    def forward(self,f,ids,mask,hero):
        # Fixed width for the otherwise unchanged frozen clone, even when other lanes die early.
        z=super().forward(f,ids,mask,hero)
        if self.role=="natural":
            raw=self.clone.model(f,ids,mask,hero)
            seen=np.zeros((len(f),L.N_ACTIONS),np.uint8)
            for j,counts in enumerate(self.previous):
                for a,n in counts.items(): seen[j,a]=n
            ctx=np.stack([fit.context(row.numpy()) for row in f])
            exact=self.head(raw,torch.from_numpy(seen),torch.from_numpy(ctx))
            if not torch.equal(z.argmax(1),exact.argmax(1)):
                raise ValueError("Standard-width natural action differs from deployed greedy policy")
        result=z.clone()
        shops=f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
        for j,slot in enumerate(self.slots):
            h=slot//8
            turn=self.turns[h]
            ix=int(self.indices[h])
            normal=int(z[j].argmax())
            fee=round(10*float(f[j,11]))
            gold=round(10*float(f[j,7]))
            tier=round(6*float(f[j,10]))
            was_paid=self.paid[h]
            can=bool(mask[j,L.A_UPGRADE]) and fee>0
            if was_paid is None and normal==L.A_UPGRADE and can:
                self.paid[h]=dict(at=ix,turn=turn,fee=fee,tier=tier,gold=gold,action=normal)
            if self.buy[h] is None and was_paid is None and can and tier==1 and 2<=turn<=9 and L.A_BUY<=normal<L.A_SELL:
                item=shops[j,normal-L.A_BUY]
                price=round(5*float(item[2]))
                if item[1]>0 and price>0 and fee+price>gold:
                    self.buy[h]=dict(at=ix,turn=turn,fee=fee,tier=tier,gold=gold,action=normal,price=price)
            selected=normal
            if self.role=="delay" and self.paid[h] and turn==self.paid[h]["turn"] and can and normal==L.A_UPGRADE:
                scores=z[j].clone()
                scores[L.A_UPGRADE]=-torch.inf
                selected=int(scores.argmax())
            elif self.role=="advance" and self.buy[h] and ix==self.buy[h]["at"]:
                selected=L.A_UPGRADE
            elif self.role=="postpaid_clone" and was_paid and turn<=was_paid["turn"]+1:
                selected=int(self.clone.last[j].argmax())
            if selected!=normal:
                if not mask[j,selected]:raise ValueError("Illegal counterfactual decision")
                result[j,selected]=result[j].max()+5
                self.edits[h].append(dict(at=ix,turn=turn,natural=normal,executed=selected))
        return result

    def advance(self,orig,env,live,moves,obs):
        self.indices[self.own//8]+=1
        return super().advance(orig,env,live,moves,obs)


class Padded(torch.nn.Module):
    def __init__(self,clone):
        super().__init__()
        self.model=clone

    def forward(self,*inputs):
        n=len(inputs[0])
        ix=torch.arange(32).clamp(max=n-1)
        self.last=self.model(*(v[ix] for v in inputs))[:n]
        return self.last


def play(field,cat,clone,head,key,s,role):
    ctl=Policy(Padded(clone),head,role)
    with exam.assess.pay.track_deployments(cat) as units,exam.assess.assess.count_native_caps() as caps:
        with patch.object(c,"observation",partial(ctl.bind,c.observation)),patch.object(c,"step",partial(ctl.advance,c.step)):
            rows,cost,_=base.play(order.study.engine,field,ctl,key,32,False,s)
    for h,(g,u,cap) in enumerate(zip(rows,units,caps,strict=True)):
        if len(g["actions"])!=ctl.indices[h]:raise ValueError("Wrong action trace length")
        g.update(natural_paid=ctl.paid[h],alternative_buy=ctl.buy[h],edits=ctl.edits[h],
                 acquisitions=list(u.values()),cap_closes=cap)
    return rows,cost


def stats(x,alpha=.05):
    if not len(x):return dict(n=0,mean=None,interval=None)
    x=np.asarray(x,float)
    boot=np.random.default_rng(959119).choice(x,(10000,len(x)),replace=True).mean(1)
    return dict(n=len(x),mean=float(x.mean()),interval=np.quantile(boot,[alpha/2,1-alpha/2]).tolist())


def score(runs):
    base.source_parity(runs)
    absolute,paired,pooled={}, {}, {role:[] for role in ROLES[1:]}
    gates={}
    for s in fit.SEEDS:
        for role in ROLES: absolute[f"{s}/{role}"]=exam.assess.summarize(runs[s,role])
        natural=sum(runs[s,"natural"],[])
        for role in ROLES[1:]:
            changed,delta,eligible=[],[],[]
            for a,b in zip(natural,sum(runs[s,role],[]),strict=True):
                field="alternative_buy" if role=="advance" else "natural_paid"
                event=a[field]
                if a["native_seed"]!=b["native_seed"] or event!=b[field]:
                    raise ValueError("Different naturally reached pivot")
                if not event or not b["edits"]:
                    if a["actions"]!=b["actions"] or a["placement"]!=b["placement"]:
                        raise ValueError("Changed play without a counterfactual intervention")
                else:
                    k=b["edits"][0]["at"]
                    if (k<event["at"]+int(role=="postpaid_clone") or a["actions"][:k]!=b["actions"][:k]
                        or a["actions"][k]!=b["edits"][0]["natural"] or b["actions"][k]!=b["edits"][0]["executed"]):
                        raise ValueError("Wrong first intervention")
                eligible.append(event is not None)
                changed.append(bool(b["edits"]))
                delta.append(b["placement"]-a["placement"])
            reached=stats(np.asarray(delta)[eligible])
            paired[f"{s}/{role}"]=dict(all=stats(delta),reached=reached,changed=sum(changed))
            gates[f"{s}/{role}"]=reached["n"]>=32 and reached["mean"]>0
            pooled[role].append(delta)
    equal={role:stats(np.mean(x,axis=0),.05/3) for role,x in pooled.items()}
    for role,p in equal.items(): gates[role]=p["interval"][0]>0
    return dict(absolute=absolute,paired=paired,equal=equal,gates=gates,all_supported=all(gates.values()),
                protected_sources=0)


def run():
    if (OUT/"results.json").exists(): return
    if not mix.read(fit.OUT/"transfer/parents/results.json")["entry"]:return
    field,cat,_,_=order.study.inputs()
    runs={}
    for s in fit.SEEDS:
        clone=fit.clone(cat,s)
        head=fit.Head().eval()
        fit.restore(s,"departure",fit.EPOCHS,head)
        for role in ROLES:
            blocks=runs[s,role]=[]
            for k in KEYS:
                if base.paused():return
                ref=OUT/str(s)/role/f"{k}.json"
                path=fit.RUN/"investment"/str(s)/role/f"{k}.json.gz"
                if not ref.exists():
                    rows,cost=play(field,cat,clone,head,k,s,role)
                    sha=c.gzip_write(path,dict(rows=rows,cost=cost))
                    store.freeze(ref,dict(path=str(path),sha256=sha,cost=cost))
                fit.offline.checked(path,mix.read(ref)["sha256"])
                blocks.append(c.read_gz(path)["rows"])
            if len({g["native_seed"] for g in sum(blocks,[])})!=512:raise ValueError("Missing planned openings")
    store.freeze(OUT/"results.json",score(runs))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    register()
    if mode=="run":
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
