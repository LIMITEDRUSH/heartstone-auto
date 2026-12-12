"""Assign a feasible shop goal prospectively and test the locked two-turn skill in full native games."""
import argparse
import hashlib
from functools import partial
from pathlib import Path
from unittest.mock import patch

import train_recruit_pair_goals37 as train

policy,source,torch,np,L=train.policy,train.source,train.torch,train.np,train.L
c,mid,fit,exam=policy.c,train.mid,train.fit,policy.exam
OUT=train.OUT/"development"
KEYS=tuple(1489735037+64*i for i in range(32))
ROLES=("natural","simple",*train.ROLES)


class Controller(exam.MenuPolicy):
    def __init__(self,clone,head,model,role,key,index,base):
        super().__init__(policy.FixedHead(clone),policy.FixedHead(head))
        self.option,self.role,self.key,self.base=model,role,key,base
        self.assigned=[4+(32*index+h)%7 for h in range(32)]
        self.goal=[None]*32
        self.bought=[set() for _ in range(32)]
        self.endpoint=[None]*32
        self.at=np.zeros(32,int)
        self.fees=[None]*32
        self.hashes=[hashlib.sha256() for _ in range(32)]
        self.changed=np.zeros(32,int)
        self.changed_next=np.zeros(32,int)
        self.choices=np.zeros(32,int)
        self.origins={}

    def bind(self,orig,env,seats,live):
        obs,self.own,moves=super().bind(orig,env,seats,live)
        if not self.origins:
            self.origins={h:c.orjson.loads(env.save(h))["game"]["seed"] for h in range(32)}
        return obs,self.own,moves

    def forward(self,f,ids,mask,hero):
        z=super().forward(f,ids,mask,hero)
        actions=z.argmax(1).numpy().copy()
        ix,contexts,marks=[],[],[]
        for j,slot in enumerate(self.slots):
            h=slot//8
            start=self.assigned[h]
            ff,ci,legal=f[j].numpy(),ids[j].numpy(),mask[j].numpy()
            t=round(20*float(ff[0]))
            ordinary=ff[L.F["pending"][0]]>0
            if self.goal[h] is None:
                self.hashes[h].update(fit.signature(ff,ci,np.packbits(legal),hero[j].numpy()))
                if t==start and ordinary and legal[L.A_BUY:L.A_SELL].sum()>=3:
                    board,hand,shop=(source.slots(ci[None],name)[0] for name in ("board","hand","shop"))
                    items=ff[slice(*L.F["shop"])].reshape(-1,L.ITEM_F)
                    pairs=source.opportunity(board,hand,shop,items,legal[L.A_BUY:L.A_SELL],self.base)
                    if pairs:
                        chosen=pairs[np.random.default_rng([self.key,h,90413]).integers(len(pairs))]
                        self.goal[h]=dict(at=int(self.at[h]),turn=start,types=list(chosen),feasible=len(pairs),
                                          paid_before=self.fees[h] is not None)
            if self.goal[h] is None:continue
            pair=self.goal[h]["types"]
            if t==start+2 and ordinary and self.endpoint[h] is None:
                present=set(self.base[source.slots(ci[None],"board")[0]])
                self.endpoint[h]=dict(at=int(self.at[h]),both_visible=all(x in present for x in pair),
                    achieved=all(x in present and x in self.bought[h] for x in pair))
            if t not in (start,start+1):continue
            self.choices[h]+=1
            if self.role=="natural":continue
            ctx,bits=train.state_features(ff,ci,pair,start,self.base)
            if self.role=="simple":
                buy=np.arange(L.A_BUY,L.A_SELL)
                want=buy[legal[buy]&((bits[buy]&5)==5)&((bits[buy]&16)==0)]
                if not len(want):
                    play=np.arange(L.A_PLAY,L.A_MAGNETIZE)
                    want=play[legal[play]&((bits[play]&5)==5)]
                if len(want):actions[j]=want[int(z[j,want].argmax())]
            else:
                ix.append(j);contexts.append(ctx);marks.append(bits)
        if ix:
            scores=self.option(z[ix],torch.from_numpy(np.stack(contexts)),torch.from_numpy(np.stack(marks)))
            actions[ix]=scores.argmax(1).numpy()
        for j,slot in enumerate(self.slots):
            if actions[j]!=int(z[j].argmax()):
                h=slot//8
                self.changed[h]+=1
                self.changed_next[h]+=round(20*float(f[j,0]))==self.assigned[h]+1
        if not mask[np.arange(len(actions)),actions].all():raise ValueError("Option proposed an illegal action")
        self.proposed=actions.copy()
        return torch.zeros_like(z).scatter_(1,torch.from_numpy(actions[:,None]),1.)

    def advance(self,orig,env,live,moves,obs):
        if self.slots and not np.array_equal(self.proposed,moves[self.slots]):
            raise ValueError("Submitted option decision changed before application")
        charges=[]
        for slot in self.own:
            h=slot//8
            t=round(20*float(obs["features"][slot,0]))
            a=int(moves[slot])
            amount=round(10*float(obs["features"][slot,11]))
            if self.fees[h] is None and a==L.A_UPGRADE and amount>0 and obs["action_mask"][slot].sum()>1:
                charges.append((h,policy.evidence.cash.wallet(env,h,self.origins[h])))
                self.fees[h]=dict(at=int(self.at[h]),turn=t,fee=amount)
            if self.goal[h] and t in (self.assigned[h],self.assigned[h]+1) and L.A_BUY<=a<L.A_SELL:
                pos=a-L.A_BUY
                item=obs["features"][slot,slice(*L.F["shop"])].reshape(-1,L.ITEM_F)[pos]
                if item[1]>0:
                    self.bought[h].add(int(self.base[obs["cards"][slot,L.C["shop"][0]+pos]]))
            self.at[h]+=1
        ended,info=super().advance(orig,env,live,moves,obs)
        for h,before in charges:
            after=policy.evidence.cash.wallet(env,h,self.origins[h])
            if after is None or before is None or after-before!=self.fees[h]["fee"]:
                raise ValueError("Could not reproduce the native gold debit")
        return ended,info


def play(field,cat,warm,head,model,role,key,index,base,s):
    ctl=Controller(warm,head,model,role,key,index,base)
    with exam.assess.pay.track_deployments(cat) as units,exam.assess.assess.count_native_caps() as caps:
        with patch.object(c,"observation",partial(ctl.bind,c.observation)),patch.object(c,"step",partial(ctl.advance,c.step)):
            gs,cost,_=policy.base.play(policy.order.study.engine,field,ctl,key,32,False,s)
    for h,g in enumerate(gs):
        if len(g["actions"])!=ctl.at[h]:raise ValueError("Incomplete accepted-action history")
        g.update(goal=ctl.goal[h],scheduled_turn=ctl.assigned[h],endpoint=ctl.endpoint[h],bought=sorted(ctl.bought[h]),
            paid_transaction=ctl.fees[h],prefix_hash=ctl.hashes[h].hexdigest(),overridden=int(ctl.changed[h]),
            next_turn_overrides=int(ctl.changed_next[h]),window_decisions=int(ctl.choices[h]),
            acquisitions=list(units[h].values()),cap_closes=caps[h])
    return gs,cost


def prefix(row):
    goal=row["goal"]
    return (row["native_seed"],row["scheduled_turn"],goal,row["prefix_hash"],
            row["actions"][:goal["at"]] if goal else row["actions"])


def interval(x):
    rng=np.random.default_rng(740299)
    b=np.concatenate([x[rng.integers(len(x),size=(200,len(x)))].mean(1) for _ in range(75)])
    return dict(mean=float(x.mean()),ci=np.quantile(b,[1/120,119/120]).tolist())


def run():
    if (OUT/"results.json").exists():return
    locked=train.mix.read(train.OUT/"locked.json")
    expected={f"{s}/{name}":train.mix.read(train.OUT/str(s)/name/f"epoch-{train.EPOCHS:02}.json")["checkpoint"]
              for s in source.SEEDS for name in train.ROLES}
    if expected!=locked:raise ValueError("Incomplete option checkpoint lock")
    train.store.freeze(OUT/"inputs.json",dict(weights=locked,design=train.r.train.sha(train.OUT/"learning-protocol.json"),
                                              keys=KEYS,role_order=ROLES))
    field,cat,_,_=policy.order.study.inputs()
    base=source.catalog()
    absolute,paired,checks={}, {}, {}
    contrasts={k:[] for k in ROLES[:-1]}
    ranks={k:[] for k in ROLES[:-1]}
    roots=None
    for s in source.SEEDS:
        clone,head=mid.actors(cat,s)
        panels={}
        for role in ROLES:
            opt=None
            if role in train.ROLES:
                ref=locked[f"{s}/{role}"];p=Path(ref["path"]);fit.offline.checked(p,ref["sha256"])
                st=torch.load(p,map_location="cpu",weights_only=True)
                if (st["seed"],st["role"],st["epoch"],st["design"])!=(s,role,train.EPOCHS,train.r.train.sha(train.OUT/"learning-protocol.json")):
                    raise ValueError("Wrong learned option")
                opt=train.Option().eval();opt.load_state_dict(st["model"])
            blocks=panels[role]=[]
            for i,key in enumerate(KEYS):
                if policy.base.paused():return
                dst=OUT/str(s)/role/f"block-{i:03}.json"
                if not dst.exists():
                    gs,cost=play(field,cat,clone,head,opt,role,key,i,base,s)
                    path=train.RUN/"development"/str(s)/role/f"block-{i:03}.json.gz"
                    sha=c.gzip_write(path,gs)
                    train.store.freeze(dst,dict(cost=cost,file=dict(path=str(path),sha256=sha)))
                ref=train.mix.read(dst)["file"]
                blocks.append(source.archive(Path(ref["path"]),ref["sha256"]))
            gs=sum(blocks,[])
            ids=[g["native_seed"] for g in gs]
            if len(ids)!=1024 or len(set(ids))!=1024 or (roots is not None and ids!=roots):raise ValueError("Native roots not paired")
            roots=ids
            if role!="natural" and list(map(prefix,gs))!=list(map(prefix,sum(panels["natural"],[]))):
                raise ValueError("Assigned goals or pre-goal actions differed")
            stats=exam.assess.summarize(blocks)
            stats.update(assigned=sum(g["goal"] is not None for g in gs),
                assigned_after_paid=sum(bool(g["goal"] and g["goal"]["paid_before"]) for g in gs),
                completed=sum(bool(g["endpoint"] and g["endpoint"]["achieved"]) for g in gs),
                assigned_missing_endpoint=sum(bool(g["goal"] and not g["endpoint"]) for g in gs),
                wallet_paid=sum(bool(g["paid_transaction"]) for g in gs),rewritten=sum(g["overridden"]>0 for g in gs),
                next_round_rewritten=sum(g["next_turn_overrides"]>0 for g in gs))
            absolute[f"{s}/{role}"]=stats
        policy.base.source_parity(panels)
        g=sum(panels["requested"],[])
        def outcomes(rows):
            return np.array([bool(v["endpoint"] and v["endpoint"]["achieved"]) for v in rows],float)
        for name in contrasts:
            control=sum(panels[name],[])
            x=outcomes(g)-outcomes(control)
            d=np.array([b["placement"]-a["placement"] for a,b in zip(g,control,strict=True)])
            contrasts[name].append(x);ranks[name].append(d)
            paired[f"{s}/{name}"]=dict(completion=interval(x),rank=interval(d))
        now=absolute[f"{s}/requested"]
        checks[s]=bool(now["assigned"]>=128 and now["completed"]>=20 and
            all(contrasts[k][-1].mean()>0 for k in ("natural","unrelated")) and ranks["natural"][-1].mean()>=-.20)
    equal={k:dict(completion=interval(np.mean(v,axis=0)),rank=interval(np.mean(ranks[k],axis=0))) for k,v in contrasts.items()}
    passes=all(checks.values()) and all(equal[k]["completion"]["mean"]>=.035 and equal[k]["completion"]["ci"][0]>0
            for k in ("natural","unrelated")) and equal["simple"]["completion"]["ci"][0]>=-.04
    train.store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,seed_checks=checks,
        skill_qualifies=bool(passes),validation_sources=0,sealed_sources=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("run",))
    p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with train.mix.research.run_lock(OUT),policy.base.p.replay.recover.deferred_opponent_discover(),policy.order.native_support():
        train.protocol()
        run()
