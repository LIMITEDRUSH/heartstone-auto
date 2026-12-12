"""Learn when to finance a newly available higher-tier minion with an actual one-gold sale."""
import argparse
import hashlib
from functools import partial
from pathlib import Path
from unittest.mock import patch

import measure_sale_financing37 as history
import train_postpayment_ppo37 as policy

OUT=history.OUT
RUN=policy.RUN.parent/OUT.name
mid,fit,exam,base,store,r,c,mix=policy.mid,policy.fit,policy.exam,policy.base,policy.store,policy.r,policy.c,policy.mix
L,np,torch=policy.L,policy.np,policy.torch
ARMS=("keep","sale","trade")
KEYS=tuple(1519735037+64*i for i in range(128))
SEEDS=(19001,29003)


def protocol():
    if not mix.read(OUT/"coverage.json")["entry"]:raise ValueError("Insufficient sale unlock coverage")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),support=r.train.sha(OUT/"coverage.json"),
        assessor=r.train.sha(Path(__file__).with_name("assess_sale_financing37.py")),
        engine=policy.order.study.repair.NEW,bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        menu=mix.read(fit.OUT/"locked.json"),clones={s:mix.read(fit.offline.receipt(s,"bc",fit.offline.ACTOR))["checkpoint"] for s in SEEDS},
        keys=KEYS,fit_blocks=96,held_blocks=32,fixture_blocks=2,
        design="Normal full native openings, 185-source bank, both seed-specific frozen fixed-batch menu actors. "
        "At most one intervention per opening. T5..12 after the incumbent's first elective gold upgrade (verify "
        "actual wallet), first ordinary menu with END, >=2 legal sales, no hand page and spare hand capacity. "
        "Target must be a visible native unbuyable minion exactly one gold short, unique printed base within shop, "
        "absent on visible own board/hand, with printed tier above pre-investment tier. No use of hidden opponents, "
        "future rolls, root ID, later legality or rank to choose this pivot. No replenishment of missing roots.",
        routes="Keep original; or sell the originally highest-scored legal board sale (parent breaks all ties) "
        "and immediately return control; or make the SAME sale then, only at the very next owned decision if "
        "same turn, exactly +1 observed gold and the original unique shop card in same slot at same price is now legal, "
        "buy the highest parent-scored such option. At the next owned decision, if the exact printed type is unique "
        "in the visible hand on the same turn, choose a native legal PLAY from that slot by original position scores. "
        "Otherwise return control. No further loop. Verify native shop-to-hand-to-board EID, exact coin spending and "
        "sales using engine state only as an observer. Unobservable, different-instance and partial routes retained.",
        learning="For each seed, first 3072 cold openings with all three routes separately; fit raw matched "
        "keep_rank-trade_rank+2.1*(trade_first-keep_first) at every reached pivot with ridge penalty 40, intercept "
        "4. Own pre-sale public scalars and original legal action scores only. Exercise trade when predicted utility "
        "gain >.10, else keep. Fit-best fixed alternative is always trade or always keep using all fitting openings' "
        "mean utility; ties keep. Lock both fitted heads before collecting any of the last 1024 fresh openings per seed. "
        "Single immutable branch choice at the pivot permits exact scoring from held common-prefix arms.",
        engineering="First two known matched 32-opening training blocks per seed. Keep must exactly reproduce parent; "
        "all arms share genuine prefix, exact initial gold payment, original advertised offers and sale choice. "
        "Need >=4 distinct triggers and >=2 exact purchased+fielded trades per seed across both blocks to collect "
        "the full panel. Otherwise close as insufficient engineering support.",
        test="All scheduled openings including no trigger and failed routes. Per seed require positive raw rank gain "
        "over natural and fit-best fixed, >=32 selected trades, >=16 exact fieldings in those trades, no fewer firsts "
        "than natural, top4/eighth protections 2pp vs natural. Equal-seed raw gains >=.08 vs natural and >=.04 vs "
        "fit-best fixed, lower 97.5% paired opening bootstrap >0 in both. Also report sale-only vs natural and "
        "trade vs same sale, selected and all, as attribution without extra rollouts. No threshold revision, no "
        "qualification by card frequency or minion stats. Only a pass merits a fresh free-play check vs both original "
        "6M parents. No sealed sources and no 40-source data here."))


class Financer(policy.evidence.Suffix):
    def __init__(self,warm,head,arm,s,key,catalog):
        super().__init__(policy.FixedHead(warm),policy.FixedHead(head),s,key,-1,None,{})
        self.arm=arm
        self.canonical,self.tiers=catalog
        self.oldtier=[None]*32
        self.pivots=[None]*32
        self.executed=[{} for _ in range(32)]
        self.hashes=[hashlib.sha256() for _ in range(32)]

    def bind(self,orig,env,seats,live):
        if not self.origins:
            self.origins={h:c.orjson.loads(env.save(h))["game"]["seed"] for h in range(32)}
        return super().bind(orig,env,seats,live)

    def pivot(self,f,ids,mask,z,turn,h):
        if not 5<=turn<=12 or not f[L.F["pending"][0]] or not mask[L.A_END] or mask[L.A_MOVE]:return None
        sells=np.flatnonzero(mask[L.A_SELL:L.A_ACTIVATE])+L.A_SELL
        board,hand,shop=(history.slots(ids[None],name)[0] for name in ("board","hand","shop"))
        if len(sells)<2 or np.count_nonzero(hand)>=10:return None
        gold=round(10*float(f[7]))
        items=f[slice(*L.F["shop"])].reshape(-1,L.ITEM_F)
        prices=np.rint(5*items[:,2]).astype(int)
        candidates=np.flatnonzero((items[:,1]>0)&(prices>0)&(prices==gold+1)&
            (self.tiers[shop]>self.oldtier[h])&~mask[L.A_BUY:L.A_SELL])
        owned=set(self.canonical[board])|set(self.canonical[hand]);offers=self.canonical[shop]
        eligible=[int(i) for i in candidates if offers[i] not in owned and np.count_nonzero(offers==offers[i])==1]
        if not eligible:return None
        sale=int(sells[np.argmax(z[sells])]);slot=sale-L.A_SELL
        body=f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
        score=body[:,1]+body[:,2]
        target=items[eligible]
        features=[1.,turn/10,f[10],f[5],f[6],gold/5,np.count_nonzero(board)/7,np.count_nonzero(hand)/10,
            np.arcsinh(score.sum()),np.arcsinh(score[slot]),score[slot]/max(.1,float(score.sum())),
            self.tiers[board[slot]]/6,max(self.tiers[shop[eligible]])/6,len(eligible)/4,
            np.arcsinh((target[:,10]+target[:,11]).max()),min(10.,float(z.max()-z[sale]))/5,
            float(np.argmax(z)==L.A_END),float(L.A_SELL<=np.argmax(z)<L.A_ACTIVATE)]
        return dict(at=int(self.at[h]),turn=turn,gold=gold,sale=sale,old_tier=self.oldtier[h],
                    printed={str(i):int(shop[i]) for i in eligible},x=list(map(float,features)))

    def forward(self,f,ids,mask,hero):
        scores=exam.MenuPolicy.forward(self,f,ids,mask,hero)
        actions=scores.argmax(1).numpy().copy()
        for j,slot in enumerate(self.slots):
            h=slot//8
            ff,ci,legal,z=f[j].numpy(),ids[j].numpy(),mask[j].numpy(),scores[j].numpy()
            turn=round(float(ff[0])*20)
            if self.pivots[h] is None:
                self.hashes[h].update(fit.signature(ff,ci,np.packbits(legal),hero[j].numpy()))
                if self.oldtier[h] is not None:
                    self.pivots[h]=self.pivot(ff,ci,legal,z,turn,h)
            p=self.pivots[h];trace=self.executed[h]
            if not p or self.arm=="keep" or turn!=p["turn"]:continue
            offset=int(self.at[h])-p["at"]
            if offset==0:
                actions[j]=p["sale"]
            elif self.arm=="trade" and offset==1:
                shop=history.slots(ci[None],"shop")[0]
                items=ff[slice(*L.F["shop"])].reshape(-1,L.ITEM_F)
                options=[L.A_BUY+int(k) for k,v in p["printed"].items() if shop[int(k)]==v and
                    round(5*float(items[int(k),2]))==p["gold"]+1 and legal[L.A_BUY+int(k)]]
                if ff[L.F["pending"][0]] and round(10*float(ff[7]))==p["gold"]+1 and options:
                    actions[j]=options[np.argmax(z[options])]
                    trace["buy_slot"]=int(actions[j])-L.A_BUY
            elif self.arm=="trade" and offset==2 and "buy_slot" in trace and ff[L.F["pending"][0]]:
                card=p["printed"][str(trace["buy_slot"])]
                hand=history.slots(ci[None],"hand")[0]
                matches=np.flatnonzero(hand==card)
                if len(matches)==1:
                    start=L.A_PLAY+int(matches[0])*L.N_POS
                    options=np.flatnonzero(legal[start:start+L.N_POS])+start
                    if len(options):
                        actions[j]=options[np.argmax(z[options])]
                        trace["play_action"]=int(actions[j])
        self.proposed=actions.copy()
        return torch.zeros_like(scores).scatter_(1,torch.from_numpy(actions[:,None]),1.)

    def owner(self,env,h):
        game=c.orjson.loads(env.save(h))["game"]
        return game["players"][0] if game["seed"]==self.origins[h] else None

    def advance(self,orig,env,live,moves,obs):
        after=[]
        for slot in self.own:
            h=slot//8
            f=obs["features"][slot]
            a=int(moves[slot])
            if self.fees[h] is None and a==L.A_UPGRADE and f[11]>0 and obs["action_mask"][slot].sum()>1:
                self.oldtier[h]=round(float(f[10])*6)
            p=self.pivots[h]; trace=self.executed[h]
            if not p or self.arm=="keep":continue
            offset=int(self.at[h])-p["at"]
            if offset==0:
                if a!=p["sale"]:raise ValueError("Selected sale not actually executed")
                own=self.owner(env,h)
                trace.update(sold_eid=own["board"][a-L.A_SELL]["eid"],
                    offered_eids={k:own["shop"][int(k)]["item"]["Minion"]["eid"] for k in p["printed"]})
            elif offset==1 and "buy_slot" in trace:
                pos=trace["buy_slot"]
                if a!=L.A_BUY+pos:raise ValueError("Linked purchase not submitted")
                own=self.owner(env,h);unit=own["shop"][pos]["item"]["Minion"]
                trace.update(bought_eid=unit["eid"],same_offer=unit["eid"]==trace["offered_eids"][str(pos)])
                after.append((h,"debit",own["stats"]["gold_spent_total"]))
            elif offset==2 and "play_action" in trace:
                if a!=trace["play_action"]:raise ValueError("Linked deployment not submitted")
                own=self.owner(env,h);pos=(a-L.A_PLAY)//L.N_POS
                u=own["hand"][own.get("hand_page",0)*L.N_HAND+pos]["item"]["Minion"]
                trace["same_hand_instance"]=u["eid"]==trace["bought_eid"]
                after.append((h,"board",u["eid"]))
        done,info=super().advance(orig,env,live,moves,obs)
        for h,kind,value in after:
            own=self.owner(env,h);trace=self.executed[h]
            if kind=="debit":
                trace["actual_debit"]=own["stats"]["gold_spent_total"]-value if own is not None else None
            else:
                trace["directly_fielded"]=any(u["eid"]==value for u in own["board"]) if own is not None else None
        return done,info


def play(field,cat,models,enum,arm,s,key):
    ctl=Financer(*models,arm,s,key,enum)
    with exam.assess.pay.track_deployments(cat) as units,exam.assess.assess.count_native_caps() as caps:
        with patch.object(c,"observation",partial(ctl.bind,c.observation)),patch.object(c,"step",partial(ctl.advance,c.step)):
            rows,cost,_=base.play(policy.order.study.engine,field,ctl,key,32,False,s)
    for h,g in enumerate(rows):
        if len(g["actions"])!=ctl.at[h]:raise ValueError("Incomplete native source")
        p,tx=ctl.pivots[h],ctl.executed[h]
        verified=bool(p and tx.get("same_offer") and tx.get("same_hand_instance") and
                      tx.get("actual_debit")==p["gold"]+1 and tx.get("directly_fielded"))
        g.update(pivot=p,tx=tx,completed_trade=verified,fee=ctl.fees[h],prefix_hash=ctl.hashes[h].hexdigest(),
                 acquisitions=list(units[h].values()),cap_closes=caps[h])
    return rows,cost


def batch(field,cat,weights,enum,s,i,key,fixture):
    dest=OUT/str(s)/(f"fixture-{i:03}.json" if fixture else f"block-{i:03}.json")
    if dest.exists():return
    arms,costs={},{}
    for name in ARMS:
        arms[name],costs[name]=play(field,cat,weights,enum,name,s,key)
    base.source_parity({k:[v] for k,v in arms.items()})
    for a,b,d in zip(*arms.values(),strict=True):
        for g in (b,d):
            p=a["pivot"];end=p["at"] if p else len(a["actions"])
            if g["pivot"]!=p or g["fee"]!=a["fee"] or g["prefix_hash"]!=a["prefix_hash"] or g["actions"][:end]!=a["actions"][:end]:
                raise ValueError("Nonidentical pre-sale native history")
            if not p and (g["actions"]!=a["actions"] or g["placement"]!=a["placement"]):raise ValueError("Untriggered game changed")
        if a["pivot"] and (b["tx"]["sold_eid"]!=d["tx"]["sold_eid"] or b["tx"]["offered_eids"]!=d["tx"]["offered_eids"]):
            raise ValueError("Different sale or targeted market in the two interventions")
    if fixture:
        direct,costs["unmodified"]=exam.play(field,cat,*(policy.FixedHead(x) for x in weights),key,s)
        for a,b in zip(arms["keep"],direct,strict=True):
            if any(a[k]!=b[k] for k in ("actions","placement","sources","upgrades","acquisitions","cap_closes")):
                raise ValueError("Unmodified ordinary trajectory did not reproduce")
    path=RUN/str(s)/dest.with_suffix(".json.gz").name
    sha=c.gzip_write(path,arms)
    store.freeze(dest,dict(key=key,file=dict(path=str(path),sha256=sha),costs=costs,
        reached=sum(bool(g["pivot"]) for g in arms["keep"]),fielded=sum(g["completed_trade"] for g in arms["trade"])))


def run():
    import assess_sale_financing37 as assess
    field,cat,_,_=policy.order.study.inputs()
    canonical=history.catalog()
    tiers=np.zeros(len(canonical),int)
    for cid,x in cat.cards.items():tiers[cid]=x["tier"] or 0
    enum=(canonical,tiers);weights={s:mid.actors(cat,s) for s in SEEDS}
    for s in SEEDS:
        for i,key in enumerate(mid.prior.KEYS[:2]):
            if base.paused():return
            batch(field,cat,weights[s],enum,s,i,key,True)
    check={}
    for s in SEEDS:
        xs=[mix.read(OUT/str(s)/f"fixture-{i:03}.json") for i in range(2)]
        check[s]=dict(reached=sum(x["reached"] for x in xs),fielded=sum(x["fielded"] for x in xs))
    ok=all(v["reached"]>=4 and v["fielded"]>=2 for v in check.values())
    store.freeze(OUT/"engineering.json",dict(by_seed=check,eligible=ok))
    if not ok:return
    for i,key in enumerate(KEYS):
        if base.paused():return
        if i==96:assess.fit()
        for s in SEEDS:
            if base.paused():return
            batch(field,cat,weights[s],enum,s,i,key,False)
    assess.score()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","run"))
    args=p.parse_args()
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),policy.order.native_support():
        protocol()
        if args.mode=="run":run()
