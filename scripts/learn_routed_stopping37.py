"""Learn whether to take or defer an actually proposed positive-price upgrade at two successive offers."""
import argparse
from pathlib import Path
from unittest.mock import patch

import test_routed_payment37 as payment

market,base,r,c,store,mix,L,torch,np = payment.market,payment.base,payment.r,payment.c,payment.store,payment.mix,payment.L,payment.torch,payment.np
OUT,RUN=market.OUT.parent/"routed-stopping-v1",market.RUN.parent/"routed-stopping-v1"
KEYS=tuple(1779735037+i*64 for i in range(192))
FIT=128
NAMES=("turn","tier","fee","reserve","gold","health","armor","board_count","hand_count","board_body",
       "weakest_body","best_offered_body","buy_after_pay","best_alternative_buy","best_alternative_end","fee_margin")


def register():
    finding=mix.read(payment.OUT/"results.json")
    if not finding["gates"]["advance"] or finding["gates"]["delay"]: raise ValueError("The proposed stopping question is unsupported")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),assessor=r.train.sha(Path(__file__).with_name("score_routed_stopping37.py")),
        prior=r.train.sha(payment.OUT/"results.json"),projection=r.train.sha(Path(payment.__file__)),
        operators=r.train.sha(market.OUT/"transfer/protocol.json"),native=market.order.study.repair.NEW,
        bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),keys=KEYS,seeds=market.SEEDS,names=NAMES,
        finding="The qualified controller's actual funded purchase is much better than a forced early competing upgrade in both seeds. Conversely, delaying its genuine first payment by one recruit did not worsen mean rank on average. This asks whether permission to invest is valuable at identifiable real offers and whether another natural offer can compensate for waiting. No new trigger to pay is introduced. Earlier timing tables compared weaker continuers, first purchases, fixed calendar turns or a single defer, without honestly fitted values of a later discretionary payment.",
        data="Per seed 4096 new fitting and 2048 new held full-rule normal 185-bank openings, same schedule across seeds. Every opening represented by three native endpoints: accept the investor's first true fee naturally, defer one genuinely proposed payment turn, or defer two successive genuinely proposed payment turns. A deferral uses the composed actor's legal nonpayment and suppresses positive-price upgrades only for that recruit. Return full freedom next recruit. If the next fee never arises, later depths exactly reproduce the previous outcome. A free upgrade or passive event never triggers a decision. Match every accepted action and complete public signature before each added intervention. Previous fee skipped does not automatically promise a subsequent upgrade. Wallet and EID observers enter evidence only.",
        learning="At each genuine payment proposal the deployment rule sees only current legal public features. Fit late node on even fitting blocks, and early node on disjoint odd fitting blocks. Later model compares delaying again vs accepting at second offer. Early model compares accepting at first offer vs deferring and letting fixed late model act if a next offer arises. Matched terminal utility U=4.5-rank+2.1*first. Standardize features on fitted stage only, scale floor .1, clip +/-4; ridge penalty .08*n except intercept penalty 1. Defer only for predicted gain >.05; otherwise keep original fee. No tuned cutoffs. Retain all fixed-depth returns, fit-best fixed depth by all fitting roots' average U, ties choose shorter. Need at least 64 late and 128 early fitted offers in each seed, otherwise stop as unsupported before held. Lock both fitted pipelines and best constants before any held block. No per-action optimality labels.",
        test="Two fixed primary contrasts vs incumbent and fit-best fixed waiting depth. Per seed require positive gains on all normal openings vs both, >=32 learned first-offer waits, >=32 explicit learned acceptances with eligible alternatives, >=32 actual paid and >=16 timely higher-tier same-EID fieldings, no fewer firsts and top4/eighth point guards within 2pp vs incumbent. Equal-seed improvement >=.05 placement vs incumbent, >=.03 vs fit-best constant and lower paired 98.33% bound >0 for each. Third joint contrast is benefit of retained discretionary payments vs deferring those accepted offers one more time under the trained downstream rule. Require positive eligible per-seed mean and positive joint all-opening lower bound (zero for no explicit acceptance). Always distinguish first-offer waits, later acceptances, forced experimental arms and natural payment after the two-offer horizon. Immutable prefix policy allows exact value from held arms; an actual free-running rollout on new normal origins and independent comparison would follow a pass. No sealed use."))


def features(f,mask,core,other):
    def zone(name,width): return f[slice(*L.F[name])].reshape(-1,width)
    board,hand,shop=zone("board",L.MINION_F),zone("hand",L.ITEM_F),zone("shop",L.ITEM_F)
    owned=board[board[:,0]>0]
    body=10*(owned[:,1]+owned[:,2])
    allowed=mask[L.A_BUY:L.A_SELL].numpy() & (shop[:,1].numpy()>0)
    offered=shop[allowed]
    reserve=float(f[7]-f[11])
    return [round(float(f[0])*20)/10,float(f[10]),float(f[11]),reserve,float(f[7]),float(f[5]),float(f[6]),
        len(owned)/7,float((hand[:,0]>0).sum())/10,float(np.log1p(float(body.sum()))/5),
        float(np.log1p(float(body.min()))/4) if len(owned) else 0.,
        float(np.log1p(10*float((offered[:,10]+offered[:,11]).max()))/4) if len(offered) else 0.,
        float(bool(len(offered) and (5*offered[:,2]<=10*reserve+.001).any())),
        float(L.A_BUY<=other<L.A_SELL),float(other==L.A_END),
        float((core[L.A_UPGRADE]-core.masked_fill(~mask|(torch.arange(L.N_ACTIONS)==L.A_UPGRADE),-torch.inf).max()).clamp(-10,10))]


class Nodes(payment.Intervention):
    def __init__(self,*args):
        super().__init__(*args)
        self.trace=[{} for _ in range(32)]
        self.node=[None]*32

    def forward(self,f,ids,mask,hero):
        out=super().forward(f,ids,mask,hero)
        alt_scores=self.invest_scores.log_softmax(1)
        options=alt_scores.clone()
        options[:,L.A_UPGRADE]=-torch.inf
        others=options.argmax(1).tolist()
        trader=None
        for j,slot in enumerate(self.slots):
            h=slot//8
            a=int(self.proposed[j])
            at=int(self.at[h])
            sig=market.fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
            alt=None
            if a==L.A_UPGRADE and f[j,11]>0:
                alt=others[j]
                if alt in market.MARKET and not self.previous[j] and mask[j,L.A_END] and not mask[j,L.A_CHOOSE:L.A_PLAY].any():
                    if trader is None: trader=self.trader(f,ids,mask,hero).log_softmax(1)
                    ranked=trader[j,list(market.MARKET)].masked_fill(~mask[j,list(market.MARKET)],-torch.inf)
                    alt=market.MARKET[int(ranked.argmax())]
                if self.node[h] is None:
                    self.node[h]=dict(at=at,turn=self.turns[h],fee=round(10*float(f[j,11])),alt=alt,
                                      features=features(f[j],mask[j],alt_scores[j],alt))
            self.trace[h][at]=(sig,a,alt)
        return out


def batch(field,cat,actors,donor,s,key):
    previous=None
    arms,cost={},{}
    for depth in range(3):
        made=[]
        def controller(*args):
            agent=Nodes(*args)
            made.append(agent)
            return agent
        with patch.object(payment,"Intervention",controller):
            rows,used=payment.play(field,cat,actors,donor,s,key,"delay" if depth else "natural",previous)
        ctl=made[0]
        for h,g in enumerate(rows):
            node=ctl.node[h]
            fee=g["first_fee"]
            if bool(node)!=bool(fee) or (fee and (node["at"]!=fee["at"] or node["fee"]!=fee["gold_debited"])):
                raise ValueError("Strategic stopping node is not the actual first wallet debit")
            g["node"]=node
            if depth:
                prev=previous[h]
                if prev["native_seed"]!=g["native_seed"]: raise ValueError("Mismatched opening")
                pivot=prev["node"]
                if pivot:
                    at=pivot["at"]
                    if (not g["edits"] or g["edits"][0]["at"]!=at or prev["actions"][:at]!=g["actions"][:at]
                        or g["actions"][at]!=pivot["alt"] or (fee and fee["turn"]<=pivot["turn"])):
                        raise ValueError("Recursive delay moved outside its current real offer")
                elif g["edits"] or prev["actions"]!=g["actions"] or prev["placement"]!=g["placement"]:
                    raise ValueError("Added an action on an opening without a fee")
            g["pivots"]={"delay":node}
            g["menus"]=ctl.trace[h]
        if previous is not None:
            for g in previous: del g["menus"]
        arms[str(depth)]=rows
        cost[str(depth)]=used
        previous=rows
    for g in previous: del g["menus"]
    base.source_parity({k:[v] for k,v in arms.items()})
    return arms,cost


def engineering(field,cat,actors,donor,s):
    dest=OUT/str(s)/"engineering.json"
    if dest.exists(): return
    key=payment.KEYS[0]
    source=mix.read(payment.OUT/str(s)/f"{key}.json")
    gold=market.archive(Path(source["path"]),source["sha256"])
    arms,cost=batch(field,cat,actors,donor,s,key)
    for old,new in (("natural","0"),("delay","1")):
        for a,b in zip(gold[old],arms[new],strict=True):
            if any(a[k]!=b[k] for k in ("actions","sources","native_seed","placement","first_fee","acquisitions")):
                raise ValueError("Stopping engineering failed on previously verified first two depths")
    store.freeze(dest,dict(parent_archive=source["sha256"],matched=64,opportunities=[sum(bool(g["node"]) for g in v) for v in arms.values()],cost=cost))


def run(mode):
    import score_routed_stopping37 as scorer
    field,cat,_,_=market.order.study.inputs()
    actors={s:market.mid.actors(cat,s) for s in market.SEEDS}
    donors={s:market.order.study.restore(cat,"ordinary",s,1536)[0].eval() for s in market.SEEDS}
    for s in market.SEEDS: engineering(field,cat,actors[s],donors[s],s)
    if mode=="engineering" or (OUT/"results.json").exists() or (OUT/"insufficient.json").exists(): return
    for i,key in enumerate(KEYS):
        if base.paused(): return
        if i==FIT and not scorer.fit_models(): return
        for s in market.SEEDS:
            if base.paused(): return
            dest=OUT/str(s)/f"block-{i:03}.json"
            if dest.exists(): continue
            arms,cost=batch(field,cat,actors[s],donors[s],s,key)
            path=RUN/str(s)/f"block-{i:03}.json.gz"
            sha=c.gzip_write(path,arms)
            store.freeze(dest,dict(path=str(path),sha256=sha,key=key,cost=cost,
                first_fees=[sum(bool(g["node"]) for g in rows) for rows in arms.values()]))
            print(s,i,flush=True)
    scorer.evaluate()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","run"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        register()
        if mode!="register": run(mode)
