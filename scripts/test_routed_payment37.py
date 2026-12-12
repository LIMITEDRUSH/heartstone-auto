"""Measure paying versus waiting at actual decisions of the qualified normal-market operator."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import check_normal_market_operator37 as market

L,torch,np,fit,base,c,r,mix,store = market.L,market.torch,market.np,market.fit,market.base,market.c,market.r,market.mix,market.store
OUT,RUN = market.OUT/"investment",market.RUN/"investment"
KEYS = tuple(1739735037+64*i for i in range(32))
ROLES = ("natural","delay","advance")


def protocol():
    if not mix.read(market.OUT/"results.json")["qualifies"]: raise ValueError("Unqualified economic operator")
    store.freeze(OUT/"protocol.json",dict(code="0e0becb4243594ae2059b3be1faff10f7ce8933a95bc90fd40ea67c0df89919b",operator=r.train.sha(Path(market.__file__)),
        weights=r.train.sha(market.OUT/"protocol.json"),entrance=r.train.sha(market.OUT/"results.json"),keys=KEYS,
        roles=ROLES,seeds=market.SEEDS,engine=market.order.study.repair.NEW,bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        motive="The new investor-trader attained positive rank in its placement comparison, but timing could still be incidental. Revisit the original natural payment-versus-delay and competing purchase-versus-advance questions with a materially stronger whole-game operator. Earlier action frequencies and a two-round continuation with weaker trading cannot answer these questions for this controller.",
        interventions="1024 new full-rule normal openings for each seed, all three arms, shared across seeds. On the natural recorded policy's first positive-priced elective payment, delay through end of that recruit only. At each suppressed payment, rank all native non-upgrade choices by the original menu actor. Apply its ordinary first-visit market delegation to the 1536 trader if the alternative is a market action. Otherwise keep the best native nonpayment. After that turn act freely. Advance replaces the first pre-payment T2..9 at tier one where the composite actually buys a positive-price minion and paying plus buying is unaffordable with an immediately legal gold upgrade. All subsequent actions free, identical trained operator. No other changes, no intervention if the specific opportunity never occurs. Natural verified actual game/turn wallet first debit. Post-investment use assessed from real bought/fielded EIDs in all outcomes.",
        prefixes="Before divergence, counterfactuals replay the actual reference action at the identical complete public input, native mask and accepted action history, as a common-prefix experiment. At a natural payment record the exact nonpayment return of the composed menu/trader algorithm. Preserve last-bit differences between a batched recomputation and that recorded action in the counts. After divergence the counterfactual acts only on its own state and owns its actual history. Reference prefixes are experimental matching infrastructure, never an input at deployment.",
        interpretation="Report all normal openings and the natural reached subgroup for each branch. Use control-placement minus natural-placement, positive supporting the actual choice. Require >=64 independently paying and >=64 competing-purchase games per seed; positive point gain on each eligible subset in each seed, and lower joint 97.5% opening-paired bound above zero separately for both contrasts. Bootstrap the equal-seed mean inside shared origins, 20000 draws. No individually optimal action claim or learned labels. Mixed/negative outcome locates an unresolved state regime. No current selection, PPO changes or sealed exposure."))


    store.freeze(OUT/"execution.json",dict(code=r.train.sha(Path(__file__)),protocol=r.train.sha(OUT/"protocol.json"),
        repair="First 19001 fixture failed at the first delay lookup with KeyError(0), before a paired fixture completed. The turn-local policy memory had the same attribute name as the experimental trajectory log and was cleared at turn transitions. Preserve the policy's original memory and store experimental prefix signatures separately. Replay both full known 32-opening fixtures and verify actual actions and results against the locked candidate. No development opening submitted or threshold changed."))


class Intervention(market.MarketPolicy):
    def __init__(self,actors,trader,s,key,arm,reference):
        super().__init__(actors,trader,"early1536",s,key,None)
        self.arm,self.ref = arm,reference
        self.matched_menus = [{} for _ in range(32)]
        self.pivots = [dict(delay=None,advance=None) for _ in range(32)]
        self.edits = [[] for _ in range(32)]
        self.alignments = [0]*32

    def forward(self,f,ids,mask,hero):
        out = super().forward(f,ids,mask,hero)
        core = self.invest_scores.log_softmax(1)
        no_cash = core.clone()
        no_cash[:,L.A_UPGRADE] = -torch.inf
        fallback = no_cash.argmax(1).numpy()
        shops = f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
        donor_scores = None
        for j,slot in enumerate(self.slots):
            h = slot//8
            turn,at = self.turns[h],int(self.at[h])
            local = int(self.proposed[j])
            fee,gold,tier = round(float(f[j,11])*10),round(float(f[j,7])*10),round(float(f[j,10])*6)
            can_pay = bool(mask[j,L.A_UPGRADE]) and fee>0
            need_common = self.arm=="natural" or not self.edits[h]
            if need_common:
                sig = fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
            alternative = int(fallback[j])
            if (can_pay and local==L.A_UPGRADE and (self.arm=="natural" or self.edits[h])
                and alternative in market.MARKET and not self.previous[j] and mask[j,L.A_END] and not mask[j,L.A_CHOOSE:L.A_PLAY].any()):
                if donor_scores is None: donor_scores=self.trader(f,ids,mask,hero).log_softmax(1)
                offers=donor_scores[j,list(market.MARKET)].masked_fill(~mask[j,list(market.MARKET)],-torch.inf)
                alternative=market.MARKET[int(offers.argmax())]
            chosen = local
            if self.arm=="natural":
                self.matched_menus[h][at]=(sig,chosen,alternative if can_pay and chosen==L.A_UPGRADE else None)
                if self.fees[h] is None and can_pay:
                    event = dict(at=at,turn=turn,tier=tier,gold=gold,fee=fee,chosen=chosen)
                    if chosen==L.A_UPGRADE:
                        self.pivots[h]["delay"]=dict(event,other=alternative)
                    elif self.pivots[h]["advance"] is None and 2<=turn<=9 and tier==1 and L.A_BUY<=chosen<L.A_SELL:
                        item=shops[j,chosen-L.A_BUY]
                        price=round(5*float(item[2]))
                        if item[1]>0 and price>0 and fee+price>gold:
                            self.pivots[h]["advance"]=dict(event,price=price)
            else:
                event = self.ref[h]["pivots"][self.arm]
                if need_common:
                    expect,chosen,recorded = self.ref[h]["menus"][at]
                    if sig!=expect or not mask[j,chosen]: raise ValueError("Counterfactual prefix public mismatch")
                    self.alignments[h]+=chosen!=local
                    if chosen==L.A_UPGRADE and can_pay: alternative=recorded
                desired=chosen
                if event is not None and self.arm=="delay" and turn==event["turn"] and at>=event["at"] and can_pay and chosen==L.A_UPGRADE:
                    desired=alternative
                elif event is not None and self.arm=="advance" and at==event["at"]:
                    desired=L.A_UPGRADE
                if desired!=chosen:
                    if not mask[j,desired]: raise ValueError("Illegal investment treatment")
                    self.edits[h].append(dict(at=at,turn=turn,from_action=chosen,to=desired))
                chosen=desired
            self.proposed[j]=chosen
            out[j].zero_()
            out[j,chosen]=1.
        return out


def play(field,cat,actors,donor,s,key,role,reference):
    ctl = Intervention(actors,donor,s,key,role,reference)
    forward = market.exam.MenuPolicy.forward
    def capture(self,*args):
        self.invest_scores = forward(self,*args)
        return self.invest_scores
    with ExitStack() as stack:
        units=stack.enter_context(market.exam.assess.pay.track_deployments(cat))
        caps=stack.enter_context(market.exam.assess.assess.count_native_caps())
        stack.enter_context(patch.object(market.exam.MenuPolicy,"forward",capture))
        stack.enter_context(patch.object(c,"observation",partial(ctl.bind,c.observation)))
        stack.enter_context(patch.object(c,"step",partial(ctl.advance,c.step)))
        rows,cost,_=base.play(market.order.study.engine,field,ctl,key,32,False,s)
    for j,g in enumerate(rows):
        g.update(first_fee=ctl.fees[j],acquisitions=list(units[j].values()),cap_closes=caps[j],alignments=ctl.alignments[j],
                 pivots=ctl.pivots[j] if role=="natural" else reference[j]["pivots"],edits=ctl.edits[j])
        if role=="natural": g["menus"]=ctl.matched_menus[j]
    return rows,cost


def verify(arms):
    base.source_parity({k:[v] for k,v in arms.items()})
    for role in ROLES[1:]:
        for a,b in zip(arms["natural"],arms[role],strict=True):
            event=a["pivots"][role]
            charge=a["first_fee"]
            if bool(a["pivots"]["delay"])!=bool(charge) or (charge and charge["at"]!=a["pivots"]["delay"]["at"]):
                raise ValueError("Charge and natural payment opportunity differ")
            if a["native_seed"]!=b["native_seed"]: raise ValueError("Unmatched opening")
            if event is None:
                if b["edits"] or a["actions"]!=b["actions"] or a["placement"]!=b["placement"]: raise ValueError("Changed untreated game")
            else:
                at=event["at"]
                if (b["edits"][0]["at"]!=at or a["actions"][:at]!=b["actions"][:at] or a["actions"][at]!=event["chosen"]
                    or b["actions"][at]!=b["edits"][0]["to"] or b["actions"][at]==a["actions"][at]): raise ValueError("Wrong actual intervention")
                first=b["first_fee"]
                if role=="advance" and (not first or first["at"]!=at or first["gold_debited"]!=event["fee"]): raise ValueError("Failed immediate wallet debit")
                if role=="delay" and first and first["turn"]<=event["turn"]: raise ValueError("Did not defer verified first fee")


def measure(field,cat,actors,donor,s,key):
    arms,cost={},{}
    for role in ROLES:
        arms[role],cost[role]=play(field,cat,actors,donor,s,key,role,arms.get("natural"))
    verify(arms)
    for g in arms["natural"]: del g["menus"]
    return arms,cost


def interval(x):
    if not len(x): return dict(n=0,mean=None,ci=None)
    rng=np.random.default_rng(17455431)
    b=np.concatenate([x[rng.integers(len(x),size=(200,len(x)))].mean(1) for _ in range(100)])
    return dict(n=len(x),mean=float(x.mean()),ci=np.quantile(b,[.0125,.9875]).tolist())


def summarize():
    absolute,paired,gates,terms={},{},{},{k:[] for k in ROLES[1:]}
    identities=None
    total=Counter()
    for s in market.SEEDS:
        panels={role:[] for role in ROLES}
        for key in KEYS:
            ix=mix.read(OUT/str(s)/f"{key}.json")
            arms=market.archive(Path(ix["path"]),ix["sha256"])
            verify(arms)
            for role in ROLES:
                panels[role].append(arms[role])
                total.update(ix["cost"][role])
        rows={k:sum(v,[]) for k,v in panels.items()}
        ids=[g["native_seed"] for g in rows["natural"]]
        if len(set(ids))!=1024 or (identities is not None and ids!=identities): raise ValueError("Unpaired seed cohort")
        identities=ids
        for role,v in panels.items():
            stats=market.exam.assess.summarize(v)
            absolute[f"{s}/{role}"]=dict(stats,verified_paid=sum(bool(g["first_fee"]) for g in rows[role]))
        for role in ROLES[1:]:
            diff=np.array([b["placement"]-a["placement"] for a,b in zip(rows["natural"],rows[role],strict=True)])
            reach=np.array([g["pivots"][role] is not None for g in rows["natural"]])
            terms[role].append(diff)
            conditional=interval(diff[reach])
            gates[f"{s}/{role}"]=bool(reach.sum()>=64 and conditional["mean"]>0)
            paired[f"{s}/{role}"]=dict(all=interval(diff),reached=conditional)
    equal={k:interval(np.mean(v,axis=0)) for k,v in terms.items()}
    for role,metric in equal.items(): gates[role]=metric["ci"][0]>0
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,gates=gates,
        both_supported=all(gates.values()),cost=total,sealed_sources=0))


def run(mode):
    field,cat,_,_=market.order.study.inputs()
    for s in market.SEEDS:
        actors,donor=market.mid.actors(cat,s),market.order.study.restore(cat,"ordinary",s,1536)[0].eval()
        fixture=OUT/str(s)/"engineering.json"
        if not fixture.exists():
            arms,cost=measure(field,cat,actors,donor,s,market.KEYS[0])
            ref=mix.read(market.OUT/str(s)/"block-000.json")
            old=market.archive(Path(ref["path"]),ref["sha256"])["early1536"]
            if any(any(a[k]!=b[k] for k in ("actions","native_seed","first_fee","placement","sources","acquisitions")) for a,b in zip(old,arms["natural"],strict=True)):
                raise ValueError("Investment fixture altered natural behavior")
            store.freeze(fixture,dict(parity=32,opportunities={k:sum(g["pivots"][k] is not None for g in arms["natural"]) for k in ROLES[1:]},cost=cost))
        if mode=="engineering": continue
        for key in KEYS:
            if base.paused(): return
            dest=OUT/str(s)/f"{key}.json"
            if dest.exists(): continue
            arms,cost=measure(field,cat,actors,donor,s,key)
            path=RUN/str(s)/f"{key}.json.gz"
            sha=c.gzip_write(path,arms)
            store.freeze(dest,dict(path=str(path),sha256=sha,cost=cost))
            print(s,key,flush=True)
    if mode=="run": summarize()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","run"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        protocol()
        if mode!="register": run(mode)
