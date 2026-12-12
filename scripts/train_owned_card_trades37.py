"""Learn which minion to buy or sell after investment using paired native terminal rewards."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import owned_card_trades37 as trades
import test_routed_payment37 as payment

market, torch, np, L = trades.market, trades.torch, trades.np, trades.L
base, study, store, mix, c = market.base, market.order.study, market.store, market.mix, market.c
OUT, RUN = market.OUT.parent/"owned-card-trades-v1", market.RUN.parent/"owned-card-trades-v1"
TRAIN = {19001:1829735037,29003:1839735037}
DEV = {course:tuple(key+64*i for i in range(n)) for course,key,n in (
    ("normal",1849735037,32),("early_paid",1859735037,16))}
ROLES = ("item","relational")
END, DRAWS = 384,512


def register():
    evidence = mix.read(payment.OUT/"results.json")
    if not evidence["gates"]["advance"] or evidence["gates"]["delay"]:
        raise ValueError("Unsupported early-exposure curriculum")
    store.freeze(OUT/"protocol.json",dict(driver="1b3027803d6c4a377711cb629f53500c68bd1ef551e347480ef6b745a0615b21",
        head="05c01f5b79346b4e2b2e929868c78be56e0bc9887837dd9829ef4896bb43e2ee",test=market.r.train.sha(Path(__file__).with_name("evaluate_owned_card_trades37.py")),
        early_contrast=market.r.train.sha(payment.OUT/"results.json"), code_of_warm=market.r.train.sha(Path(market.__file__)),
        market_components=market.r.train.sha(market.OUT/"transfer/protocol.json"), bank=market.r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        original_192_buy_study=market.r.train.sha(market.OUT.parent/"contextual-shop-policy-v1/protocol.json"),
        native=study.repair.NEW,train=TRAIN,dev=DEV,roles=ROLES,updates=END,draws_per_update=DRAWS,
        question="Does the value of a particular purchase or sale depend on the cards still owned after that transaction? The mature donor's linear readout gives the same relative order to two buyers, or two sellers, at fixed local attributes and legality regardless of the companion board. Its full-game transfer improved rank, but late scaling and wins remain weak. An older young standalone actor tested a buy-only interaction: few actual pair reversals, no qualifying result. A sale-financing test changed whether to sell at all. Here keep the successful coupled investor-trader, its decision to transact, and the posted price. Change the relative choice across concrete items for purchases AND sales over all eligible consecutive rounds, and directly train this component with native terminal differences.",
        course="Each arm and seed uses 32 new cold original 185-library openings/update, two independently sampled siblings per opening. Even updates retain the original opening actor and all naturally proposed investments. Odd updates make one scripted early investment in place of its first competing positive-price T2..9 tier-one minion purchase if affordable but unaffordable together. This existing intervention harmed mean rank and greatly increased post-fee higher-tier exposure. No reward for that investment. No trading intervention or exploration until a real first wallet debit. Distinct seeds for the two independently trained models, shared within seed across role and sibling; subsequent actor noise independent by sibling and lane. Count scripted and voluntary first fees separately. No field difficulty changes, no static filters, no private actor features.",
        selection="T6..14 after a real first fee, on an ordinary first-visit menu already delegated to the successful trader. It has already chosen to sell or to buy a normal positive-price minion. For purchases use only currently legal minions with the same posted price as its selected minion; for sales use currently owned legal minion slots. Require >=2 distinct printed IDs. Preserve all other operations including every future payment unless the curriculum's sole early investment is explicitly enabled. Frozen mature embeddings for the selected zone and every visible owned board and hand card. During sale remove the candidate itself from its board pool. Relational terms use the actual remaining board and hand; equal-width static control uses absolute and squared candidate encoding. Both have local item terms. Separate output for buy and sell, same zero readout, identical optimizer. Greedy ties within 1e-5 retain the original target.",
        learning="For eligible trades only, sample .85 softmax((warm+delta)/1.15)+.15 uniform legal. Two complete matched sibling outcomes provide (U_own-U_other)/4 where U=4.5-rank+2.1*first. Pre-existing RNG shared; action-specific Gumbels independent. Both siblings and all openings retained. Per update draw 512 eligible decisions uniformly, without replacement if available, otherwise include all before sampling the balance. If a whole pair of batches has no decision, record a skipped update. Model is a 24-wide elementwise query and peer interaction plus local query with zero final linear head. AdamW lr=.0008, wd=.0002, 4 x 128 PPO minibatches, clip .15, gradient norm <=1, no value or auxiliary labels. Weight the actor loss by actual eligible count/(64*16) so games with more decisions participate in the episodic objective. Restore trainable weights, optimizer and next native and policy RNG keys.",
        engineering="First two already scored investment blocks for each seed. Natural warm must reproduce every action, source, wallet, bound acquisition and rank. Early course directly detected in the live policy must reproduce previously recorded actual early payments and canonical terminal records; investigate any divergence before acquiring training outcomes. Require >=8 distinct normal and >=16 course openings per seed with an eligible trade and at least one eligible purchase AND sale in pooled fixtures. Two independent stochastic siblings must yield matching initial action likelihoods in both new heads, finite nonzero gradients and at least one nonzero parameter update on each seed. No fitting on these fixture weights.",
        assessment="Lock both roles for both seeds before scoring. 1024 new co-scheduled normal starts per seed and 512 separately scheduled controlled early-investment starts. Each field runs actual complete free trader deployment, static and relational and frozen current. No scripted investment in normal starts. Three primary raw rank contrasts: relational vs current and static on normal, relational vs current on early-paid course. Require positive per-seed gains, equal gains >=.05/.03/.10 respectively and positive lower paired 98.33% intervals. Each normal candidate needs >=32 real changed origins, >=16 same higher-tier EID fieldings, >=32 genuine fees, >=1 first and no fewer firsts than warm with top4/eighth within 2pp. No course-initiated paid action counted as autonomous. Only a pass merits new 40-source transfer and treatment-timing checks. No sealed use."))


def receipt(s,role,i): return OUT/str(s)/role/f"update-{i:03}.json"


def restore(s,role,i):
    torch.manual_seed(s)
    model=trades.CardTradeHead(role=="relational")
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0002)
    if i:
        target=mix.read(receipt(s,role,i))["checkpoint"]
        path=Path(target["path"])
        market.fit.offline.checked(path,target["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["role"],state["i"],state["next_key"],state["design"])!=(s,role,i,TRAIN[s]+128*(i+1),market.r.train.sha(OUT/"protocol.json")):
            raise ValueError("Incorrect post-investment training recovery")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
    return model,opt


def play(field,cat,actors,donor,head,s,key,course,draw):
    controller = trades.TradePolicy(actors,donor,head,s,key,course,draw)
    with patch.object(market,"MarketPolicy",return_value=controller):
        rows,cost=market.play(field,cat,actors,donor,"early1536",s,key)
    for h,g in enumerate(rows):
        g.update(course_payment=controller.forced[h],card_menus=controller.card_trades[h])
        fee,forced=g["first_fee"],g["course_payment"]
        if forced and (not fee or forced["at"]!=fee["at"] or forced["fee"]!=fee["gold_debited"]):
            raise ValueError("Scripted early payment was not charged")
        for at,t,original,a,n in g["card_menus"]:
            if (not fee or at<=fee["at"] or not 6<=t<=14 or n<2 or g["actions"][at]!=a
                    or (original<L.A_SELL)!=(a<L.A_SELL)):
                raise ValueError("Ineligible or unexecuted post-payment market choice")
    return rows,cost,dict(controller.tape)


def collect(field,cat,actors,donor,head,s,key,course):
    data=[play(field,cat,actors,donor,head,s,key,course,draw) for draw in range(2)]
    rows=[v[0] for v in data]
    base.source_parity({str(i):[games] for i,games in enumerate(rows)})
    ids=[[g["native_seed"] for g in games] for games in rows]
    if ids[0]!=ids[1] or len(set(ids[0]))!=32: raise ValueError("Unpaired sibling openings")
    returns=[base.UTILITY[torch.tensor([g["placement"]-1 for g in games])] for games in rows]
    pooled=[]
    for j,(_,_,tape) in enumerate(data):
        if tape:
            d={k:torch.cat(v) for k,v in tape.items()}
            d["adv"]=(returns[j]-returns[1-j])[d["lane"]]
            pooled.append(d)
    merged={k:torch.cat([d[k] for d in pooled]) for k in pooled[0]} if pooled else {}
    return rows,[v[1] for v in data],merged


def update(head,opt,d,key):
    if not d: return dict(available=0,draws=0,distinct=0,skipped=True)
    n=len(d["lp"])
    rng=np.random.default_rng([723109,key])
    ix=rng.permutation(n)[:DRAWS]
    if n<DRAWS: ix=rng.permutation(np.r_[ix,rng.choice(n,DRAWS-n)])
    batch={k:v[ix] for k,v in d.items()}
    def selected(j):
        raw=head(batch["item"][j],batch["team"][j],batch["sell"][j])+batch["warm"][j]
        return trades.sampling_logp(raw,batch["legal"][j]).gather(1,batch["chosen"][j,None]).squeeze(1)
    groups=torch.arange(DRAWS).split(128)
    with torch.no_grad(): err=max(float((selected(j)-batch["lp"][j]).abs().max()) for j in groups)
    if err>.001: raise ValueError("Post-investment sampling likelihood changed before update")
    gradients=[]
    for j in groups:
        ratio=(selected(j)-batch["lp"][j]).exp()
        advantage=batch["adv"][j]
        loss=-torch.minimum(ratio*advantage,ratio.clamp(.85,1.15)*advantage).mean()*n/(64*16)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        if not torch.isfinite(grad): raise ValueError("Nonfinite trading head gradient")
        opt.step()
        gradients.append(float(grad))
    return dict(available=n,draws=DRAWS,distinct=len(set(ix)),sales=int(batch["sell"].sum()),
                nonzero_return=int((batch["adv"]!=0).sum()),gradient=float(np.mean(gradients)),preupdate_error=err)


def engineering(field,cat,actors,donor,s):
    dst=OUT/str(s)/"engineering.json"
    if dst.exists(): return mix.read(dst)
    zero,_=restore(s,"relational",0)
    counts=Counter()
    costs=[]
    for key in payment.KEYS[:2]:
        ref=mix.read(payment.OUT/str(s)/f"{key}.json")
        old=market.archive(Path(ref["path"]),ref["sha256"])
        for role in ("natural","advance"):
            games,cost,_=play(field,cat,actors,donor,zero,s,key,role=="advance",-1)
            costs.append(cost)
            for a,b in zip(old[role],games,strict=True):
                for k in ("actions","native_seed","sources","first_fee","acquisitions","placement"):
                    if a[k]!=b[k]:
                        raise ValueError(f"Warm {s}/{key}/{role}/{a['native_seed']} differs in {k}")
                counts[role]+=bool(b["card_menus"])
                for _,_,act,_,_ in b["card_menus"]: counts["buy" if act<L.A_SELL else "sell"]+=1
    good=counts["natural"]>=8 and counts["advance"]>=16 and min(counts["buy"],counts["sell"])>0
    checks={}
    if good:
        _,cost,d=collect(field,cat,actors,donor,zero,s,TRAIN[s],True)
        costs.extend(cost)
        for role in ROLES:
            head,opt=restore(s,role,0)
            original=head.output.weight.detach().clone()
            check=update(head,opt,d,TRAIN[s])
            if not check.get("gradient",0)>0 or torch.equal(original,head.output.weight):
                raise ValueError("Missing trading gradient on the same paired fixture")
            checks[role]=check
    record=dict(qualifies=good,matched_endpoints=128,eligible=dict(counts),discarded_updates=checks,cost=costs)
    store.freeze(dst,record)
    return record


def train(mode):
    field,cat,_,_=study.inputs()
    actors={s:market.mid.actors(cat,s) for s in TRAIN}
    donors={s:study.restore(cat,"ordinary",s,1536)[0].eval() for s in TRAIN}
    checks=[engineering(field,cat,actors[s],donors[s],s) for s in TRAIN]
    store.freeze(OUT/"execution.json",dict(driver=market.r.train.sha(Path(__file__)),head=market.r.train.sha(Path(trades.__file__)),
        protocol=market.r.train.sha(OUT/"protocol.json"),repair="The first fixture stopped at the initial elective menu before any completed lobby. The new head and log used two inherited field names belonging to the incumbent's repeat-menu policy. Give both new members their own names; preserve inherited memory and scores. Fixture weights discarded. No protocol or threshold changes."))
    if not all(g["qualifies"] for g in checks):
        store.freeze(OUT/"insufficient.json",dict(reason="Too few eligible actual post-payment purchases or sales",training_updates=0))
        return
    if mode=="engineering" or (OUT/"locked.json").exists(): return
    models={}
    for i in range(1,END+1):
        course=i%2==1
        for s in TRAIN:
            key=TRAIN[s]+128*i
            for role in ROLES:
                if base.paused(): return
                dst=receipt(s,role,i)
                if dst.exists(): continue
                if (s,role) not in models: models[s,role]=restore(s,role,i-1)
                model,opt=models[s,role]
                games,cost,data=collect(field,cat,actors[s],donors[s],model,s,key,course)
                metrics=update(model,opt,data,key)
                path=RUN/str(s)/role/f"update-{i:03}.pt"
                tape=path.with_suffix(".json.gz")
                sha=c.gzip_write(tape,games)
                store.durable(path,lambda fd:torch.save(dict(s=s,role=role,i=i,next_key=key+128,
                    design=market.r.train.sha(OUT/"protocol.json"),model=model.state_dict(),opt=opt.state_dict()),fd))
                rows=sum(games,[])
                forced=sum(bool(g["course_payment"]) for g in rows)
                paid=sum(bool(g["first_fee"]) for g in rows)
                store.freeze(dst,dict(s=s,role=role,i=i,key=key,course=course,cost=cost,scripted_first_fee=forced,
                    voluntary_first_fee=paid-forced,ranks=dict(Counter(g["placement"] for g in rows)),metrics=metrics,
                    checkpoint=dict(path=str(path),sha256=market.r.train.sha(path)),trajectory=dict(path=str(tape),sha256=sha)))
                print(s,role,i,metrics["available"],metrics["draws"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}/{role}":mix.read(receipt(s,role,END))["checkpoint"] for s in TRAIN for role in ROLES})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","train"))
    mode=parser.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        register()
        if mode!="register": train(mode)
