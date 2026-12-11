"""Match documented purchases to their own pre-purchase warbands across distinct games."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

import train_economic_residual37 as r
import partial_behavior_data37 as partial

np,c,mix=r.np,r.c,r.mix
OUT=mix.research.OUT/"observed-acquisitions-v1"
TURNS={2:0,3:0,4:0,5:1,7:1,8:2,10:2}
TERMS=("battlecry","deathrattle","end of your turn","start of combat","avenge","after you sell",
       "after you buy","after you play","after you cast","when you sell","when you play",
       "when you cast","magnetic","reborn","divine shield","windfury","venomous","taunt",
       "tavern spell","blood gem","spellcraft","discover","summon","golden","refresh",
       "gain gold","give your","gain the stats","consume","attack","health","permanently",
       "activate","rally","timewarp","bounty","repeat","twice","trigger")


class CardFeatures:
    def __init__(self,catalog):
        self.normal={k:v.get("normal_id") or k for k,v in catalog.by_id.items()}
        self.cards=catalog.by_id
        self.races=sorted({t for v in self.cards.values() for t in v["races"] if t!="ALL"})
        self.tribe={};self.tags={}
        for k,v in self.cards.items():
            ts=set(v["races"])
            self.tribe[k]=set(self.races) if "ALL" in ts else ts
            text=re.sub(r"\s+"," ",re.sub("<[^>]*>","",v.get("text") or "").lower())
            self.tags[k]=np.array([float(t in text) for t in TERMS]+[float(t in self.tribe[k]) for t in self.races])

    def features(self,board,card):
        tribes=self.tribe[card]
        simple=[np.mean([bool(self.tribe[k]&tribes) for k in board]),float(card in board)]
        mean=np.mean([self.tags[k] for k in board],axis=0)
        return np.r_[simple,np.outer(self.tags[card],mean).ravel()]


def acquire(features):
    meta=mix.read(partial.OUT/"prepared/train-rows.json")
    allowed={x["decision_id"] for x in meta if x["family"]=="buy_minion"}
    rows=[];counts=Counter()
    for v in partial.json_lines(partial.INPUT/"partial-behavior.jsonl.gz"):
        if v["decision_id"] not in allowed:
            continue
        counts["permitted_positive_buys"]+=1
        a=v["action"];fields=v["observations"]["fields"]
        if v["qualification"]["policy_supervision"]["unique_entity_target"]["status"]!="satisfied":
            continue
        own=[x for x in fields["shop"]["value"] or [] if x.get("entity")==a["primary_entity_id"] and x.get("card")]
        receipt=[x for x in a["source_entity_candidates"] if x.get("entity")==a["primary_entity_id"] and x.get("zone")=="shop"]
        if len(own)!=1 or len(receipt)!=1 or own[0]["card"]!=receipt[0].get("card"):
            continue
        counts["verified_native_name_before_purchase"]+=1
        t=v["timing"]["turn"];tier=fields["tier"]["value"]
        board=[features.normal[x["card"]] for x in fields["board"]["value"] or [] if x.get("card") in features.normal]
        if t not in TURNS or tier not in (1,2,3,4,5,6) or not board or own[0]["card"] not in features.normal:
            continue
        name=features.normal[own[0]["card"]]
        if features.cards[name]["kind"]!="minion":
            continue
        rows.append(dict(source=v["source_game"],decision=v["decision_id"],turn=t,tier=tier,card=name,
                         board=board,stratum=(TURNS[t],tier,features.cards[name]["tier"])))
    if counts["permitted_positive_buys"]!=len(allowed):
        raise ValueError("Missing eligible original training rows")
    return rows,counts


def match(rows,features,seed):
    rng=np.random.default_rng(seed)
    groups=defaultdict(list)
    for x in rows:
        groups[x["stratum"]].append(x)
    design=[];pairs=[]
    for g in groups.values():
        pending=[g[j] for j in rng.permutation(len(g))]
        while pending:
            a=pending.pop()
            j=next((i for i,b in enumerate(pending) if b["source"]!=a["source"] and b["card"]!=a["card"]),None)
            if j is None:
                continue
            b=pending.pop(j)
            delta=(features.features(a["board"],a["card"])-features.features(a["board"],b["card"])+
                   features.features(b["board"],b["card"])-features.features(b["board"],a["card"]))
            design.append(delta)
            pairs.append([a["decision"],b["decision"]])
    return np.array(design),pairs


def fit(x):
    design=r.torch.from_numpy(x)
    w=r.torch.zeros(x.shape[1],dtype=design.dtype,requires_grad=True)
    opt=r.torch.optim.LBFGS([w],max_iter=100,line_search_fn="strong_wolfe")
    def objective():
        opt.zero_grad()
        loss=r.torch.nn.functional.softplus(-(design@w)).mean()+.04*(w@w)
        loss.backward()
        return loss
    opt.step(objective)
    objective()
    if not r.torch.isfinite(w).all() or w.grad.abs().max().item()>.0005:
        raise ValueError("Acquisition fit did not converge")
    return w.detach().numpy()


def main():
    r.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        _,_,catalog,_,_=r.train.field.inputs()
        feat=CardFeatures(catalog)
        r.store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),
            sources=r.train.sha(partial.OUT/"prepared/train-rows.json"),data=r.train.sha(partial.INPUT/"partial-behavior.jsonl.gz"),
            terms=TERMS,turn_bins=TURNS,races=feat.races,keys=[410311,410323],
            contract="Use only events named in the original 129-source fitting partition. Require a verified minion purchase, source-local unique entity, pre-action shop card and matching purchase receipt. Require a known tier and at least one already visible owned minion. The board is a partial projection. Source-local entity numbers are used only to join the purchase receipt. No claim of a complete menu, competing available alternative, affordability, optimal action or true rank label.",
            question="Given two genuine purchases in different training-source games, can the pre-purchase boards tell which card was actually bought in which game? Match by turn band, tavern tier and printed tier; distinct cards. Swapped pairs are alternative context associations, not offered game actions. Fit simple same-tribe fraction plus duplicate, then printed trigger/mechanic and tribe interactions with observed board members, same ridge logistic penalty .08. Hold every fifth source in fixed hash order first. Each event occurs in at most one pair per pairing seed. Both seeds reuse the same corpus; pairing seeds are a sensitivity check.",
            gate="Before considering a native legal-buy-target prior require >=40 held source-disjoint pairs for each pairing, both full models lower held pair NLL than the tribe/duplicate comparator, both held NLL below log(2). Record paired prediction results regardless. No reuse of old internal test subjects for fitting; no passage from association to whole-game competence."))
        rows,counts=acquire(feat)
        sources=sorted({v["source"] for v in rows},key=lambda s:sha256(("observed-acquisition37/"+s).encode()).digest())
        held=set(sources[::5])
        bouts={};eligible=True
        for key in (410311,410323):
            x,train_ids=match([v for v in rows if v["source"] not in held],feat,key)
            test,test_ids=match([v for v in rows if v["source"] in held],feat,key+1)
            metrics={};predictions={}
            for name,n in (("tribe_duplicate",2),("full",x.shape[1])):
                w=fit(x[:,:n]);z=test[:,:n]@w
                metrics[name]=dict(held_nll=float(np.logaddexp(0,-z).mean()),
                    correct_plus_half_tie=float(((z>0)+.5*(z==0)).mean()),weights=w.tolist())
                predictions[name]=z.tolist()
            eligible=eligible and len(test)>=40 and metrics["full"]["held_nll"]<min(np.log(2),metrics["tribe_duplicate"]["held_nll"])
            bouts[key]=dict(fit_pairs=train_ids,held_pairs=test_ids,metrics=metrics,held_margins=predictions)
        r.store.freeze(OUT/"results.json",dict(counts=counts,usable=len(rows),distinct_sources=len(sources),
            held_sources=sorted(held),by_pairing=bouts,eligible_for_native=bool(eligible)))


if __name__=="__main__":
    main()
