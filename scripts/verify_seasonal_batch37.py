"""Resolve an observed mixed-batch numerical difference in the seasonal chooser fixture."""
from pathlib import Path
from unittest.mock import patch

import evaluate_timewarp_delegation37 as live

market,store,mix,np,torch=live.market,live.store,live.mix,live.np,live.market.torch
S,LANE,AT=29003,17,173
FIELDS=("actions","sources","placement","first_fee","acquisitions","native_seed")


def measure(field,cat,actors,donor,offers,params,key,archive=None):
    found={}
    choose=live.Chooser.forward
    incumbent=market.exam.MenuPolicy.forward
    def inspect_scores(ctl,f,ids,mask,hero):
        scores=incumbent(ctl,f,ids,mask,hero)
        if int(ctl.at[LANE])==AT and 8*LANE in ctl.slots:
            j=ctl.slots.index(8*LANE)
            found["incumbent"]=scores[j].log_softmax(0)[[54,62]].tolist()
        return scores
    def observe(ctl,f,ids,mask,hero):
        count=ctl.eligible[LANE]
        out=choose(ctl,f,ids,mask,hero)
        for j,slot in enumerate(ctl.slots):
            h=slot//8
            at=int(ctl.at[h])
            if h==LANE and at==AT:
                found.update(batch=len(f),row=j,turn=ctl.turns[h],action=int(ctl.proposed[j]),delegated=bool(ctl.eligible[h]>count),
                    public=market.fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex(),
                    trader=donor(f,ids,mask,hero).log_softmax(1)[j,[54,62]].tolist())
            elif h!=LANE and archive is not None:
                a=archive[h]["actions"][at]
                if not mask[j,a]: raise ValueError("Historical engineering peer no longer legal")
                ctl.proposed[j]=a
                out[j].zero_()
                out[j,a]=1.
                if ctl.visits[h] and ctl.visits[h][-1]["at"]==at: ctl.visits[h][-1]["executed"]=a
        return out
    with patch.object(market.exam.MenuPolicy,"forward",inspect_scores),patch.object(live.Chooser,"forward",observe):
        rows,cost=live.play(field,cat,actors,donor,S,key,offers,params)
    return rows,cost,found


def main():
    dst=live.OUT/str(S)/"engineering.json"
    study=live.learn
    store.freeze(live.OUT/"batch-fixture-protocol.json",dict(driver=market.r.train.sha(Path(__file__)),live=market.r.train.sha(Path(live.__file__)),
        prior=market.r.train.sha(live.OUT/"protocol.json"),reason="One of 64 previously known engineering endpoints did not exactly reproduce the archived action tape. Seed 29003, lane 17 chose play 62 instead of 54 at owned action 173 after its major visit. All 64 chosen schedules, terminal ranks, exposures, debits and acquired EIDs agreed. Zero new held openings. Verify before admission that the first differing input is byte-identical, both logits differ by <=2e-6 in each batch and choose their actual argmax/tie. Then hold the other 31 engineering peers to the exact archived major-only trajectories and check that the focal actor, never overridden, reproduces every archived action at the original geometry. Entire loose and geometry-matched evidence retained. No changes to live inference, models, thresholds, keys or intended comparisons."))
    if dst.exists(): return
    field,cat,_,_=live.visits.study.inputs()
    actors=market.mid.actors(cat,S)
    donor=live.visits.study.restore(cat,"ordinary",S,1536)[0].eval()
    offers=study.Offers(cat)
    params=mix.read(study.OUT/"models.json")["by_seed"][str(S)]
    ix=mix.read(live.visits.OUT/str(S)/"block-000.json")
    arms=market.archive(Path(ix["path"]),ix["sha256"])
    rows,cost,loose=measure(field,cat,actors,donor,offers,params,ix["key"])
    deviations=[]
    branches={}
    for h,g in enumerate(rows):
        tree=study.tree(arms,h,offers)
        minor=study.choose(params["minor"],tree["node"][6])
        major=study.choose(params["major"],tree["node"][90+int(minor)])
        branch=study.BRANCH[minor,major]
        branches[branch]=branches.get(branch,0)+1
        if any(g["seasonal_decisions"].get(t,{}).get("delegate",False)!=a for t,a in ((6,minor),(9,major))):
            raise ValueError("Unexplained seasonal choice")
        ref=arms[branch][h]
        if any(g[k]!=ref[k] for k in FIELDS[1:]): raise ValueError("Unexplained endpoint mismatch")
        if g["actions"]!=ref["actions"]:
            deviations.append(h)
            if branch!="major" or g["actions"][:AT]!=ref["actions"][:AT] or [g["actions"][AT],ref["actions"][AT]]!=[62,54]:
                raise ValueError("Changed discrepancy")
    if deviations!=[LANE]: raise ValueError("Unexpected unresolved lanes")
    restored,spent,original=measure(field,cat,actors,donor,offers,params,ix["key"],arms["major"])
    for g,ref in zip(restored,arms["major"],strict=True):
        if any(g[k]!=ref[k] for k in FIELDS): raise ValueError("Original-geometry engineering game differs")
    if (original["public"]!=loose["public"] or original["delegated"]!=loose["delegated"]
            or original["action"]!=54 or loose["action"]!=62):
        raise ValueError("Not the same effective public trade")
    scores="trader" if original["delegated"] else "incumbent"
    for sample in (loose,original):
        a,b=sample[scores]
        if abs(a-b)>2e-6 or (b<a if sample["action"]==62 else a<b): raise ValueError("Not a numerical tie")
    store.freeze(dst,dict(protocol=market.r.train.sha(live.OUT/"batch-fixture-protocol.json"),archive=ix["sha256"],
        free_exact=31,free_schedule_rank_wallet_sources_and_fieldings=32,branches=branches,
        focal_original_batch_exact=True,full_original_geometry_endpoints=32,
        untouched_focal_lane=LANE,at=AT,mixed_batch=loose,original_geometry=original,cost=[cost,spent],
        live_peer_overrides=0))


if __name__=="__main__":
    torch.set_num_threads(1)
    with mix.research.run_lock(live.OUT),market.base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        main()
