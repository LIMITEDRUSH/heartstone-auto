"""Measure natural coverage of a specific post-payment buy versus redraw choice."""
from pathlib import Path
import collect_goal_recruit37 as d

L,np,c,mix,r=d.L,d.np,d.c,d.mix,d.r
OUT=mix.research.OUT/"paid-shop-redraw-v1"


def contest(f,z,paid):
    j=np.arange(len(f))
    action=z.argmax(1)
    slot=np.clip(action-L.A_BUY,0,L.N_SHOP-1)
    shop=f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
    turn=np.rint(20*f[:,0]).astype(int)
    gold=np.rint(10*f[:,7]);price=np.rint(3*f[:,13]);roll=np.rint(2*f[:,12])
    return (paid&(turn>=7)&(turn<=12)&(f[:,1]==0)&(f[:,L.F["pending"][0]]>0)&
        (np.rint(6*f[:,10])>=2)&(roll>0)&(price>0)&(gold>=roll+price)&
        (action>=L.A_BUY)&(action<L.A_SELL)&(shop[j,slot,1]>0)&np.isfinite(z[:,L.A_REFRESH]))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        d.store.freeze(OUT/"coverage-protocol.json",dict(code=r.train.sha(Path(__file__)),
            archive=r.train.sha(d.OUT/"data-complete.json"),margin=r.train.sha(mix.research.OUT/"economic-action-margins-v1/results.json"),
            question="On T7..12 after an actual earlier paid upgrade, how often does the economic policy prefer to buy an offered minion with enough gold to refresh and still buy? Previous matched memory PPO could not make refresh greedy on most ordinary off-family states regardless of head weights. Prior end-of-turn shop carry and previously tested generic family effects do not learn feedback from spending gold to redraw now before buying. This specific coverage analysis is exploratory and separate from the failed omnibus margin gate.",
            sample="Both seeds, all 48 earlier collection blocks, first preassigned stochastic sibling only. Count distinct origins, rounds, decisions, paid redraws actually sampled and whether they led to another buy decision that turn. No conditioning on placement. Previous paid requires a positive price at an earlier recorded decision. Eligible ordinary multi-action points must satisfy the native masks and best economic action must be a minion purchase; no prototype runtime intervention yet.",
            gate="Each seed >=256 distinct origins, >=128 with a contest on at least two separate rounds, and >=128 origins with a contest for which economic buy minus refresh >=4 unscaled logit units. If satisfied, test learning just this repeated buy/redraw decision from sibling-paired normal terminal returns. No inference on whether paying for extra shops is beneficial from coverage."))
        output={}
        for s in d.SEEDS:
            n=eligible=repeated=outside=positions=samples=follow=0
            seen=set();rounds=np.zeros(6,int)
            for i in range(d.BLOCKS):
                meta=d.OUT/str(s)/f"block-{i:03d}.json";rec=mix.read(meta)
                path=Path(rec["arrays"]);r.train.old.expect_sha(path,rec["sha256"])
                tape=meta.with_suffix(".json.gz");r.train.old.expect_sha(tape,rec["tapes_sha256"])
                rows=c.read_gz(tape)["games"][0]
                with np.load(path) as z:
                    ix=z["side"]==0
                    tags=z["tag"][ix]
                    score=z["reference"][ix].astype(np.float32)*.5
                    f=z["f"][ix];act=z["act"][ix]
                first=np.array([min((u["decision"] for u in row["upgrades"] if u["price"]>0),default=99999) for row in rows])
                ok=contest(f,score,tags[:,2]>first[tags[:,0]])
                gap=score.max(1)-score[:,L.A_REFRESH]
                for lane,row in enumerate(rows):
                    native=row["native_seed"]
                    if native in seen:raise ValueError("Duplicate training origin")
                    seen.add(native);n+=1
                    k=np.flatnonzero(ok&(tags[:,0]==lane));positions+=len(k)
                    turns=np.unique(tags[k,1])
                    eligible+=int(len(k)>0);repeated+=int(len(turns)>=2)
                    outside+=int((gap[k]>=4).any());rounds[turns-7]+=1
                    for j in k[act[k]==L.A_REFRESH]:
                        samples+=1
                        if row["actions"][tags[j,2]]!=L.A_REFRESH:raise ValueError("Action evidence shifted")
                        follow+=int(np.any((tags[:,0]==lane)&(tags[:,1]==tags[j,1])&
                            (tags[:,2]>tags[j,2])&(act>=L.A_BUY)&(act<L.A_SELL)))
            output[s]=dict(origins=n,eligible=eligible,multiple_rounds=repeated,outside=outside,
                eligible_decisions=positions,eligible_roots_by_turn=rounds.tolist(),observed_redraw=samples,
                observed_redraw_then_buy_same_turn=follow,passes=eligible>=256 and repeated>=128 and outside>=128)
        d.store.freeze(OUT/"coverage.json",dict(by_seed=output,qualifies=all(x["passes"] for x in output.values())))


if __name__=="__main__":
    main()
