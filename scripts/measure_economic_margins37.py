"""Measure which paid and recruit alternatives the bounded memory PPO can express."""
from pathlib import Path
import collect_goal_recruit37 as d

np, c, r, mix, L = d.np, d.c, d.r, d.mix, d.L
OUT=mix.research.OUT/"economic-action-margins-v1"
NAMES=("paid_upgrade","buy","sell","deploy","end","refresh")


def counts(score, groups, picked, room=4.):
    top=score.max(axis=1)
    answer=[]
    for eligible in groups:
        choices=np.where(eligible,score,-np.inf)
        n=eligible.sum(1)
        # Each eligible decision contributes once to each relevant family.
        other=~eligible[np.arange(len(score)),score.argmax(1)]
        gap=top-choices.max(1)
        against=other & (n>0)
        blocked=eligible & (top[:,None]-score>=room)
        answer.append([len(n),int((n>0).sum()),int(against.sum()),int((against & (gap>=room)).sum()),
            int(n.sum()),int(blocked.sum()),int(eligible[np.arange(len(n)),picked].sum()),
            int(blocked[np.arange(len(n)),picked].sum())])
    return np.asarray(answer,np.int64)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        d.store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),data=r.train.sha(d.OUT/"data-complete.json"),
            analysis="All 48 archived matched economic behavior blocks per seed; ordinary recruit decisions on turns 4..14 with multiple effective actions. Scores are the recorded temperature-.5 behavior logits multiplied by .5. A memory-policy head with two strictly bounded +/-2 corrections cannot make a legal action whose economic gap is >=4 the greedy action. Within play use each native action position and report action-frequency and best-family measures separately. Compare to actions actually sampled. This is an upper bound on expressivity only; it does not estimate treatment effects or apply to the extra unbounded forecast head. No new games or outcome selection.",
            gate="Consider an alternative parameterization if both seeds have at least two families among pay, buy, sell and deploy for which >=25 percent of eligible states where another family is economic-greedy cannot be switched to that family even at maximum residual. Each denominator must exceed 1000."))
        ix=np.arange(L.N_ACTIONS)[None,:]
        totals={};criteria=[]
        for s in d.SEEDS:
            splits=np.zeros((3,len(NAMES),8),np.int64); roots=set()
            for i in range(d.BLOCKS):
                meta=d.OUT/str(s)/f"block-{i:03d}.json";entry=mix.read(meta)
                p=Path(entry["arrays"]);r.train.old.expect_sha(p,entry["sha256"])
                tape=meta.with_suffix(".json.gz");r.train.old.expect_sha(tape,entry["tapes_sha256"])
                rows=c.read_gz(tape)["games"]; new={g["native_seed"] for g in rows[0]}
                if len(new)!=d.N or roots&new or new!={g["native_seed"] for g in rows[1]}:
                    raise ValueError("Mismatched or reused origin")
                roots.update(new)
                with np.load(p) as z:
                    f=z["f"]; sel=(f[:,1]==0)&(f[:,L.F["pending"][0]]>0)
                    tags=z["tag"][sel]; action=z["act"][sel].astype(int)
                    score=z["reference"][sel].astype(np.float32)*.5
                    paid=f[sel,11]>0
                ok=np.isfinite(score)
                groups=[ok & q for q in ((ix==L.A_UPGRADE)&paid[:,None],
                    (ix>=L.A_BUY)&(ix<L.A_SELL),(ix>=L.A_SELL)&(ix<L.A_ACTIVATE),
                    (ix>=L.A_PLAY)&(ix<L.A_MAGNETIZE),ix==L.A_END,ix==L.A_REFRESH)]
                for j,(low,high) in enumerate(((4,6),(7,10),(11,14))):
                    take=(tags[:,1]>=low)&(tags[:,1]<=high)
                    splits[j]+=counts(score[take],[x[take] for x in groups],action[take])
            total=splits.sum(0)
            passed=[name for name,x in zip(NAMES[:4],total[:4],strict=True) if x[2]>=1000 and x[3]>=.25*x[2]]
            totals[s]=dict(origins=len(roots),overall=total.tolist(),phase=splits.tolist(),families=passed)
            criteria.append(len(passed)>=2)
        d.store.freeze(OUT/"results.json",dict(by_seed=totals,families=NAMES,phase=["T4-6","T7-10","T11-14"],
            columns=["ordinary_decisions","family_legal","other_family_top","whole_family_unreachable",
                     "legal_action_slots","unreachable_slots","sampled_family","sampled_unreachable_slot"],
            motivates_opening_margin=all(criteria)))


if __name__=="__main__":
    main()
