"""Check crown and counterfactual action coverage with seven intact recorded opponents."""
import argparse
import math
from pathlib import Path

import collect_goal_recruit37 as d

r, c, mix, np, store, L = d.r, d.c, d.mix, d.np, d.store, d.L
OUT = mix.research.OUT/"recorded-strength-course-v1"
KEYS = {19001:141_417_000,29003:144_417_000}
GRADES = (.4,.7,1.)
N, BLOCKS = 32, 4


def graded(field, fraction):
    bank,order=field
    pool,ids,receipt={}, {}, {}
    for turn,rosters in bank.items():
        body=[sum(m["atk"]+m["hp"] for m in row["board"]) for row in rosters]
        limit=max(body) if turn<7 or fraction==1. else sorted(body)[math.ceil(fraction*len(body))-1]
        chosen=[j for j,value in enumerate(body) if value<=limit]
        if not chosen or len(rosters)!=len(order[turn]):
            raise ValueError("Recorded roster index mismatch")
        if turn<7 and len(chosen)!=len(body):
            raise ValueError("Early opponents must be identical across course grades")
        pool[turn]=[rosters[j] for j in chosen]
        ids[turn]=[order[turn][j] for j in chosen]
        receipt[turn]=dict(original=len(body),keep=len(chosen),sources=len(set(ids[turn])),maximum_body=limit,
                         kept_indices=chosen)
    return (pool,ids),receipt


class Sibling:
    def __init__(self,expert,n,key,side):
        self.expert=expert
        self.streams=[[np.random.default_rng(np.random.SeedSequence([key,i,epoch])) for i in range(n)]
                      for epoch in (3711,8311+side)]
        self.early=np.zeros(n,int)
        self.after=np.zeros(n,int)
        self.after_ops=np.zeros(n,int)
        self.after_paid=np.zeros(n,int)

    def __call__(self,f,ids,raw,lanes):
        z=self.expert(f,ids,raw,lanes).copy()
        turns=np.rint(20*f[:,0]).astype(int)
        active=np.flatnonzero((f[:,1]==0)&(np.isfinite(z).sum(1)>1))
        for j in active:
            lane=lanes[j]
            rng=self.streams[int(turns[j]>=7)][lane]
            z[j]=z[j]/.5+rng.gumbel(size=L.N_ACTIONS)
        a=z.argmax(1)
        later=turns>=7
        self.early[lanes]+=~later
        self.after[lanes]+=later
        self.after_ops[lanes]+=later&(((a>=L.A_BUY)&(a<L.A_ACTIVATE))|((a>=L.A_PLAY)&(a<L.A_MOVE)))
        self.after_paid[lanes]+=later&(a==L.A_UPGRADE)&(f[:,11]>0)
        return z


def play(engine,field,net,expert,key,side):
    policy=Sibling(expert,N,key,side)
    *_,rows=mix.games.rollout(engine,field[0],net,key,N,policy,trace=True,source_order=field[1])
    for i,row in enumerate(rows):
        if policy.early[i]+policy.after[i]!=len(row["actions"]) or not row["sources"]:
            raise ValueError("Missing normal game steps or source attribution")
        row.update(before_t7_steps=int(policy.early[i]),later_steps=int(policy.after[i]),
                   later_buy_sell_play_or_magnetize=int(policy.after_ops[i]),later_positive_payments=int(policy.after_paid[i]))
    return rows


def qualify(blocks):
    outcomes={g:[] for g in GRADES}
    n=0
    for b in blocks:
        for i in range(N):
            reference=b["1.0"][0][i]
            split=reference["before_t7_steps"]
            before_sources=[v for v in reference["sources"] if v[0]<7]
            for g in GRADES:
                aa,bb=[rows[i] for rows in b[str(g)]]
                for row in (aa,bb):
                    if (row["native_seed"]!=reference["native_seed"] or row["before_t7_steps"]!=split or
                        row["actions"][:split]!=reference["actions"][:split] or
                        [v for v in row["sources"] if v[0]<7]!=before_sources):
                        raise ValueError("A roster restriction or sibling changed pre-course decisions/draws")
                win=(aa["placement"]==1,bb["placement"]==1)
                win_paid=False
                for won,row in zip(win,(aa,bb)):
                    first_paid=next((u for u in row["upgrades"] if u["price"]>0),None)
                    if won and first_paid:
                        later=row["actions"][max(split,first_paid["decision"]+1):]
                        win_paid |= any(L.A_BUY<=a<L.A_ACTIVATE or L.A_PLAY<=a<L.A_MOVE for a in later)
                outcomes[g].append([aa["placement"],bb["placement"],any(win),win_paid,
                    win[0]!=win[1] and aa["actions"][split:]!=bb["actions"][split:]])
            n+=1
    result={}
    for grade,v in outcomes.items():
        arr=np.asarray(v); ranks=arr[:,:2].astype(int)
        result[str(grade)]=dict(origins=n,games=int(ranks.size),rank=float(ranks.mean()),first=int((ranks==1).sum()),
            top2=int((ranks<=2).sum()),top4=int((ranks<=4).sum()),eighth=int((ranks==8).sum()),
            winning_origins=int(arr[:,2].sum()),winning_paid_with_operations_origins=int(arr[:,3].sum()),
            discordant_win_with_different_actions=int(arr[:,4].sum()))
    weak,mid,ordinary=[result[str(v)] for v in GRADES]
    ok=(weak["winning_paid_with_operations_origins"]>=6 and weak["discordant_win_with_different_actions"]>=3 and
        mid["winning_paid_with_operations_origins"]>=2 and weak["top2"]>ordinary["top2"] and
        weak["first"]<.60*weak["games"])
    return dict(by_grade=result,qualified=bool(ok))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,_=mix.fields(bank,raw)
        graded_fields,indices={},{}
        for g in GRADES:
            graded_fields[g],indices[str(g)]=graded(fields[0],g)
        store.freeze(OUT/"training-rosters.json",indices)
        head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"qualification-protocol.json",dict(code=r.train.sha(Path(__file__)),native=engine.build_info()["source_hash"],
            bank=ref["replay_banks"]["warmstart"],indices=r.train.sha(OUT/"training-rosters.json"),head=head,
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in KEYS},keys=KEYS,n=N,blocks=BLOCKS,
            motivation="Several 7-replay normal screens still show <=1% first. In earlier easier lobbies many firsts were obtained against native scripted or other learning seats, and 3-replay PPO did not transfer. Try seven unscaled real recorded lineups in all grades. Only post-T6 sampling support varies; use earlier source draw and native action parity to identify actual access to top-end outcomes.",
            grades="Same original bank, 7 recorded seats, no change to cards, stats, heroes, recruitment, health or score. Turn 1..6 identical. At T7+ keep original-order rows at/below the ceiling nearest-rank quantile of exact current sum of minion ATK+HP: .40, .70, 1.00, ties included; nearest-turn fallback stays native. Body size only orders the training distribution, it does not measure exact combat odds. Full-strength unrestricted mixed field is the formal reference.",
            comparisons="128 fresh cold starts/seed each get 2 behavior streams x 3 grades, 1536 full games total. Economic actor at T=.5, greedy hero or forced single legal decision; both stream variants identical through END T6. Record complete native acceptance at normal strength, payment, source draws, and top2/first/top4/eighth. Two variants differ in free operating choices after T6; outcome differences include downstream game randomness. No deliberate paying or boosted learning-seat resources.",
            gate="In BOTH seeds require >=6 distinct lower-grade starts with a first after genuine paid investment and post-T6 purchase/sale/play; >=3 differing first outcomes on different operating paths; middle grade >=2 paid-operated winning starts; lower grade has more actual top2 finishes than unrestricted and <60% outright first. If qualified, compare a gradual seven-replay curriculum with same-budget ungraded online PPO, then ordinary new full-strength evaluation. No evaluation settings or final thresholds relaxed."))
        if mode=="register":return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.20)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda");experts=d.controls.experts(cat,raw)
        for i in range(BLOCKS):
            for s in KEYS:
                key=KEYS[s]+i*64
                for grade in GRADES:
                    for side in (0,1):
                        if (mix.research.RUN/"pause.requested").exists():return
                        file=OUT/str(s)/f"{i}-{grade}-{side}.json.gz"
                        if not file.exists():
                            rows=play(engine,graded_fields[grade],net,experts[s],key,side)
                            c.gzip_write(file,rows)
                            print(s,i,grade,side,"complete course games",len(rows),flush=True)
        results={}
        for s in KEYS:
            blocks=[{str(g):[c.read_gz(OUT/str(s)/f"{i}-{g}-{side}.json.gz") for side in (0,1)] for g in GRADES}
                    for i in range(BLOCKS)]
            results[s]=qualify(blocks)
        store.freeze(OUT/"qualified.json",dict(seeds=results,use_course=all(v["qualified"] for v in results.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("register","run"))
    main(p.parse_args().mode)
