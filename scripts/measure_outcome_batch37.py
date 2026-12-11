"""Measure outcome coverage and independent alignment of small and large policy-gradient estimates."""
import argparse
from pathlib import Path

import collect_goal_recruit37 as data

np,r,c,L,mix,store=data.np,data.r,data.c,data.L,data.mix,data.store
OUT=mix.research.OUT/"outcome-batch-support-v1"
TARGETS=("rank_plus_first","raw_rank","top_two","first")
AXES=("paid","buy","refresh","sell","play","end")


def extract(s,i):
    meta=data.OUT/str(s)/f"block-{i:03d}.json"
    entry=mix.read(meta);arrays=Path(entry["arrays"]);tape=meta.with_suffix(".json.gz")
    r.train.old.expect_sha(arrays,entry["sha256"])
    r.train.old.expect_sha(tape,entry["tapes_sha256"])
    games=c.read_gz(tape)["games"]
    with np.load(arrays) as x:
        f=x["f"];sel=(f[:,1]==0)&(f[:,L.F["pending"][0]]>0)
        tags=x["tag"][sel];a=x["act"][sel].astype(int);side=x["side"][sel].astype(int)
        price=f[sel,11]>0
        z=x["reference"][sel].astype(np.float64)
        del f
    p=np.exp(z-z.max(1)[:,None]);p/=p.sum(1)[:,None]
    act=np.arange(L.N_ACTIONS)
    axes=np.stack([act==L.A_UPGRADE,(act>=L.A_BUY)&(act<L.A_SELL),act==L.A_REFRESH,
        (act>=L.A_SELL)&(act<L.A_ACTIVATE),(act>=L.A_PLAY)&(act<L.A_MAGNETIZE),act==L.A_END],1)
    scores=axes[a].astype(float)-p@axes.astype(float)
    scores[:,0]*=price
    phase=np.digitize(tags[:,1],[7,11])
    roots=[g["native_seed"] for g in games[0]]
    if roots!=[g["native_seed"] for g in games[1]] or len(roots)!=len(set(roots)):
        raise ValueError("Paired opening identity failed")
    per=np.zeros((2,len(roots),3,len(AXES)))
    np.add.at(per,(side,tags[:,0],phase),scores)
    ranks=np.array([[g["placement"] for g in arm] for arm in games])
    y=np.stack((-ranks+2.1*(ranks==1),-ranks,(ranks<=2).astype(float),(ranks==1).astype(float)),2)
    for arm,lane,step,chosen in zip(side,tags[:,0],tags[:,2],a,strict=True):
        if games[arm][lane]["actions"][step]!=chosen:raise ValueError("Logged score and actual action differ")
    # Relative to a state-only parameter bias, score expectation conditional on
    # the opening and fixed environment random stream is zero in each sibling.
    dg=(per[0]-per[1]).reshape(len(roots),-1)
    grad=.5*(y[0]-y[1])[:,:,None]*dg[:,None,:]
    return dict(roots=roots,ranks=ranks.tolist(),eligible=len(a),score_difference=dg.tolist(),gradient=grad.tolist())


def halves():
    fields=[0 if i%2==0 else 1+(i//2)%6 for i in range(data.BLOCKS)]
    halves=[[],[]]
    for field in sorted(set(fields)):
        blocks=np.flatnonzero(np.array(fields)==field)
        order=np.random.default_rng(417911+field).permutation(blocks)
        for j,b in enumerate(order):halves[j%2].append(int(b))
    return [sorted(h) for h in halves]


def examine(blocks,parts,target):
    train=[blocks[i] for i in parts[0]]
    test=[blocks[i] for i in parts[1]]
    scale=np.maximum(np.sqrt(np.mean(np.concatenate([b["score_difference"] for b in train])**2,axis=0)),.1)
    def matrix(b):return np.asarray(b["gradient"])[:,target]/scale
    def direction(x):
        v=x.mean(0)
        return v/max(float(np.linalg.norm(v)),1.e-10)
    small=np.mean([direction(matrix(b)) for b in train],axis=0)
    big=direction(np.concatenate([matrix(b) for b in train]))
    held=np.stack([matrix(b).mean(0) for b in test])
    values=np.stack((held@small,held@big,held@(big-small)),axis=1)
    # Keep each opponent field represented; bootstrap whole held blocks.
    rng=np.random.default_rng(417915)
    fields=np.array([0 if i%2==0 else 1+(i//2)%6 for i in parts[1]])
    boot=np.zeros((5000,3))
    for field in np.unique(fields):
        x=values[fields==field]
        boot+=x[rng.integers(len(x),size=(5000,len(x)))].sum(1)
    return dict(train_origins=32*len(train),held_origins=32*len(test),small_origins=32,
        projected=values.mean(0).tolist(),conditional_block_ci=np.quantile(boot/len(held),[.025,.975],axis=0).T.tolist())


def outcome_coverage():
    # All 32 fixed first-stage updates. Restrict to original full bank and
    # report independent original samples, not minibatches or gradient steps.
    out={}
    for s in data.SEEDS:
        for role in ("current","recurrent"):
            path=mix.research.OUT/"round-memory-ppo-v1"/str(s)/role
            batches=[]
            for i in range(1,33,2):
                row=mix.read(path/f"update-{i:03d}.json")
                if row["field"]!=0:raise ValueError("Unexpected complete-field update")
                ranks=np.asarray([k for cohort in row["cohorts"] for k in cohort["ranks"]])
                batches.append([len(ranks),int((ranks==1).sum()),int((ranks<=2).sum())])
            out[f"{s}-{role}"]=dict(complete_field_updates=len(batches),origins=sum(x[0] for x in batches),
                updates_without_winner=sum(x[1]==0 for x in batches),blocks=batches)
    return out


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        parts=halves()
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),archive=r.train.sha(data.OUT/"data-protocol.json"),
            parts=parts,targets=TARGETS,axes=AXES,
            hypothesis="Current on-policy updates contain about 64 completed games. Are conditional gradient directions from 768 archived paired independent origins more reproducible than the mean direction of individual 32-origin batches? The fitting-only archive inspection had 10 first-place-discordant roots and 82/99 top-two-discordant roots per seed. The old paper used far larger iterations on another patch, which is motivation and not an estimate of local budgets.",
            methods="All 48 previously collected two-sibling source-linked economic-policy blocks per seed, balanced in each of two disjoint halves by full or six subgroup fields. No new games, 40 or 39. Ordinary multi-legal decisions only, T4..6,7..10,11..14, with six public action-direction scores per phase. Positive-price upgrade feature applies only when fee >0. Score sum over trajectory, paired sibling baseline, rank+2.1first utility, and separate raw, top2 and first diagnostic targets. Scale coordinates by training RMS sibling score difference. Compare unit whitened direction from 768 roots to average of 24 unit directions each trained on 32 roots. Report dot with complementary held first-order score, not policy improvement at finite step. Rotate halves; these estimates share data across rotations.",
            gate="Primary rank+first held projection of large batch positive for each half in both seeds, large-minus-small positive on average over halves in each seed and at least one half per seed has positive lower 95% held block bound for the large direction. If passed, prioritize testing large on-policy batches from a paying recurrent policy on the original full field, with matched effective decisions and fixed normal-start comparisons. No independent final inference or upgrade labels. Sparse top-two or crown counts alone do not establish policy improvement.",
            references=["https://arxiv.org/html/2610.33845v1#S6"]))
        if mode=="register":return
        stats={};qualify=[]
        for s in data.SEEDS:
            blocks=[]
            for i in range(data.BLOCKS):
                if (mix.research.RUN/"pause.requested").exists():return
                path=OUT/str(s)/f"gradient-{i:03d}.json.gz"
                if not path.exists():c.gzip_write(path,extract(s,i))
                blocks.append(c.read_gz(path))
            if len({u for b in blocks for u in b["roots"]})!=32*len(blocks):raise ValueError("Duplicated origins")
            stats[s]={t:[examine(blocks,parts,j),examine(blocks,parts[::-1],j)] for j,t in enumerate(TARGETS)}
            primary=stats[s][TARGETS[0]]
            qualify.append(all(x["projected"][1]>0 for x in primary) and np.mean([x["projected"][2] for x in primary])>0
                and any(x["conditional_block_ci"][1][0]>0 for x in primary))
        store.freeze(OUT/"results.json",dict(gradient=stats,columns=["small","large","large_minus_small"],
            actual_ppo_coverage=outcome_coverage(),supports_large_batch=bool(all(qualify))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","run"))
    main(parser.parse_args().mode)
