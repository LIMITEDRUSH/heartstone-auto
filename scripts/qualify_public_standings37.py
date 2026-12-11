"""Test public lobby standings as a value input using reproduced training decisions only."""
import argparse
from pathlib import Path

import collect_goal_recruit37 as data

r,c,mix,np,store,L=data.r,data.c,data.mix,data.np,data.store,data.L
OUT=mix.research.OUT/"public-standing-value-v1"
TURNS=(6,8,10,12)


def features(f):
    board=f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
    body=np.maximum(0.,10*board[:,1:3]).sum(1)
    hp=40*f[5]+20*f[6]
    hand=f[slice(*L.F["hand"])].reshape(L.N_HAND,L.ITEM_F)
    own=np.array([hp/40, f[5],f[6],f[3],f[7],f[10],f[11],f[7]-f[11],
        board[:,0].mean(),np.log1p(body.sum())/7,np.log1p(body.max())/6,
        board[:,5].mean(),hand[:,0].mean(),hand[:,14].mean()])
    opp=f[slice(*L.F["opp"])].reshape(7,9)
    live=opp[(opp[:,0]>0)&(opp[:,1]>0)]
    if len(live)!=int(round(8*f[3]))-1 or not len(live):
        raise ValueError("Inconsistent public number of rivals before terminal")
    rival_hp=40*live[:,2]+20*live[:,3]
    upcoming=live[live[:,8]>0]
    if len(upcoming)>1:
        raise ValueError("More than one public next opponent")
    gaps=np.sort(rival_hp-hp)/40
    who=upcoming[0] if len(upcoming) else np.zeros(9)
    extra=np.array([gaps.min(),gaps.max(),np.mean(gaps),np.median(gaps),np.std(gaps),
        np.mean(gaps<0),np.mean(gaps==0),np.mean(rival_hp<=5),np.mean(rival_hp<=15),
        np.mean(live[:,4]),np.amax(live[:,4]),float(len(upcoming)),who[2]+.5*who[3],who[4]])
    return own.tolist(),extra.tolist()


def replay(engine,field,s,block):
    receipt=data.OUT/str(s)/f"block-{block:03d}.json"
    original=mix.read(receipt)
    tape=receipt.with_suffix(".json.gz")
    r.train.old.expect_sha(tape,original["tapes_sha256"])
    rows=c.read_gz(tape)["games"][0]
    n,key=len(rows),original["key"]
    env=engine.BatchEnv(n,seed=key,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=1)
    native=[c.orjson.loads(env.save(i))["game"]["seed"] for i in range(n)]
    if native!=[x["native_seed"] for x in rows] or len(set(native))!=n:
        raise ValueError("Archived roots not reproduced")
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    live=np.ones(n,bool);steps=np.zeros(n,int);last=np.zeros(n,int);obs_rows=[[] for _ in rows]
    for _ in range(4000):
        obs,own,moves=c.observation(env,seats,live)
        for index in own:
            i=index//8;f=obs["features"][index]
            a=rows[i]["actions"][steps[i]]
            turn=int(round(20*f[0]))
            if turn in TURNS and f[1]==0 and turn!=last[i]:
                x,z=features(f)
                obs_rows[i].append(dict(t=turn,step=int(steps[i]),own=x,standings=z))
            last[i]=turn
            moves[index]=a;steps[i]+=1
        done,info=c.step(env,live,moves,obs)
        for i in done:
            if (int(info["placement"][8*i])!=rows[i]["placement"] or steps[i]!=len(rows[i]["actions"])
                    or seats.exposures[i]!=rows[i]["sources"]):
                raise ValueError("Archive action sequence, opponent draws or terminal differs")
        if not live.any():break
    if live.any():
        raise ValueError("Incomplete native replay")
    return [dict(native=k,rank=g["placement"],last_turn=int(t),rows=v) for k,g,t,v in zip(native,rows,last,obs_rows,strict=True)]


def matrix(blocks,rich):
    xs,ys,groups=[],[],[]
    for block in blocks:
        for game in block:
            for row in game["rows"]:
                turn=row["t"]
                base=np.asarray(row["own"]+(row["standings"] if rich else []))
                # Turn-specific intercepts and coefficients. Squared terms give the
                # own-board baseline nonlinear strength/life relationships.
                base=np.r_[1.,base,base**2]
                xs.append(np.kron([float(t==turn) for t in TURNS],base))
                ys.append([game["rank"],float(game["last_turn"]<turn+2 and game["rank"]!=1)])
                groups.append(game["native"])
    return np.asarray(xs),np.asarray(ys),groups


def train_value(blocks,rich):
    x,y,_=matrix(blocks,rich)
    return np.linalg.solve(x.T@x+2*np.eye(x.shape[1]), x.T@y).tolist()


def evaluate(blocks,models):
    losses=[]
    for role in ("own","standings"):
        x,y,groups=matrix(blocks,role=="standings")
        pred=x@np.asarray(models[role])
        pred=np.clip(pred,[1.,0.],[8.,1.])
        losses.append((pred-y)**2)
    roots=list(dict.fromkeys(groups))
    tags=np.array(groups,dtype=np.uint64)
    by=np.asarray([[v[tags==g].mean(0) for v in losses] for g in roots])
    rng=np.random.default_rng(224712)
    boot=by[rng.integers(0,len(roots),(6000,len(roots)))].mean(1)
    ci=np.quantile(1-boot[:,1]/np.maximum(boot[:,0],1.e-12),[.025,.975],axis=0).T
    avg=by.mean(0);change=1-avg[1]/avg[0]
    return dict(assigned=sum(map(len,blocks)),observed_roots=len(roots),turn_observations=len(tags),
        own_loss=avg[0].tolist(),standing_loss=avg[1].tolist(),relative_reduction=change.tolist(),
        fixed_bank_root_ci=ci.tolist(),qualified=bool(change[0]>=.02 and ci[0,0]>0 and change[1]>=0))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,_,_,ref=r.train.field.inputs()
        fields,groups=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),native=engine.build_info()["source_hash"],
            train_bank=ref["replay_banks"]["warmstart"],archive=r.train.sha(data.OUT/"data-protocol.json"),
            question="The recent actor residual sees its own visible zones and turn summaries. The underlying frozen parent already sees the complete legal observation. Test whether explicit public rival life, armor, tier and announced next opponent add predictable terminal rank and two-turn elimination information beyond current public own health, board stats, tier, hand and live seat count. No access to opponent private cards, real composition, future opponent board samples, or source identities as features.",
            schedule="Replay only prespecified stochastic side 0 from the 96 normal training-library archive blocks. Exact accepted tape, sources and rank parity, no new outcomes or optimization of a game policy. First owned step on turns 6/8/10/12. Each source block retains its original role: 36 fit, every fourth reserved (12) per seed. No 40 or 39. Earlier experiments have used the archive for other purposes.",
            targets="True final rank and elimination before the first owned action T+2 (already won first counts as a favorable outcome). Per-turn ridge least squares, penalty 2 on all columns, linear and squared scalars, predictions clipped to [1,8] and [0,1] respectively. Use identical rows in both arms. Fit both seeds and lock before the reserved assessment. Average losses inside a root first and bootstrap independent natural origins within seed, conditional on training library.",
            gate="For both seeds require at least 2% held root-equal rank MSE reduction with positive lower paired 95% fixed-library bound and nonnegative held two-turn Brier improvement. A pass warrants training a public relative-standing critic and testing autonomous operating decisions on new full games. Pure predictability gives no causal upgrade recommendation."))
        if mode=="register":return
        for i in range(data.BLOCKS):
            for s in data.SEEDS:
                if (mix.research.RUN/"pause.requested").exists():return
                path=OUT/str(s)/f"block-{i:03d}.json.gz"
                if not path.exists():
                    field=fields[0 if i%2==0 else 1+(i//2)%6]
                    rows=replay(engine,field,s,i)
                    c.gzip_write(path,rows)
                    print(s,i,len(rows),"exact archived normal games",flush=True)
        def blocks(s,held):return [c.read_gz(OUT/str(s)/f"block-{i:03d}.json.gz") for i in range(data.BLOCKS) if (i%4==3)==held]
        locks={}; fit_ids={}
        for s in data.SEEDS:
            b=blocks(s,False)
            fit_ids[s]={g["native"] for group in b for g in group}
            if len(fit_ids[s])!=sum(map(len,b)):raise ValueError("Duplicate training origin")
            locks[s]={role:train_value(b,role=="standings") for role in ("own","standings")}
        store.freeze(OUT/"locked.json",locks)
        results={}
        for s in data.SEEDS:
            b=blocks(s,True);ids={g["native"] for group in b for g in group}
            if len(ids)!=sum(map(len,b)) or not ids.isdisjoint(fit_ids[s]):raise ValueError("Non-disjoint reserved origins")
            results[s]=evaluate(b,locks[s])
        store.freeze(OUT/"qualified.json",dict(by_seed=results,train_critic=all(v["qualified"] for v in results.values())))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__);args.add_argument("mode",choices=("register","run"))
    main(args.parse_args().mode)
