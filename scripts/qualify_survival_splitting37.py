"""Qualify mass-conserving continuation trees from natural complete eight-seat openings."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import collect_goal_recruit37 as data
import measure_donor_investment37 as forks

r,mix,c,np,L,store=data.r,data.mix,data.c,data.np,data.L,data.store
F=forks.gate.fnd
OUT=mix.research.OUT/"survival-splitting-v1"
KEYS={19001:76_617_000,29003:79_617_000}
N,BLOCKS=32,32


def rngkey(*parts):
    return F.keyed("natural-survival-tree-v1",*parts)


def initial(n,key):
    return [dict(root=i,path=(),stage=0,mass=1.,seal=None,source_key=key,
        policy=np.random.default_rng(np.random.SeedSequence([key,i,0,193])).bit_generator.state)
        for i in range(n)]


def children(node,seal,state,stage,n,key,native,public_hash):
    out=[]
    for k in range(n):
        path=(*node["path"],k)
        future=seal["sampler_seed"]
        newseal=seal;policy=state
        if k:
            future=rngkey(key,native,*path,"opponents")
            rs=[rngkey(key,native,*path,"native",j) for j in range(4)]
            game=dict(seal["native"]["game"],rng={"s":rs})
            newseal=dict(seal,native=dict(seal["native"],game=game),sampler_seed=future)
            policy=np.random.default_rng(rngkey(key,native,*path,"policy")).bit_generator.state
        out.append(dict(root=node["root"],path=path,mass=node["mass"]/n,stage=stage,
            seal=newseal,source_key=future,policy=policy,native=native,public_hash=public_hash))
    return out


def segment(engine,field,net,expert,key,nodes):
    n=len(nodes);env=F.env_at(engine,n,key)
    seats=c.MappedSeats(env,field[0],[b["root"] for b in nodes],[b["source_key"] for b in nodes])
    sources=[[] for _ in nodes]
    draw=seats.draw
    def logged(lane,episode,seat,turn,label,count):
        idx=draw(lane,episode,seat,turn,label,count)
        if label=="board":
            band=turn if turn in field[0] else min(seats.turns,key=lambda x:(abs(x-turn),-x))
            sources[lane].append([turn,seat,field[1][band][idx]])
        return idx
    seats.draw=logged
    filt=c.action_filter(net,env.n_slots)
    rng=[];rows=[];children_out=[];steps=0
    for i,b in enumerate(nodes):
        rnd=np.random.default_rng(0);rnd.bit_generator.state=b["policy"];rng.append(rnd)
        if b["seal"] is not None:
            F.fork.install(env,i,b["seal"],seats,filt)
            native=b["native"]
        else:
            native=c.orjson.loads(env.save(i))["game"]["seed"]
        rows.append(dict(root=b["root"],native=native,path=list(b["path"]),mass=b["mass"],stage=b["stage"],
            actions=[],paid=[],sources=sources[i],active_steps=0))
    live=np.ones(n,bool);checked=set()
    for _ in range(4000):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            mask,base=c.policy_scores(net,obs,own,filt)
            idx=own//8;f=obs["features"][own];ids=obs["cards"][own]
            z=expert(f,ids,base,idx)
            kept=[]
            for j,lane in enumerate(idx):
                i=int(lane);b=nodes[i];row=rows[i]
                if b["seal"] is not None and i not in checked:
                    actual=[c.array_sha(x) for x in (f[j],ids[j],mask[j])]
                    if actual!=b["public_hash"]:raise ValueError("Restored branch changed owner's visible observation or effective mask")
                    checked.add(i)
                alive=int(round(8*f[j,3]));stage=b["stage"]
                split=(2,4) if stage<2 and alive<=2 else ((1,3) if stage==0 and alive<=4 else None)
                if split and f[j,1]==0 and f[j,L.F["pending"][0]]>0:
                    new_stage,mult=split
                    seal=c.seal_lane(env,i,filt,seats)
                    h=[c.array_sha(x) for x in (f[j],ids[j],mask[j])]
                    children_out.extend(children(b,seal,rng[i].bit_generator.state,new_stage,mult,key,row["native"],h))
                    row.update(split=mult,split_alive=alive,split_turn=int(round(20*f[j,0])),boundary=c.lane_hash(seal))
                    live[i]=False
                    continue
                a=int((z[j].astype(float)/.5+rng[i].gumbel(size=L.N_ACTIONS)).argmax())
                moves[own[j]]=a;kept.append(j);row["actions"].append(a)
                if a==L.A_UPGRADE:row["paid"].append(int(round(10*f[j,11])))
            if kept:filt.record(own[kept],moves[own[kept]])
        if not live.any():break
        for j in np.flatnonzero(live):rows[j]["active_steps"]+=1
        steps+=1
        done,info=c.step(env,live,moves,obs)
        for j in done:rows[j]["rank"]=int(info["placement"][int(j)*8])
        if not live.any():break
    if live.any() or any(("rank" in row)==("split" in row) for row in rows):
        raise ValueError("Incomplete or multiply closed simulation segment")
    return rows,children_out,dict(batch_calls=steps,physical_lane_steps=n*steps)


def panel(engine,field,net,expert,key,n):
    tic=time.monotonic()
    nodes=initial(n,key);rows=[];cost=defaultdict(int)
    while nodes:
        next_nodes=[]
        for start in range(0,len(nodes),N):
            result,offspring,receipt=segment(engine,field,net,expert,key,nodes[start:start+N])
            rows.extend(result);next_nodes.extend(offspring)
            for k,v in receipt.items():cost[k]+=v
        nodes=next_nodes
    cost["wall_seconds"]=time.monotonic()-tic
    groups=[[row for row in rows if row["root"]==i] for i in range(n)]
    if len({g[0]["native"] for g in groups})!=n:raise ValueError("Repeated natural origin")
    for g in groups:
        by={tuple(x["path"]):x for x in g}
        if len(by)!=len(g):raise ValueError("Repeated tree path")
        for p,x in by.items():
            if "split" in x:
                if not np.isclose(sum(by[(*p,k)]["mass"] for k in range(x["split"])),x["mass"]):
                    raise ValueError("Lost child probability")
        if not np.isclose(sum(x["mass"] for x in g if "rank" in x),1.):raise ValueError("Lost terminal mass")
    return dict(key=key,trees=groups,cost=dict(cost))


def path_stats(tree):
    leaves=[v for v in tree if "rank" in v]
    spine=[v for v in tree if not any(v["path"])]
    terminal=[v for v in spine if "rank" in v]
    if len(terminal)!=1:raise ValueError("Missing coupled ordinary trajectory")
    rank=np.array([v["rank"] for v in leaves])
    mass=np.array([v["mass"] for v in leaves]);pay={tuple(v["path"]):any(f>0 for f in v["paid"]) for v in tree}
    def paid(row):return any(pay[tuple(row["path"][:n])] for n in range(len(row["path"])+1))
    return [mass@(rank==1),mass@rank,mass@(rank**2),sum(len(x["actions"]) for x in tree),
        sum(len(x["actions"]) for x in spine),terminal[0]["rank"],len(leaves),
        sum(v["rank"]==1 and paid(v) for v in leaves),sum(v["rank"]==1 for v in leaves),
        any(v.get("split_alive",8)<=2 for v in tree)]


def efficiency(x):
    cost=x[:,3].mean()/x[:,4].mean();p=x[:,0].mean()
    if not 0<p<1:return [cost,None,None]
    crown=cost*x[:,0].var()/(p*(1-p))
    rank=cost*x[:,1].var()/max(1.e-10,x[:,2].mean()-x[:,1].mean()**2)
    return [float(cost),float(crown),float(rank)]


def report(blocks):
    groups=[tree for b in blocks for tree in b["trees"]]
    if len({g[0]["native"] for g in groups})!=len(groups):raise ValueError("Repeated independent origin")
    x=np.array([path_stats(g) for g in groups])
    rng=np.random.default_rng(429935)
    bs=[efficiency(x[rng.integers(len(x),size=len(x))]) for _ in range(3000)]
    valid=[v for v in bs if v[1] is not None]
    ci=np.quantile(valid,[.025,.975],axis=0).T.tolist() if valid else None
    ratios=efficiency(x);winners=int((x[:,7]>0).sum())
    return dict(origins=len(x),leaves=int(x[:,6].sum()),natural_duel_origins=int(x[:,9].sum()),
        positive_paid_winner_origins=winners,all_winning_leaves=int(x[:,8].sum()),spine_first=int((x[:,5]==1).sum()),
        mean_mass_first=float(x[:,0].mean()),mean_mass_rank=float(x[:,1].mean()),spine_rank=float(x[:,5].mean()),
        resource_ratio_crown_rank_efficiency=ratios,root_ci=ci,bootstrap_undefined=len(bs)-len(valid),
        active_decisions=int(x[:,3].sum()),ordinary_spine_decisions=int(x[:,4].sum()),
        physical={k:sum(b["cost"][k] for b in blocks) for k in blocks[0]["cost"]},
        qualifies=bool(ci and winners>=8 and ratios[1]<.8 and ci[1][1]<1 and ratios[2]<=1.60))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0];head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),engine=engine.build_info()["source_hash"],
            bank=ref["replay_banks"]["warmstart"],seeds=KEYS,blocks=BLOCKS,roots_per_block=N,head=head,
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},
            question="In earlier ordinary PPO, 12/16 and 14/16 full-field batches by seed contained zero firsts. Earlier synthetic final pairs and selected winning starts changed the state distribution or trained later decisions alone. Can natural survival branching provide better terminal credit per sampled decision while retaining every normal origin and its exact probability mass?",
            design="1024 new independent full-185-field native starts per seed, stochastic Gen24 T=.5 throughout, seven unmodified recorded seats. At the first owned ordinary decision with 3 or 4 live split into 3. At 2 live split each surviving path into 4 exactly once; a direct jump to two skips first split. If the game ends earlier keep its native rank unsplit. All children inherit complete state, preexisting opponent draws, legal filter and history. First child carries original future, policy RNG and source keys unchanged. Others get independently keyed native RNG, source future and policy noise. All children carry parent's mass divided by multiplicity. No survivor selection by rank, clever action or payment. The counterfactual fresh-RNG kernel approximates an independent continuation of the simulation; no true match RNG or hidden data reaches policy.",
            decision="Per original root compare mass-weighted first and rank with the untouched spine. For scalar Y use variance of E_tree[Y] times actual accepted-action cost ratio versus marginal variance from weighted leaves; for Bernoulli p(1-p). Bootstrap whole independent training-field openings 3000 times per seed, retaining all correlated descendants. Report exact native batch calls, physical steps (including padding) and wall time separately. Both seeds require >=8 independent families with observed genuinely paid winner, first relative variance-cost factor <.80 and upper 95% bound <1; raw rank variance-cost <=1.60. A pass qualifies fully weighted policy learning with prefix credit, no promotion. Unweighted leaf win counts must never substitute for a normal-start win rate. Normal evaluation always unsplit.",
            reference="https://research.ibm.com/publications/multilevel-splitting-for-estimating-rare-event-probabilities"))
        if mode=="register":return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.22)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda");experts=data.controls.experts(cat,raw)
        if not (OUT/"engineering.json").exists():
            evidence={}
            for s in parents:
                key=KEYS[s]-512;p=panel(engine,field,net,experts[s],key,N)
                sample=data.Sample(experts[s],key,N,0)
                *_,plain=mix.games.rollout(engine,field[0],net,key,N,sample,trace=True,source_order=field[1])
                for tree,g in zip(p["trees"],plain,strict=True):
                    spine=[v for v in tree if not any(v["path"])]
                    if (sum((v["actions"] for v in spine),[])!=g["actions"] or sum((v["sources"] for v in spine),[])!=g["sources"]
                            or spine[-1].get("rank")!=g["placement"] or spine[0]["native"]!=g["native_seed"]):
                        raise ValueError("Untouched spine differs from original native game")
                evidence[s]=dict(matching_spines=N,split_n=sum("split" in v for g in p["trees"] for v in g),
                    leaf_n=sum("rank" in v for g in p["trees"] for v in g),resource=p["cost"])
                if not evidence[s]["split_n"]:raise ValueError("Engineering never reached a natural split")
                c.gzip_write(OUT/str(s)/"engineering.json.gz",p)
            store.freeze(OUT/"engineering.json",evidence)
        for i in range(BLOCKS):
            for s in parents:
                if (mix.research.RUN/"pause.requested").exists():return
                dest=OUT/str(s)/f"block-{i:03d}.json.gz"
                if not dest.exists():
                    p=panel(engine,field,net,experts[s],KEYS[s]+64*i,N)
                    c.gzip_write(dest,p)
                    print(s,i,"roots",len(p["trees"]),"terminal leaves",sum("rank" in v for g in p["trees"] for v in g),flush=True)
        results={s:report([c.read_gz(OUT/str(s)/f"block-{i:03d}.json.gz") for i in range(BLOCKS)]) for s in parents}
        store.freeze(OUT/"results.json",dict(by_seed=results,supports_weighted_training=all(x["qualifies"] for x in results.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("register","run"))
    main(parser.parse_args().mode)
