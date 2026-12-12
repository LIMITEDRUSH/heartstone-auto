"""Collect on-policy terminal returns with conditional sampling at one naturally reached recruit decision."""
import numpy as np

import probe_compact_investment37 as probe
import qualify_survival_splitting37 as fork


core, c, L, torch = probe.core, probe.c, probe.L, probe.torch
F = fork.F
PAYOUT = core.UTILITY.numpy()


def gate(x, mask, p):
    fee, gold = round(10*float(x[11])), round(10*float(x[7]))
    return (4<=round(20*float(x[0]))<=10 and x[L.F["pending"][0]]>0 and
            0<fee<=gold and mask[L.A_UPGRADE] and mask[L.A_REFRESH] and
            min(float(p[L.A_UPGRADE]),float(p[L.A_REFRESH]))>=.02 and
            1-float(p[L.A_UPGRADE]+p[L.A_REFRESH])>=.10)


def stratum_action(logp, noise, group, conditional):
    if not conditional:
        return int((logp+noise).argmax()),1/3
    if group in (0,1):
        a=(L.A_UPGRADE,L.A_REFRESH)[group]
        return a,float(np.exp(logp[a]))
    scores=logp+noise
    scores[[L.A_UPGRADE,L.A_REFRESH]]=-np.inf
    return int(scores.argmax()),float(1-np.exp(logp[L.A_UPGRADE])-np.exp(logp[L.A_REFRESH]))


def new_env(engine,n,key):
    return engine.BatchEnv(n,seed=key,controlled=tuple(range(8)),config=core.mix.dev.exam.fnd.store.old.full_rules(),threads=2)


def keyed_future(seal,key,lane):
    future=F.keyed("compact-recruit-future",key,lane)
    rng={"s":[F.keyed("compact-recruit-native",future,j) for j in range(4)]}
    return {**seal,"native":{**seal["native"],"game":{**seal["native"]["game"],"rng":rng}},"sampler_seed":future}


def native_segment(engine, field, model, key, nodes, nroots, conditional, tape):
    n=len(nodes);env=new_env(engine,n,key)
    seats=c.MappedSeats(env,field[0],[b["lane"] for b in nodes],[b.get("seal",{}).get("sampler_seed",key) for b in nodes])
    sources=[[] for _ in nodes];draw=seats.draw
    def draw_with_source(i,ep,seat,turn,label,count):
        ix=draw(i,ep,seat,turn,label,count)
        if label=="board":
            band=turn if turn in field[0] else min(seats.turns,key=lambda v:(abs(v-turn),-v))
            sources[i].append([turn,seat,field[1][band][ix]])
        return ix
    seats.draw=draw_with_source
    filt=c.action_filter(core.p.filter_spec(),env.n_slots)
    streams=[];rows=[];desc=[];physical=0
    for i,node in enumerate(nodes):
        lane=node["lane"];group=node.get("group",-1)
        if group>=0:
            F.fork.install(env,i,node["seal"],seats,filt)
        native=c.orjson.loads(env.save(i))["game"]["seed"]
        # Common future policy noise across siblings after the first choice; only the iid pivot draws vary.
        streams.append(np.random.default_rng([key,lane,int(group>=0),7511]))
        rows.append(dict(node=(lane if group<0 else nroots+3*lane+group),lane=lane,native=native,
                         group=group,actions=[],paid=[],sources=sources[i],mass=1.))
    live=np.ones(n,bool)
    for step in range(1,4001):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            lanes=own//8;f=obs["features"][own];ids=obs["cards"][own]
            mask=filt.apply(f,obs["action_mask"][own],own)
            ff,ii=core.d.public(f,ids)
            hero=ids[:,L.C["hero"][0]:L.C["powers"][1]].astype(np.int32)
            with torch.inference_mode():
                inputs=[torch.from_numpy(v) for v in (ff,ii,mask,hero)]
                lp=model(*inputs).log_softmax(1).numpy()
                value=(model.value(inputs[0]).softmax(1)@core.UTILITY).numpy()
            keep=[];acted=[];actions=[];nodeids=[]
            for j,l in enumerate(lanes):
                row=rows[l];b=nodes[l];group=row["group"]
                first=not row["actions"]
                if group<0 and gate(f[j],mask[j],np.exp(lp[j])):
                    seal=c.seal_lane(env,int(l),filt,seats)
                    h=[c.array_sha(v) for v in (f[j],ids[j],mask[j])]
                    net=keyed_future(seal,key,b["lane"])
                    row.update(split=True,public=h,fork_hash=c.lane_hash(net),turn=int(round(20*f[j,0])),
                               probs=np.exp(lp[j,[L.A_UPGRADE,L.A_REFRESH]]).tolist(),fee=int(round(10*f[j,11])))
                    desc.extend(dict(lane=b["lane"],group=g,public=h,seal=net) for g in range(3))
                    live[l]=False
                    continue
                if group>=0 and first:
                    if b["public"]!=[c.array_sha(v) for v in (f[j],ids[j],mask[j])]:
                        raise ValueError("Public root changed when installing a new future")
                    noise=np.random.default_rng([key,b["lane"],group,3529]).gumbel(size=L.N_ACTIONS)
                    a,mass=stratum_action(lp[j].astype(float),noise,group,conditional)
                    row["mass"]=mass;row["pivot_action"]=a
                elif mask[j].sum()==1:
                    a=int(mask[j].argmax())
                else:
                    a=int((lp[j]+streams[l].gumbel(size=L.N_ACTIONS)).argmax())
                if not mask[j,a]:raise ValueError("Training policy left the legal set")
                if mask[j].sum()>1:
                    keep.append(j);actions.append(a);nodeids.append(row["node"])
                if a==L.A_UPGRADE:
                    row["paid"].append([len(row["actions"]),int(round(20*f[j,0])),int(round(10*f[j,11]))])
                row["actions"].append(a);moves[own[j]]=a;acted.append(j)
            if keep:
                act=np.array(actions,dtype=np.int64)
                for k,v in dict(f=ff[keep],ids=ii[keep],mask=mask[keep],hero=hero[keep],action=act,
                                lp=lp[keep,act],v=value[keep],node=np.array(nodeids,dtype=np.int64)).items():
                    tape[k].append(v)
            if acted:filt.record(own[acted],moves[own[acted]])
        if not live.any():break
        physical+=int(live.sum())
        ended,info=c.step(env,live,moves,obs)
        for i in ended:rows[i]["rank"]=int(info["placement"][i*8])
        if not live.any():break
    if live.any() or any(("rank" in row)==("split" in row) for row in rows):
        raise ValueError("Incomplete normal prefix or fork")
    return rows,desc,dict(active_lane_steps=physical,batches=step,allocated_lane_capacity=step*n)


def collect(engine,field,model,key,n,conditional):
    tape={k:[] for k in ("f","ids","mask","hero","action","lp","v","node")}
    rows,kids,cost=native_segment(engine,field,model,key,[dict(lane=i) for i in range(n)],n,conditional,tape)
    for j in range(0,len(kids),32):
        leaves,empty,used=native_segment(engine,field,model,key,kids[j:j+32],n,conditional,tape)
        if empty:raise ValueError("Only one conditional sampling boundary is permitted")
        rows.extend(leaves)
        for k,v in used.items():cost[k]+=v
    data={k:np.concatenate(v) for k,v in tape.items()}
    dist=np.zeros((4*n,8),np.float32);mass=np.ones(4*n,np.float32)
    byroot={i:[] for i in range(n)};rosters={}
    for row in rows:
        m=row["node"]
        if "rank" in row:
            dist[m,row["rank"]-1]=1;mass[m]=row["mass"]
        if row["group"]>=0:
            byroot[row["lane"]].append(row)
            for turn,seat,source in row["sources"]:
                k=(row["lane"],turn,seat)
                if rosters.setdefault(k,source)!=source:raise ValueError("Mismatched sibling opponents")
    for i,kids in byroot.items():
        if not kids:continue
        if len(kids)!=3 or not np.isclose(sum(z["mass"] for z in kids),1.,atol=1e-5):
            raise ValueError("Invalid probability quadrature")
        dist[i]=sum(z["mass"]*dist[z["node"]] for z in kids)
    if not np.allclose(dist[:n].sum(1),1,atol=1e-5):raise ValueError("Incomplete root return")
    nodes=data.pop("node")
    data["target"]=dist[nodes];data["mass"]=mass[nodes];data["adv"]=data["target"]@PAYOUT-data["v"]
    return data,dict(rows=rows,cost=cost,origins=n,forks=sum(bool(x) for x in byroot.values()),
        terminals=sum("rank" in row for row in rows),root_rank_probabilities=dist[:n].tolist())
