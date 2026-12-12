"""Rebuild consecutive elective decisions under the actual native legal menu for offline RL."""
import argparse
from pathlib import Path

import train_sustained_investment37 as sustained
import train_native_order37 as order

base,study,c,mix,r,store,np,torch,L=order.base,order.study,order.c,order.mix,order.r,order.store,order.np,order.torch,order.L
OUT=order.OUT.parent/"native-implicit-value-v1"
RUN=order.RUN.parent/OUT.name
SEEDS=tuple(order.KEYS)
BLOCKS=range(1,129)
GROUP=np.digitize(np.arange(245),[1,2,3,4,5,6,7,8,16,23,30,46,126,196,197])


def original(s,i):
    if i<=64:
        receipt=order.receipt(s,"whole",i)
        return receipt,receipt.with_suffix(".json.gz"),mix.read(receipt)["tape"]
    receipt=sustained.receipt(s,i)
    tape=mix.read(receipt)["tape"]
    return receipt,Path(tape["path"]),tape["sha256"]


def protocol():
    files={}
    for s in SEEDS:
        for i in BLOCKS:
            rec,path,sha=original(s,i)
            files[f"{s}-{i}"]=dict(receipt=r.train.sha(rec),tape=sha)
    store.freeze(OUT/"data-protocol.json",dict(code=r.train.sha(Path(__file__)),native=study.repair.NEW,source_library=185,
        archives=files,frozen_feature_actors={s:mix.read(order.receipt(s,"whole",64))["checkpoint"] for s in SEEDS},
        universes="4096 original cold native openings per seed. First 64 ordinary full-legal whole-board updates "
        "and next 64 sustained-training updates (unaltered game rules; distinct opening keys). Includes early "
        "losses and tied outcomes, underpaid, high-investment and low-investment paths. Do not use the training-only "
        "probability shift, the opponent source, current action, rank or a future observation as deployment inputs. "
        "Every eighth block is excluded from all fitting. State stream includes every elective decision from hero "
        "selection to the last such action. Pass over only native forced singletons, preserve original native "
        "decision index, authorize a successor only in the very same original lane; terminal rank enters solely "
        "on the final elective transition. Full exact actions, original source assignment and terminal must replay. "
        "No XML or newly played games in this step. Save actual float32 public observations, instance-free public "
        "card identifiers, legal masks, and actor-specific frozen state and taken-action features on E:. Current "
        "action features evaluate a state-action pair only. Actor extraction will see only the pre-action state."))


def receipt(s,i):
    return OUT/str(s)/f"data-{i:03}.json"


def encode(actor,f,ids,mask,heroes,action):
    """Public state and observed-action features use absolute slots only as positions."""
    n=len(f)
    zones={}
    means=[]
    with torch.no_grad():
        ff=torch.from_numpy(f)
        for name in ("board","hand","shop","choice"):
            a,b=L.C[name]
            cid=torch.from_numpy(ids[:,a-L.C["board"][0]:b-L.C["board"][0]].astype(np.int64))
            item=ff[:,slice(*L.F[name])].reshape(n,b-a,-1)
            valid=item[:,:,0]>0
            if name=="board":
                item=torch.nn.functional.pad(item,(L.ITEM_F-L.MINION_F,0))
            unit=actor.unit(torch.cat((torch.asinh(item),actor.card(cid),actor.printed[cid]),-1))
            unit=unit*valid.unsqueeze(-1)
            zones[name]=unit.numpy()
            means.append(unit.sum(1)/valid.sum(1,keepdim=True).clamp_min(1))
        globals_=torch.asinh(ff[:,:L.F["board"][0]])
        ctx=actor.context(torch.cat((globals_,*means),1))
        cid=torch.from_numpy(heroes.astype(np.int64))
        he=actor.card(cid)*(cid!=0).unsqueeze(-1)
        hero=he.sum(1)/(cid!=0).sum(1,keepdim=True).clamp_min(1)
        counts=np.column_stack([mask[:,GROUP==i].sum(1) for i in range(16)])
        state=np.column_stack((globals_.numpy(),ctx.numpy(),*(v.numpy() for v in means),hero.numpy(),
                               np.log1p(counts))).astype(np.float32)
    one=np.zeros((n,32),np.float32)
    two=np.zeros_like(one)
    pos=np.zeros((n,2),np.float32)
    family=GROUP[action]
    def take(kind,low,zone,width=1,secondary=None):
        sel=np.flatnonzero(family==kind)
        offsets=action[sel]-low
        j=offsets//width
        one[sel]=zones[zone][sel,j]
        pos[sel,0]=(j+1)/zones[zone].shape[1]
        if width>1:
            k=offsets%width
            pos[sel,1]=(k+1)/width
            if secondary:
                two[sel]=zones[secondary][sel,k]
    take(8,L.A_BUY,"shop")
    take(9,L.A_SELL,"board")
    take(10,L.A_ACTIVATE,"board")
    take(11,L.A_CHOOSE,"choice")
    take(12,L.A_PLAY,"hand",L.N_POS)
    take(13,L.A_MAGNETIZE,"hand",L.N_BOARD,"board")
    take(15,L.A_MOVE,"board",L.N_BOARD,"board")
    acts=np.column_stack((np.eye(16,dtype=np.float32)[family],one,two,pos))
    if not np.isfinite(state).all() or not np.isfinite(acts).all():
        raise ValueError("Nonfinite public transition")
    return state,acts


def materialize(field,actor,s,i,rows,key):
    env=study.engine.BatchEnv(len(rows),seed=key,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=2)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    live=np.ones(len(rows),bool)
    cursors=np.zeros(len(rows),np.int32)
    data={k:[] for k in ("f","ids","mask","hero","action","lane","at")}
    for h,g in enumerate(rows):
        if c.orjson.loads(env.save(h))["game"]["seed"]!=g["native_seed"]:
            raise ValueError("Original native opening changed")
    for _ in range(4000):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            lanes=own//8
            acts=np.array([rows[h]["actions"][cursors[h]] for h in lanes],dtype=np.int64)
            mask=obs["action_mask"][own]
            if not mask[np.arange(len(own)),acts].all():
                raise ValueError("Illegal historical native action")
            use=np.flatnonzero(mask.sum(1)>1)
            if len(use):
                public,ids=base.d.public(obs["features"][own[use]],obs["cards"][own[use]])
                hero=obs["cards"][own[use],L.C["hero"][0]:L.C["powers"][1]]
                for k,v in zip(data,(public.astype(np.float32),ids.astype(np.int16),np.packbits(mask[use],axis=1),
                                    hero.astype(np.int16),acts[use].astype(np.uint8),lanes[use].astype(np.uint8),
                                    cursors[lanes[use]].copy()),strict=True):
                    data[k].append(v)
            moves[own]=acts
            cursors[lanes]+=1
        ended,info=c.step(env,live,moves,obs)
        for h in ended:
            if (cursors[h]!=len(rows[h]["actions"]) or seats.exposures[h]!=rows[h]["sources"] or
                    int(info["placement"][8*h])!=rows[h]["placement"]):
                raise ValueError("Full original action/source/rank did not reproduce")
        if not live.any():
            break
    if live.any():
        raise ValueError("Incomplete original trajectory")
    result={k:np.concatenate(v) for k,v in data.items()}
    ix=np.lexsort((result["at"],result["lane"]))
    result={k:v[ix] for k,v in result.items()}
    lanes,at,ac=result["lane"],result["at"],result["action"].astype(np.int32)
    done=np.r_[lanes[:-1]!=lanes[1:],True]
    lane_n=np.bincount(lanes,minlength=len(rows))
    if (not lane_n.all() or done.sum()!=len(rows) or np.any(np.diff(at)[~done[:-1]]<=0)):
        raise ValueError("Invalid elective chronology")
    states,actions=[],[]
    for a in range(0,len(ix),128):
        part=slice(a,a+128)
        legal=np.unpackbits(result["mask"][part],axis=1,count=245).astype(bool)
        state,observed=encode(actor,result["f"][part],result["ids"][part],legal,result["hero"][part],ac[part])
        states.append(state);actions.append(observed)
    ranks=np.array([g["placement"] for g in rows],np.uint8)
    fee=result["f"][:,11]>0
    critic=dict(s=np.concatenate(states),a=np.concatenate(actions),done=done,rank=ranks[lanes],
                root_weight=(len(ix)/(len(rows)*lane_n[lanes])).astype(np.float32))
    return result,critic,dict(roots=len(rows),elective=len(ix),true_terminals=int(done.sum()),
                              paid=int(((ac==L.A_UPGRADE)&fee).sum()),ranks=ranks.tolist(),
                              ids=[g["native_seed"] for g in rows],state_dim=critic["s"].shape[1],action_dim=critic["a"].shape[1])


def run():
    field,cat,_,_=study.inputs()
    models={s:order.restore(cat,s,"whole",64)[0].actor.eval() for s in SEEDS}
    ids=set()
    for i in BLOCKS:
        for s in SEEDS:
            if base.paused():
                return
            dest=receipt(s,i)
            if not dest.exists():
                meta,path,sha=original(s,i)
                locked=mix.read(OUT/"data-protocol.json")["archives"][f"{s}-{i}"]
                if locked!={"receipt":r.train.sha(meta),"tape":sha}:
                    raise ValueError("Native archive changed")
                r.train.old.expect_sha(path,sha)
                data,critic,info=materialize(field,models[s],s,i,c.read_gz(path),mix.read(meta)["key"])
                paths={}
                for kind,values in (("actor",data),("critic",critic)):
                    p=RUN/str(s)/f"{kind}-{i:03}.npz"
                    store.durable(p,lambda fd:np.savez_compressed(fd,**values))
                    paths[kind]=dict(path=str(p),sha256=r.train.sha(p))
                store.freeze(dest,dict(**info,files=paths,seed=s,block=i,fit=i%8!=0))
                print(s,i,info["elective"],info["paid"],flush=True)
            now=set(mix.read(dest)["ids"])
            if len(now)!=32 or now & ids:
                raise ValueError("Duplicated underlying opening")
            ids.update(now)
    store.freeze(OUT/"data-lock.json",dict(roots=len(ids),data={f"{s}-{i}":r.train.sha(receipt(s,i)) for i in BLOCKS for s in SEEDS}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","prepare"))
    mode=cli.parse_args().mode
    if not (OUT/"data-protocol.json").exists() or mode=="register":
        protocol()
    if mode=="prepare":
        if mix.read(OUT/"data-protocol.json")["code"]!=r.train.sha(Path(__file__)):
            raise ValueError("Changed native data adapter")
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
