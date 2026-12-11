"""Paired development interventions on a trained policy's first natural paid upgrade."""
from collections import Counter
from pathlib import Path
import time

import evaluate_operating_policy37 as dev

c, exam, research, np, torch, store = dev.c, dev.exam, dev.research, dev.np, dev.torch, dev.store
OUT=dev.OUT.parent/"first-paid-diagnostic"
START=1592000000
ARMS=("candidate","defer","handoff")


def rollout(engine,bank,models,arm):
    candidate,parent=models
    env=exam.fnd.env_at(engine,32,START)
    seeds=[c.orjson.loads(env.save(i))["game"]["seed"] for i in range(32)]
    seats=c.MappedSeats(env,bank,list(range(32)),[START]*32)
    filt=c.action_filter(candidate,env.n_slots)
    live=np.ones(32,bool)
    rows=[dict(native_seed=seed,first=None,placement=None,after=Counter(),actions=[],ranks_by_turn=[]) for seed in seeds]
    for tick in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        if len(own):
            mask,logits=c.policy_scores(candidate,obs,own,filt)
            need_parent=[j for j,slot in enumerate(own) if arm=="handoff" and rows[slot//8]["first"] is not None]
            if need_parent:
                pmask,plogits=c.policy_scores(parent,obs,own[need_parent],filt)
                if not np.array_equal(mask[need_parent], pmask):
                    raise ValueError("Branch masks differ")
                logits[need_parent]=plogits
            for j,slot in enumerate(own):
                row=rows[slot//8]
                f=obs["features"][slot]
                turn,tier,gold,price=[int(round(float(f[i])*k)) for i,k in ((0,20),(10,6),(7,10),(11,10))]
                a=int(logits[j].argmax())
                if row["first"] is None and a==3 and price>0:
                    row["first"]=dict(turn=turn,tier=tier,gold=gold,price=price,index=len(row["actions"]))
                first=row["first"]
                if arm=="defer" and first and turn==first["turn"] and a==3:
                    logits[j,3]=-np.inf
                    a=int(logits[j].argmax())
                if not mask[j,a] or not obs["action_mask"][slot,a]:
                    raise ValueError("Action outside native or effective support")
                row["actions"].append(a)
                if first and len(row["actions"])-1>first["index"]:
                    row["after"]["paid" if a==3 and price>0 else "free" if a==3 else "buy" if 8<=a<16 else "deploy" if 46<=a<126 else "other"]+=1
                if a==0:
                    row["ranks_by_turn"].append([turn,tier])
                actions[slot]=a
            filt.record(own,actions[own])
        done,info=c.step(env,live,actions,obs)
        for lane in done:
            rows[lane]["placement"]=int(info["placement"][lane*8])
        if not live.any():
            return rows
    raise RuntimeError("Incomplete exercise")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with research.run_lock(OUT):
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.22)
        engine,bank,_,parents,_=research.train.field.inputs()
        protocol=dict(added=50000,start=START,block=32,arms=ARMS,seeds=list(research.SEEDS),
                      role="new development lobbies, train sources",source_sha=research.train.sha(Path(__file__)),
                      rationale="first 50k checkpoint, opposite development seed directions; decompose first investment and continuation",
                      estimand="candidate minus comparator performance; compare rank of comparator minus candidate, all scheduled roots primary; ever chosen first paid subgroup descriptive",
                      defer="mask upgrade from first intended paid through end of that recruit turn; highest other legal action, then same candidate",
                      handoff="execute first intended paid as candidate, then same-seed parent for every later action",
                      inference="greedy, frozen, visible-only; common starts and future opponent draws; fixed independent lobby bootstrap")
        store.freeze(OUT/"protocol.json",protocol)
        results={}
        for seed,(parent_path,parent_sha) in parents.items():
            meta=research.train.base.read(dev.OUT.parent/f"weight-{seed}-50000.json")
            research.train.old.expect_sha(Path(meta["path"]),meta["sha256"])
            models=(c.load_policy(meta["path"],"cuda"),c.load_policy(parent_path,"cuda"))
            arms={}
            for arm in ARMS:
                if (research.RUN/"pause.requested").exists():
                    return
                path=OUT/f"{seed}-{arm}.json.gz"
                if not path.exists():
                    c.gzip_write(path,rollout(engine,bank,models,arm))
                arms[arm]=c.read_gz(path)
            cand=arms["candidate"]
            metrics={}
            for arm,rows in arms.items():
                if len(rows)!=32 or [r["native_seed"] for r in rows]!=[r["native_seed"] for r in cand]:
                    raise ValueError("Unpaired development hall")
                for r,b in zip(rows,cand,strict=True):
                    if r["first"]!=b["first"]:
                        raise ValueError("Intervention leaked into selection")
                    idx=r["first"]["index"]+(arm!="defer") if r["first"] else len(b["actions"])
                    if r["actions"][:idx]!=b["actions"][:idx]:
                        raise ValueError("Pre-intervention actions diverged")
                delta=np.asarray([r["placement"]-b["placement"] for r,b in zip(rows,cand,strict=True)])
                ci=np.quantile(np.random.default_rng(1592010000).choice(delta,(10000,32)).mean(1),[.025,.975])
                metrics[arm]=dict(rank=np.mean([r["placement"] for r in rows]).item(),candidate_gain=delta.mean().item(),fixed_bank_95=ci.tolist())
            results[seed]=dict(natural_paid=sum(r["first"] is not None for r in cand),groups=metrics)
            store.save_json(OUT/"results.json",results)
            print(seed,results[seed],flush=True)


if __name__=="__main__":
    main()
