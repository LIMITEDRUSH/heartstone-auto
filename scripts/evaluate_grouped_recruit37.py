"""Matched normal-start development of matched-root training checkpoints."""
from pathlib import Path
import time

import operating_rollout37 as games
import train_grouped_recruit37 as group

dev, c, np, torch, store = group.dev, group.c, group.np, group.torch, group.store
OUT=group.OUT/"dev"


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    with group.research.run_lock(OUT):
        engine,bank,_,_,_=group.train.field.inputs()
        store.freeze(OUT/"protocol.json",dict(checkpoints=group.MILESTONES,starts=dev.BLOCKS,n=32,
                    role="same 96 development games as other methods, training sources only",
                    trainer_sha=group.train.sha(Path(group.__file__)),evaluator_sha=group.train.sha(Path(__file__)),
                    rollout_sha=group.train.sha(Path(games.__file__))))
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.22)
        for n in group.MILESTONES:
            for s in group.START:
                path=OUT/f"{n}-{s}"
                if (path/"metrics.json").exists():
                    continue
                weight=group.OUT/f"weight-{s}-{n}.json"
                while not weight.exists():
                    if (group.research.RUN/"pause.requested").exists():
                        return
                    time.sleep(6)
                meta=group.read(weight)
                group.train.old.expect_sha(Path(meta["path"]),meta["sha256"])
                model=c.load_policy(meta["path"],"cuda")
                rows=[]
                for start in dev.BLOCKS:
                    if (group.research.RUN/"pause.requested").exists():
                        return
                    dest=path/f"{start}.json.gz"
                    if not dest.exists():
                        _,_,r=games.rollout(engine,bank,model,start,32,trace=True)
                        c.gzip_write(dest,r)
                    rows.extend(c.read_gz(dest))
                stats=dev.score(rows)
                stats["vs_parent"]={}
                for tag in [f"parent-{seed}" for seed in group.START]+[f"50000-{s}"]:
                    other=sum((c.read_gz(dev.OUT/tag/f"{k}.json.gz") for k in dev.BLOCKS),[])
                    if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in other]:
                        raise ValueError("Mismatched normal starts")
                    diff=np.asarray([b["placement"]-a["placement"] for a,b in zip(rows,other,strict=True)])
                    ci=np.quantile(np.random.default_rng(1591000000).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
                    stats["vs_parent"][tag]=dict(gain=float(diff.mean()),fixed_bank_95=ci.tolist())
                store.freeze(path/"metrics.json",stats)
                print(s,n,stats,flush=True)
                del model


if __name__=="__main__":
    run()
