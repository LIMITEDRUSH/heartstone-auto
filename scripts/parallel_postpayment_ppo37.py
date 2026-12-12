"""Execute the frozen post-payment trainer in independent seed processes, with the original receipts."""
import argparse
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from train_stage_a import run_lock

OUT=Path(__file__).resolve().parents[1]/"results/curriculum-37.2/policy-research/postpayment-ppo-v1"
SEEDS=(19001,29003)


def exact(a,b):
    import torch
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(exact(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return type(a) is type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


def worker(seed,fixture):
    import train_postpayment_ppo37 as study
    from unittest.mock import patch
    study.torch.set_num_threads(1)
    study.protocol()
    original=study.store
    key=study.KEYS[seed]
    arm="public" if seed==19001 else "sibling"
    shard=OUT/str(seed)/"locked-seed.json"
    root=OUT
    large=study.RUN
    roles=study.ROLES
    end=study.END
    if fixture:
        root=OUT/"parallel"/"fixture"/str(seed)
        large=large/"parallel-fixture"/str(seed)
        roles=(arm,)
        end=1
        original.freeze(root/"protocol.json",study.mix.read(OUT/"protocol.json"))
        original.freeze(root/str(seed)/arm/"engineering.json",study.mix.read(OUT/str(seed)/arm/"engineering.json"))
    def publish(path,value):
        # Only the coordinating process may publish the combined four-checkpoint lock.
        if not fixture and path==OUT/"locked.json":
            path=shard
        original.freeze(path,value)
    with run_lock(root/str(seed)),patch.multiple(study,KEYS={seed:key},OUT=root,RUN=large,ROLES=roles,END=end,
             store=SimpleNamespace(durable=original.durable,freeze=publish)),study.base.p.replay.recover.deferred_opponent_discover(),study.order.native_support():
        study.run()
    if fixture and not study.base.paused():
        a,b=(study.mix.read(p/str(seed)/arm/"update-001.json") for p in (root,OUT))
        for k in ("key","metrics","cost","prefix_digest","paid_origins","first_origins"):
            if a[k]!=b[k]:
                raise ValueError(f"Parallel trainer changed first-update {k}")
        for v in (a,b):
            for k in ("checkpoint","trajectory"):
                study.fit.offline.checked(Path(v[k]["path"]),v[k]["sha256"])
        if study.c.read_gz(Path(a["trajectory"]["path"]))!=study.c.read_gz(Path(b["trajectory"]["path"])):
            raise ValueError("Different parallel native trajectory")
        states=[study.torch.load(v["checkpoint"]["path"],map_location="cpu",weights_only=True) for v in (a,b)]
        if not exact(*states):
            raise ValueError("Parallel learner, optimizer or resume key differs")
        original.freeze(OUT/"parallel"/f"parity-{seed}.json",dict(seed=seed,role=arm,update=1,
            original=a["metrics"],original_ref=study.r.train.sha(OUT/str(seed)/arm/"update-001.json"),
            reproduction=study.r.train.sha(root/str(seed)/arm/"update-001.json"),
            exact_learner_optimizer_and_rng=True,matched_terminal_trajectories=128,extra_fixture_cost=a["cost"]))


def coordinate(fixture):
    from describe_reverse_warbands37 import digest,frozen,read
    path=OUT/"parallel"
    path.mkdir(parents=True,exist_ok=True)
    target=path/"verified.json" if fixture else OUT/"locked.json"
    with run_lock(path if fixture else OUT):
        if target.exists():
            return
        frozen(path/"design.json",dict(code=digest(Path(__file__)),training_design=digest(OUT/"protocol.json"),
            purpose="Parallel execution by independent initialization seed. Each runs the original training function under "
                    "its single seed; both matched arms, all batch sizes, update order within seed, checks, randomness and "
                    "data format unchanged. Per-seed final manifests joined after both weights verify. Before enabling, "
                    "repeat first 19001/public and 29003/sibling updates in separate fixture directories and compare exact "
                    "tensors, optimizer, RNG keys, metrics, every native action and terminal. Engineering work only."))
        if not fixture and not (path/"verified.json").exists():
            raise ValueError("Parallel execution has not reproduced serial training")
        flag="fixture-seed" if fixture else "seed"
        workers=[]
        try:
            for s in SEEDS:
                child=subprocess.Popen([sys.executable,"-u","-X","utf8",str(Path(__file__).resolve()),flag,str(s)])
                workers.append(child)
        finally:
            statuses=[p.wait() for p in workers]
        if len(statuses)!=len(SEEDS) or any(statuses):
            raise RuntimeError(f"Seed process stopped with statuses {statuses}")
        if Path("E:/TavernGym-runs/policy-research/buy-head-v1/pause.requested").exists():
            return
        if fixture:
            frozen(target,{str(s):digest(path/f"parity-{s}.json") for s in SEEDS})
        else:
            joined={}
            for s in SEEDS:
                partial=read(OUT/str(s)/"locked-seed.json")
                expected={f"{s}/{role}":read(OUT/str(s)/role/"update-160.json")["checkpoint"] for role in ("public","sibling")}
                if partial!=expected:
                    raise ValueError("Invalid terminal seed manifest")
                for v in expected.values():
                    if digest(Path(v["path"]))!=v["sha256"]:
                        raise ValueError("Post-payment terminal weight changed")
                joined.update(expected)
            frozen(target,joined)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fixture","run","fixture-seed","seed"))
    parser.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    args=parser.parse_args()
    if args.mode in ("fixture","run"):
        coordinate(args.mode=="fixture")
    elif args.seed is None:
        parser.error("Worker mode needs its assigned initialization seed")
    else:
        worker(args.seed,args.mode=="fixture-seed")
