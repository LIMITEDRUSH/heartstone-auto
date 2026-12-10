"""Evaluate the frozen midgame-start A/B on paired fresh games and the 36 operations questions."""
import argparse
from pathlib import Path
from unittest.mock import patch

import build_operations_foundation37 as foundation
import report_operations_foundation37 as ops
import train_midgame_ab37 as train


c, np, torch, store = foundation.c, foundation.np, foundation.torch, foundation.store
OUT= train.OUT
BASE_SCORE=c.direct
FIELDS={"recorded":{"seed":1_879_000_000,"games":256},
        "script":{"seed":1_880_000_000,"games":128}}
BLOCK=32
QUESTION_BLOCK=4


def receipt(path,expected,generate):
    meta=path.with_suffix(".receipt.json")
    if meta.exists():
        if train.read(meta)!=dict(**expected,sha256=train.sha(path)):
            raise ValueError(f"Evaluation shard no longer matches its receipt: {path}")
        return c.read_gz(path)
    rows=generate()
    if len(rows)!=expected["rows"]:
        raise ValueError("Incomplete evaluation shard")
    store.freeze(meta,dict(**expected,sha256=c.gzip_write(path,rows)))
    return rows


def weights():
    result={}
    for seed in train.SEEDS:
        result[f"{seed}-parent"]=train.parent(seed)
        for arm in train.BRANCHES:
            folder=train.ROOT/arm/f"seed-{seed}"
            final=train.read(folder/"final.json")
            path=folder/f"policy-{train.START+train.TARGET}.pt"
            want=dict(arm=arm,seed=seed,added_ppo=train.TARGET,cumulative_ppo=train.START+train.TARGET,
                      parent_sha256=result[f"{seed}-parent"][1])
            if any(final[k]!=v for k,v in want.items()):
                raise ValueError("Final checkpoint has the wrong lineage or budget")
            train.old.expect_sha(path,final["policy_sha256"])
            result[f"{seed}-{arm}"]=(path,final["policy_sha256"])
    return result


def audit_seed_separation():
    episode_seeds=BASE_SCORE.audit.episode_seeds
    exams={f:episode_seeds(spec["seed"],spec["games"],BLOCK) for f,spec in FIELDS.items()}
    merged=set.union(*exams.values())
    if len(merged)!=sum(spec["games"] for spec in FIELDS.values()):
        raise ValueError("Reused native lobby between validation fields")
    previous=set()
    for cfg in (train.read(BASE_SCORE.PROTOCOL),train.read(BASE_SCORE.pilot.PROTOCOL)):
        for field in cfg["fields"].values():
            previous.update(episode_seeds(field["first_seed"],cfg["games_per_field_per_policy"],32))
    train_seeds=set()
    for seed in train.SEEDS:
        for arm in train.BRANCHES:
            path=train.ROOT/arm/f"seed-{seed}"/"updates"
            for update in sorted(path.glob("*.json")):
                row=train.read(update)
                for cohort in range(row["cohorts"]):
                    # Including all lanes is a conservative superset of the fresh training starts.
                    base=row["seed"]+cohort*train.COHORT_STRIDE
                    train_seeds.update(episode_seeds(base,train.COHORT,train.COHORT))
    for k in ("exam","warmstart"):
        meta=train.read(foundation.OUT/f"{k}-manifest.json")
        previous.update(m["native_seed"] for m in meta["items"])
    if merged & train_seeds or merged & previous:
        raise ValueError("Evaluation lobbies intersect with earlier exams or current training")
    return dict(new_lobbies={f:len(v) for f,v in exams.items()}, train_seed_candidates=len(train_seeds),
                overlap_training=0, overlap_previous=0)


def protocol(engine):
    inputs=train.read(OUT/"training-protocol.json")
    if (engine.game_version(),engine.build_info()["source_hash"])!=(inputs["build"],inputs["native"]):
        raise ValueError("Evaluation engine changed")
    spec=dict(native=inputs["native"],build=inputs["build"],fields=FIELDS,block=BLOCK,
              rank_primary="Entire normal-start episode on seven unscaled Firestone validation seats",
              script_table="Secondary probe with seven native scripts. Both tests use matched initial lobbies.",
              behavior="Count ever/by T9 voluntary upgrade and true tier 3 visits, all games. Count "
                       "free tier-one upgrade adoption per distinct opportunity game and turn.",
              operations="Reuse the 36 fixed questions, four streams and their historical frozen reference plans. "
                         "Score the trained policies without intervention. Do not relabel questions using new weights.",
              paired_intervals="10,000 percentile bootstrap draws by original simulated lobby; fixed source archive "
                               "and checkpoints. Separate training seeds, fixed denominators; no multiple-test claims.",
              training_protocol_sha256=train.sha(OUT/"training-protocol.json"),
              operations_protocol_sha256=train.sha(foundation.OUT/"protocol.json"),
              operations_summary_sha256=train.sha(foundation.OUT/"summary.json"),
              bank_sha256=inputs["replay_banks"]["exam"]["bank_sha256"],
              implementation_sha256={Path(p).name:train.sha(Path(p)) for p in
                   (__file__,BASE_SCORE.__file__,BASE_SCORE.exam.__file__,foundation.__file__,ops.__file__)})
    store.freeze(OUT/"evaluation-protocol.json",spec)
    return spec,train.sha(OUT/"evaluation-protocol.json")


def cold_score(engine,model,bank,seed,offset):
    instances=[]
    base=BASE_SCORE.UpgradeLobbies

    class TierLedger(base):
        def __init__(self,env,n):
            super().__init__(env,n)
            self.tier3=[None]*n
            self.free_tier_one=[{} for _ in range(n)]
            instances.append(self)

        def step(self,actions):
            for lane in np.flatnonzero(self.live & self.obs["ready"][::self.width]):
                slot=int(lane)*self.width
                f=self.obs["features"][slot]
                if f[1]:
                    continue
                t,tier=round(float(f[0])*20),round(float(f[10])*6)
                picked=int(actions[slot])
                if tier>=3 or (tier==2 and picked==foundation.L.A_UPGRADE):
                    if self.tier3[lane] is None:
                        self.tier3[lane]=t
                if tier==1 and f[11]==0 and self.obs["action_mask"][slot,foundation.L.A_UPGRADE]:
                    self.free_tier_one[lane][t]=self.free_tier_one[lane].get(t,False) or picked==foundation.L.A_UPGRADE
            return super().step(actions)

    with patch.object(BASE_SCORE,"UpgradeLobbies",TierLedger):
        rows=BASE_SCORE.score(engine,model,bank,seed,BLOCK,offset)
    ledger,=instances
    for i,r in enumerate(rows):
        r.update(tier3_turn=ledger.tier3[i],free_tier_one=ledger.free_tier_one[i])
    return rows


def eval_cold(engine,model,bank,label,weight_hash,digest):
    for field,spec in FIELDS.items():
        actual_bank=bank if field=="recorded" else None
        for offset in range(0,spec["games"],BLOCK):
            seed=spec["seed"]+offset
            path=OUT/"raw"/"cold"/field/label/f"{offset:03d}.json.gz"
            expected=dict(protocol_sha256=digest,policy_sha256=weight_hash,scope=field,label=label,
                          first_seed=seed,offset=offset,rows=BLOCK)
            rows=receipt(path,expected,lambda:cold_score(engine,model,actual_bank,seed,offset))
            if ([r["game"] for r in rows]!=list(range(offset,offset+BLOCK))
                    or any(r["outside_mask"] or r["rejected"] for r in rows)):
                raise ValueError("Missing games or an illegal evaluation action")
        print(label,field,spec["games"],"complete",flush=True)


def eval_operations(engine,model,bank,catalog,label,weight_hash,digest,manifest,archive):
    for start in range(0,len(manifest["items"]),QUESTION_BLOCK):
        items=manifest["items"][start:start+QUESTION_BLOCK]
        cases=[(m,f,"model") for m in items for f in foundation.FUTURES]
        path=OUT/"raw"/"operations"/label/f"{start:03d}.json.gz"
        expected=dict(protocol_sha256=digest,policy_sha256=weight_hash,scope="operations",label=label,
                      states=[m["id"] for m in items],rows=len(cases))
        out=receipt(path,expected,lambda:foundation.run_configs(engine,model,bank,catalog,archive,cases))
        if ([(r["id"],r["future"],r["plan"]) for r in out]!=[(m["id"],f,a) for m,f,a in cases]
                or any(r["illegal"] or r["rejected"] for r in out)):
            raise ValueError("Invalid or incomplete operations-slate shard")
    print(label,len(manifest["items"]),"operations cases complete",flush=True)


def run(part):
    engine=c.direct.run.exam.full_environment()
    banks,provenance,catalog=foundation.banks(engine)
    spec,digest=protocol(engine)
    if provenance["exam"]["bank_sha256"]!=spec["bank_sha256"]:
        raise ValueError("Validation bank differs from frozen plan")
    torch.set_num_threads(2)
    if part!="parents":
        store.freeze(OUT/"seed-isolation.json",audit_seed_separation())
    manifest,archive=foundation.load_state_bank("exam",spec["operations_protocol_sha256"])
    paths={f"{s}-parent":train.parent(s) for s in train.SEEDS} if part=="parents" else weights()
    for label,(path,identity) in paths.items():
        if part=="operations" and label.endswith("-parent"):
            continue
        model=c.load_policy(path,"cuda")
        if part in ("cold","all","parents"):
            eval_cold(engine,model,banks["exam"],label,identity,digest)
        if part in ("operations","all") and not label.endswith("-parent"):
            eval_operations(engine,model,banks["exam"],catalog,label,identity,digest,manifest,archive)
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("parents","cold","operations","all"))
    run(parser.parse_args().mode)
