"""Run one 300k PPO starting-state A/B for each frozen 37.2 curriculum seed."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import build_operations_foundation37 as foundation
import scale_stage2_cold as storage
from cold_start_rollouts import season_collector
from train_stage5_pilot import CheckedFirstEpisode
from train_stage_a import run_lock
from bgagent import ppo


old, snapshot, c = storage.old, foundation.recruit, foundation.c
np, torch = foundation.np, foundation.torch
ROOT = storage.ROOT.parent / "midgame-start-ab-v1"
OUT = foundation.OUT.parent / "midgame-start-ab"
SEEDS = {19001:1_856_000_000, 29003:1_866_000_000}
BRANCHES = ("A","B")
START = 6_000_000
TARGET = 300_000
QUOTA = 10_000
COHORT = 60
COHORT_STRIDE = 64
UPDATE_STRIDE = 10_000
SEATS = tuple(range(1,8))
DEVICE = torch.device("cuda")


def sha(path):
    return storage.FINGERPRINT(path)


def read(path):
    return old.get_json(path)


def parent(seed):
    return c.direct.get_weight("original",seed,START)


def config(seed):
    base = old.stage1.TrainConfig(**read(storage.PARENT/f"seed-{seed}"/"protocol.json")["config"])
    if (base.decisions_per_iter,base.minibatch,base.epochs,base.lr,base.gamma,base.lam) != (
            QUOTA,2500,1,0.00015,1,0.995) or base.move_cost or base.level_curve or base.placement_utility:
        raise ValueError("Original PPO recipe changed")
    return replace(base, opponents="hybrid", learner_seats=(0,), snapshot_seats=SEATS, n_games=COHORT,
                   iterations=TARGET//QUOTA)


def inputs():
    engine = c.direct.run.exam.full_environment()
    banks, provenance, catalog = foundation.banks(engine)
    foundation_protocol = foundation.OUT/"protocol.json"
    locked = read(foundation_protocol)
    if provenance != locked["replay_banks"]:
        raise ValueError("Found a different recorded opponent partition")
    warm, archive = foundation.load_state_bank("warmstart",sha(foundation_protocol))
    exam, _ = foundation.load_state_bank("exam",sha(foundation_protocol))
    ids = {m["native_seed"] for m in warm["items"]}
    if (len(ids)!=60 or ids & {m["native_seed"] for m in exam["items"]}
            or not all(5 <= m["root"]["turn"] <= 9 for m in warm["items"])):
        raise ValueError("Expected the isolated 60 middle-game roots")
    if any(locked["weights"][str(s)] != parent(s)[1] for s in SEEDS):
        raise ValueError("Frozen 6M checkpoints differ from the exam baseline")
    for item in warm["items"]:
        game = archive[item["id"]]["native"]["game"]
        if any(p["previous_warband"] for p in game["players"]):
            raise ValueError("A snapshot has nonempty previous-lobby boards")
    fingerprints = [Path(__file__),Path(foundation.__file__),Path(ppo.__file__),Path(c.__file__),
                    Path(foundation.fork.__file__),Path(sys.modules[season_collector.__module__].__file__),
                    Path(sys.modules[CheckedFirstEpisode.__module__].__file__),
                    Path(sys.modules[c.RecordedSeats.__module__].__file__),
                    Path(sys.modules[c.action_filter.__module__].__file__),Path(old.__file__)]
    spec = dict(native=locked["native"], build=locked["build"], parent_budget=START,
                new_budget_per_branch=TARGET, total_new_budget=TARGET*4, branches=list(BRANCHES),
                seeds=SEEDS, configs={str(s):asdict(config(s)) for s in SEEDS}, parent_sha256=locked["weights"],
                foundation_protocol_sha256=sha(foundation_protocol), warm_manifest_sha256=sha(foundation.OUT/"warmstart-manifest.json"),
                warm_archive_sha256=warm["archive_sha256"], replay_banks=provenance,
                opponent_rule="all seven seats use the identical 185-source training replay pool and unscaled "
                              "turn-keyed native board injection in both arms. Existing boards at a restored root "
                              "stay in place. Future streams use the same keyed sampling rule.",
                mix="A: 60 fresh roots per complete cohort; B: 42 fresh and 18 restored. Paired arm seed schedule "
                    "for fresh lanes with the same cohort and lane. Choose warm lanes and distinct roots via seeded draws.",
                rng="Restore the native state and action filter; re-seed only the hidden native RNG words and "
                    "future recorded-opponent draw key per assigned warm lane.",
                optimizer="fresh AdamW in every branch; checkpoint model, optimizer, counters, and next rollout seed",
                reward="linear native terminal placement, zero intermediate rewards",
                ppo_accounting="Whole-trajectory GAE; uniform sample; origin of every action in actual optimizer "
                               "minibatches is counted even when KL stops the update.",
                scope="One short training round only; exam roots and sealed Firestone holdout excluded from training.",
                source_sha256={p.name:sha(p) for p in fingerprints})
    storage.freeze(ROOT/"protocol.json",spec)
    storage.freeze(OUT/"training-protocol.json",spec)
    return spec, banks, warm["items"], archive


class TerminalLedger(CheckedFirstEpisode):
    def __init__(self, env, cfg):
        super().__init__(env,cfg)
        self.completed = []

    def step(self, actions):
        r, d, i = super().step(actions)
        for lane in np.flatnonzero(d[::self.width]):
            slot = lane*self.width
            self.completed.append((int(lane),int(i["placement"][slot]),float(r[slot])))
        return r,d,i


def assign(count, cohort_seed, arm, items):
    if arm == "A":
        return {}
    rng = np.random.default_rng(foundation.keyed("warm-train","assignment",cohort_seed))
    n = count*3//10
    lanes = sorted(rng.choice(count,n,replace=False).tolist())
    chosen = rng.choice(len(items),n,replace=False)
    return {lane:items[idx] for lane,idx in zip(lanes,chosen,strict=True)}


def restore_roots(collector, assigned, archive, epoch_seed):
    env, seats, filt = collector.env,collector.library_seats,collector.filter
    for lane,item in assigned.items():
        seal = foundation.fork.rerandomized_data(archive[item["id"]],item,0)
        native = dict(seal["native"])
        game = dict(native["game"])
        game["rng"] = {"s":[foundation.keyed("training",epoch_seed,lane,"native",i) for i in range(4)]}
        native["game"] = game
        seal.update(native=native,sampler_seed=foundation.keyed("training",epoch_seed,lane,"opponents"))
        seats.original_halls[lane] = seal["logical_hall"]
        seats.draw_seeds[lane] = seal["sampler_seed"]
        foundation.fork.install(env,lane,seal,seats,filt)
    check = env.observe()
    for lane,item in assigned.items():
        slot = lane*c.WIDTH
        f,cards,legal = (check[k][slot] for k in ("features","cards","action_mask"))
        mask = filt.apply(f[None,:],legal[None,:],np.array([slot]))[0]
        actual = [c.array_sha(x) for x in (f,cards,legal,mask)]
        expected = [item[k] for k in ("feature_sha256","cards_sha256","native_mask_sha256","effective_mask_sha256")]
        if not check["ready"][slot] or actual != expected:
            raise ValueError(f"Training loader did not restore visible state of {item['id']}")
    collector.obs = check
    return check


def one_cohort(arm,model,cfg,bank,items,archive,base):
    local = replace(cfg,seed=base,decisions_per_iter=sys.maxsize)
    collector = season_collector(local,DEVICE)
    collector.env = TerminalLedger(collector.env,local)
    collector.library_seats = c.MappedSeats(collector.env,bank,list(range(local.n_games)),[base]*local.n_games)
    collector.filter = c.action_filter(model,collector.env.n_slots)
    if tuple(collector.env.controlled)!=(0,*SEATS) or not np.array_equal(
            np.flatnonzero(collector.learner),np.arange(0,collector.env.n_slots,c.WIDTH)):
        raise ValueError("Train learner and recorded seats changed")
    assigned = assign(local.n_games,base,arm,items)
    first = restore_roots(collector,assigned,archive,base)
    starts = {int(lane): (ppo.store_features(first["features"][lane*c.WIDTH]),
                          first["cards"][lane*c.WIDTH].copy()) for lane in assigned}
    episodes,_ = collector.collect(model)
    ledger = collector.env.completed
    if (len(episodes)!=local.n_games or len(ledger)!=len(episodes) or collector.env.active.any()
            or any(collector.open) or collector.rejected or collector.dropped or collector.n_forced):
        raise ValueError("Some learner trajectories are unfinished, rejected or forced")
    if sum(len(s) for s,_ in episodes)!=collector.n_actions or len({l for l,_,_ in ledger})!=local.n_games:
        raise ValueError("A completed trajectory is missing from the learner ledger")
    coverage = {"cold":Counter(),"warm":Counter()}
    warm_items, warm_families, warm_tiers = Counter(),Counter(),Counter()
    flags = []
    sample_hash=hashlib.sha256()
    for (steps,rank),(lane,native_rank,reward) in zip(episodes,ledger,strict=True):
        if (not steps or not 1<=rank<=8 or rank!=native_rank or not np.isclose(reward,ppo.linear_reward(rank))
                or not np.isclose(steps[-1][6],reward) or any(s[6] or s[7] for s in steps[:-1]) or steps[-1][7]):
            raise ValueError("PPO's completed episode disagrees with the native terminal reward")
        item = assigned.get(lane)
        if item:
            sf,sc = starts[lane]
            if not np.array_equal(steps[0][0],sf) or not np.array_equal(steps[0][1],sc):
                raise ValueError("Collector's first warm observation disagrees with restored state")
            warm_items[item["id"]]+=1
            warm_families[item["family"]]+=1
            warm_tiers[item["root"]["tier"]]+=1
        origin = "warm" if item else "cold"
        d=coverage[origin]
        d["starts"]+=1
        d["collected"]+=len(steps)
        d["rank_"+str(rank)]+=1
        d["voluntary_upgrade"]+=any(s[3]==3 for s in steps)
        d["tier3_reached"]+=any(float(s[0][10])>=0.49 for s in steps)
        flags.append(np.full(len(steps),bool(item),bool))
        sample_hash.update(c.canonical([lane,rank,[s[3] for s in steps],item["id"] if item else None]))
    injections=sum(len(v) for v in collector.library_seats.given.values())
    if not injections:
        raise ValueError("No recorded opponents injected")
    return episodes,np.concatenate(flags),coverage,warm_items,warm_families,warm_tiers,injections,sample_hash.hexdigest()


def multi_collect(arm,model,cfg,bank,items,archive,start,quota):
    episodes, flags = [], []
    coverage = {"cold":Counter(),"warm":Counter()}
    keys,families,tiers = Counter(),Counter(),Counter()
    total = injections = 0
    cohort = 0
    model.eval()
    while total < quota:
        base = start+cohort*COHORT_STRIDE
        if base+cfg.n_games > start+UPDATE_STRIDE:
            raise ValueError("Reached the end of the update seed window")
        rows,subset,counters,k,f,t,n,_ = one_cohort(arm,model,cfg,bank,items,archive,base)
        episodes.extend(rows)
        flags.append(subset)
        total+=len(subset)
        for role in coverage:
            coverage[role].update(counters[role])
        keys.update(k)
        families.update(f)
        tiers.update(t)
        injections+=n
        cohort+=1
    return episodes,np.concatenate(flags),coverage,keys,families,tiers,injections,cohort


def update(arm,model,optimizer,cfg,bank,items,archive,start,quota):
    t0 = time.monotonic()
    old.stage1.set_seed(start)
    episodes,origin,counts,keys,families,tiers,injections,cohorts = multi_collect(
        arm,model,cfg,bank,items,archive,start,quota)
    batch = ppo.build_batch(episodes,cfg.gamma,cfg.lam)
    del episodes
    if (len(batch["act"])!=len(origin) or not np.all(batch["mask"][np.arange(len(origin)),batch["act"]])
            or not np.all(batch["train_pi"]==1)):
        raise ValueError("Unexpected action or origin in PPO batch")
    selected = np.random.default_rng(start).choice(len(origin),quota,replace=False)
    batch={k:v[selected] for k,v in batch.items()}
    perms=[]
    orig_randperm=torch.randperm

    def record_order(*args, **kwargs):
        p=orig_randperm(*args,**kwargs)
        perms.append(p.detach().cpu().numpy().copy())
        return p

    model.train()
    t_sample = time.monotonic()-t0
    with patch.object(torch,"randperm",record_order):
        metrics=ppo.ppo_update(model,optimizer,batch,cfg,DEVICE)
    used=metrics["updates"]*cfg.minibatch
    if (cfg.epochs!=1 or len(perms)!=1 or len(perms[0])!=quota or metrics["skipped"] or not 0<used<=quota
            or not all(np.isfinite(v) for v in metrics.values())):
        raise ValueError("Cannot reconcile the actual PPO optimizer minibatches")
    warm_mask=origin[selected[perms[0][:used]]]
    for label,membership in (("warm",warm_mask),("cold",~warm_mask)):
        counts[label]["ppo_used"]=int(membership.sum())
        counts[label]["ppo_tier3_plus"]=int(np.sum(membership & (batch["feats"][perms[0][:used],10]>=0.49)))
    games=sum(q["starts"] for q in counts.values())
    return dict(seed=start,quota=quota,used=used,collected=len(origin),games=games,cohorts=cohorts,origins=counts,
                warm_items=keys,warm_families=families,warm_root_tiers=tiers,injections=injections,ppo=metrics,
                sample_seconds=t_sample,total_seconds=time.monotonic()-t0)


class Branch:
    def __init__(self,arm,seed,spec,bank,items,archive):
        self.arm,self.seed,self.spec=arm,seed,spec
        self.cfg,self.data=config(seed),(bank,items,archive)
        self.path=ROOT/arm/f"seed-{seed}"
        self.path.mkdir(parents=True,exist_ok=True)
        self.identity=old.hash_json([spec,arm,seed])
        path,self.parent_sha=parent(seed)
        self.model=c.load_policy(path,"cuda")
        self.optimizer=old.adamw(self.model,self.cfg)
        self.state=dict(iteration=0,ppo_decisions=0,collected_decisions=0,games=0,
                        optimizer_steps=0,next_rollout_seed=SEEDS[seed],active_seconds=0)
        self.restored=None
        receipts=sorted(self.path.glob("gen-*.json"),reverse=True)
        for receipt in receipts:
            try:
                meta=read(receipt)
                if meta["identity"]!=self.identity:
                    raise RuntimeError("Branch identity mismatch")
                old.expect_sha(receipt.with_suffix(".pt"),meta["sha256"])
            except (OSError,ValueError,KeyError):
                continue
            obj=torch.load(receipt.with_suffix(".pt"),map_location="cpu",weights_only=True,mmap=True)
            if (obj["identity"]!=self.identity or obj["parent_sha256"]!=self.parent_sha
                    or obj["ppo_decisions"]!=START+meta["added_ppo"] or obj["status"]["ppo_decisions"]!=meta["added_ppo"]):
                raise ValueError("Checkpoint lineage or budget mismatch")
            self.model.load_state_dict(obj["model"])
            self.optimizer.load_state_dict(obj["optimizer"])
            self.state=obj["status"]
            self.restored=meta
            break
        if receipts and self.restored is None:
            raise ValueError("No intact recoverable generation")
        self.validate()
        self.publish()

    def validate(self):
        s=self.state
        if (s["next_rollout_seed"]!=SEEDS[self.seed]+UPDATE_STRIDE*s["iteration"]
                or s["ppo_decisions"]!=self.cfg.minibatch*s["optimizer_steps"]
                or not 0<=s["ppo_decisions"]<=TARGET or self.optimizer.param_groups[0]["lr"]!=self.cfg.lr):
            raise ValueError("Sampler, PPO count or learning rate mismatch")
        if s["optimizer_steps"] and int(self.optimizer.state[self.model.card.projection]["step"])!=s["optimizer_steps"]:
            raise ValueError("AdamW did not restore its update count")

    def publish(self):
        s=self.state
        progress=dict(arm=self.arm,seed=self.seed,target=TARGET,parent_sha256=self.parent_sha,
                      **{k:v for k,v in s.items() if k!="last_update"})
        storage.save_json(self.path/"progress.json",progress)
        storage.save_json(OUT/f"{self.arm}-{self.seed}-progress.json",progress)
        if s["iteration"]:
            storage.save_json(self.path/"updates"/f'{s["iteration"]:05d}.json',s["last_update"])
        if s["ppo_decisions"]==TARGET:
            path=self.path/f"policy-{START+TARGET}.pt"
            if not path.exists():
                storage.durable(path,lambda f:torch.save(old.stage1.policy_blob(self.model,START+TARGET),f))
            disk=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
            if disk["ppo_decisions"]!=START+TARGET or any(not torch.equal(t.detach().cpu(),disk["model"][k])
                                                        for k,t in self.model.state_dict().items()):
                raise ValueError("Published weights disagree with the final checkpoint")
            final=dict(arm=self.arm,seed=self.seed,added_ppo=TARGET,cumulative_ppo=START+TARGET,
                       policy_sha256=sha(path),parent_sha256=self.parent_sha,identity=self.identity)
            storage.freeze(self.path/"final.json",final)
            storage.freeze(OUT/f"{self.arm}-{self.seed}-final.json",final)

    def advance(self,cap):
        s=self.state
        row=update(self.arm,self.model,self.optimizer,self.cfg,*self.data,s["next_rollout_seed"],
                   min(QUOTA,cap-s["ppo_decisions"]))
        self.state=dict(iteration=s["iteration"]+1,ppo_decisions=s["ppo_decisions"]+row["used"],
                        collected_decisions=s["collected_decisions"]+row["collected"],games=s["games"]+row["games"],
                        optimizer_steps=s["optimizer_steps"]+row["ppo"]["updates"],
                        next_rollout_seed=s["next_rollout_seed"]+UPDATE_STRIDE,
                        active_seconds=s["active_seconds"]+row["total_seconds"],last_update=row)
        self.validate()
        path=self.path/f'gen-{self.state["iteration"]:05d}.pt'
        blob=dict(**old.stage1.policy_blob(self.model,START+self.state["ppo_decisions"]),
                  optimizer=self.optimizer.state_dict(),status=self.state,identity=self.identity,parent_sha256=self.parent_sha)
        storage.durable(path,lambda f:torch.save(blob,f))
        storage.save_json(path.with_suffix(".json"),dict(sha256=sha(path),identity=self.identity,
                                                       added_ppo=self.state["ppo_decisions"]))
        self.publish()
        for stale in sorted(self.path.glob("gen-*.json"),reverse=True)[2:]:
            stale.unlink()
            stale.with_suffix(".pt").unlink(missing_ok=True)
        n=row["origins"]["warm"]["ppo_used"]
        print(f"{self.arm}/{self.seed}: {self.state['ppo_decisions']:,} PPO, warm {n}/{row['used']}, "
              f"{row['used']/row['total_seconds']:.0f}/s",flush=True)


def smoke(spec,bank,items,archive):
    results={}
    for seed in SEEDS:
        model=c.load_policy(parent(seed)[0],"cuda")
        cfg=replace(config(seed),n_games=10)
        for arm in BRANCHES:
            test_seed=SEEDS[seed]-20_000
            old.stage1.set_seed(test_seed)
            result=one_cohort(arm,model,cfg,bank,items,archive,test_seed)
            _,_,coverage,keys,_,tiers,inject,trace=result
            expected=3 if arm=="B" else 0
            if coverage["warm"]["starts"]!=expected or coverage["cold"]["starts"]!=10-expected:
                raise ValueError("Incorrect cold/midgame cohort mix")
            results[f"{arm}-{seed}"]=dict(coverage=coverage,warm_items=keys,warm_tiers=tiers,trace_sha256=trace,
                                         injected_seat_turns=inject,illegal=0,rejected=0,terminal_reward_verified=True)
            print("Checked sampler",arm,seed,flush=True)
        del model
    storage.freeze(OUT/"sampler-smoke.json",dict(protocol_sha256=old.hash_json(spec),results=results))


def run(mode):
    ROOT.mkdir(parents=True,exist_ok=True)
    with run_lock(ROOT),run_lock(storage.PARENT/"supervisor"):
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.78)
        spec,banks,items,archive=inputs()
        bank=banks["warmstart"]
        if mode=="smoke":
            smoke(spec,bank,items,archive)
            return
        if not (OUT/"sampler-smoke.json").exists():
            raise ValueError("Missing sampler smoke")
        arms=[Branch(a,s,spec,bank,items,archive) for s in SEEDS for a in BRANCHES]
        if mode=="resume-check":
            proof={}
            for a in arms:
                if not a.restored or a.state["ppo_decisions"]!=QUOTA:
                    raise ValueError("Probe did not restore exactly one 10k decision boundary")
                proof[f"{a.arm}-{a.seed}"]=dict(checkpoint=a.restored, pid=os.getpid(),
                    optimizer_steps=a.state["optimizer_steps"], next_rollout_seed=a.state["next_rollout_seed"])
            storage.freeze(OUT/"resume-check.json",proof)
            print("Restored all four weights, AdamW states, sampler counters and budgets in a new process.",flush=True)
            return
        if mode=="train" and not (OUT/"resume-check.json").exists():
            raise ValueError("Missing 10k cross-process resume verification")
        cap=QUOTA if mode=="probe" else TARGET
        while not (ROOT/"pause.requested").exists():
            ready=[a for a in arms if a.state["ppo_decisions"]<cap]
            if not ready:
                break
            arm=min(ready,key=lambda a:(a.state["ppo_decisions"],a.seed,a.arm))
            storage.save_json(ROOT/"state.json",dict(state="training",phase=mode,pid=os.getpid(),arm=arm.arm,
                seed=arm.seed,from_ppo=arm.state["ppo_decisions"],utc=storage.now()))
            arm.advance(cap)
        counts={f"{a.arm}-{a.seed}":a.state["ppo_decisions"] for a in arms}
        state="checkpoint" if mode=="probe" else "training_complete"
        if any(n!=cap for n in counts.values()):
            state="paused"
        storage.save_json(ROOT/"state.json",dict(state=state,counts=counts,utc=storage.now()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("smoke","probe","resume-check","train"))
    run(cli.parse_args().mode)
