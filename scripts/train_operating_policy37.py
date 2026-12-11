"""Train the first normal-start policy exploration experiment and resume its committed updates."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import math
import os
import time
from unittest.mock import patch

import train_focused_operations37 as train
from curriculum37_model import TYPE_GROUPS
from train_stage_a import run_lock

np, torch, store = train.np, train.torch, train.storage
OUT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/policy-research"
RUN = Path("E:/TavernGym-runs/policy-research/buy-head-v1")
SEEDS = {19001: 1570000000, 29003: 1580000000}
MILESTONES = (0, 50000, 100000, 250000)
CONFIG = "buy-head-v1"


def progress(seed):
    return RUN / str(seed) / "progress.json"


def seed_status(seed):
    return train.base.read(progress(seed)) if progress(seed).is_file() else {}


def configuration(seed):
    return replace(train.base.config(seed), lr=5e-5, lr_final=5e-5)


def initialize(model):
    buy = next(i for i, (start, end) in enumerate(TYPE_GROUPS) if start <= 8 < end)
    up = TYPE_GROUPS.index((3, 4))
    with torch.no_grad():
        model.h_type.weight[up].copy_(model.h_type.weight[buy])
        model.h_type.bias[up].copy_(model.h_type.bias[buy] - math.log(4))
    assert torch.equal(model.h_type.weight[up], model.h_type.weight[buy])


def update(model, optimizer, cfg, bank, start, quota):
    train.old.stage1.set_seed(start)
    device = torch.device("cuda")
    episodes, _, _, _, injected, traces = train.sample("A", model, cfg, device, bank, {}, {}, start, quota)
    batch = train.ppo.build_batch(episodes, cfg.gamma, cfg.lam)
    ranks = [rank for steps, rank in episodes]
    if not batch["train_pi"].all() or not batch["mask"][np.arange(len(batch["act"])), batch["act"]].all():
        raise ValueError("Forced or unsupported learner action")
    indices = np.random.default_rng(start).choice(len(batch["act"]), quota, replace=False)
    sample = {k: v[indices] for k, v in batch.items()}
    order = []
    randperm = torch.randperm

    def remember(*args, **kwargs):
        result = randperm(*args, **kwargs)
        order.append(result.cpu().numpy())
        return result

    model.train()
    with patch.object(torch, "randperm", remember):
        metrics = train.ppo.ppo_update(model, optimizer, sample, cfg, device)
    used = int(metrics["updates"])*cfg.minibatch
    if len(order) != 1 or metrics["skipped"] or not 0 < used <= quota or not np.isfinite(list(metrics.values())).all():
        raise ValueError("Incomplete or nonfinite native PPO update")
    def exposure(data, idx):
        act = data["act"][idx]
        feat = data["feats"][idx]
        price = np.rint(feat[:, 11]*10)
        return dict(decisions=len(act), paid=int(((act==3) & (price>0)).sum()),
                    free=int(((act==3) & (price==0)).sum()), paid_legal=int((data["mask"][idx,3] & (price>0)).sum()),
                    tier3_plus=int((feat[:,10] >= .49).sum()))
    return dict(rollout_seed=start, sampling="stochastic", collected=exposure(batch, slice(None)),
                optimized=exposure(sample, order[0][:used]), terminal_games=len(ranks), rank_hist=np.bincount(ranks,minlength=9)[1:].tolist(),
                PPO=metrics, opponent_injections=injected, trajectory_hashes=traces)


def save_policy(model, seed, used):
    path = RUN / str(seed) / f"policy-{used}.pt"
    if not path.exists():
        store.durable(path, lambda stream: torch.save(train.old.stage1.policy_blob(model, train.START+used), stream))
    store.freeze(OUT / CONFIG / f"weight-{seed}-{used}.json", dict(path=str(path), sha256=train.sha(path)))


def run():
    RUN.mkdir(parents=True, exist_ok=True)
    with run_lock(RUN), run_lock(store.PARENT / "supervisor"):
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.78)
        engine, bank, _, parents, ref = train.field.inputs()
        deps = [Path(__file__), Path(train.__file__), Path(train.ppo.__file__), Path(train.base.__file__),
                Path(train.c.__file__), Path(train.c.load_policy.__code__.co_filename),
                Path(train.base.season_collector.__code__.co_filename)]
        protocol = dict(experiment=CONFIG, parents={str(s): h for s, (_,h) in parents.items()},
                        source_hashes={p.name:train.sha(p) for p in deps}, native=engine.build_info()["source_hash"],
                        bank=ref["replay_banks"]["warmstart"], initial="upgrade type row = buy type row minus log(4) in bias; all weights trainable",
                        schedule=SEEDS, update_seed_stride=train.UPDATE_STRIDE,
                        checkpoints=MILESTONES, configs={s:asdict(configuration(s)) for s in SEEDS},
                        objective="normal cold starts, unmodified linear terminal rank utility, full-episode on-policy PPO",
                        evaluation="see RESEARCH.zh-CN.md; all first-cycle checkpoints development only")
        store.freeze(OUT / CONFIG / "protocol.json", protocol)
        identity = train.sha(OUT / CONFIG / "protocol.json")
        branches = {}
        for seed in SEEDS:
            cfg = configuration(seed)
            model = train.c.load_policy(parents[seed][0], "cuda")
            optimizer = train.old.adamw(model,cfg)
            meta = seed_status(seed)
            if meta:
                if meta["identity"] != identity:
                    raise ValueError("Resume protocol mismatch")
                path = Path(meta["resume"])
                train.old.expect_sha(path, meta["resume_sha256"])
                blob = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                model.load_state_dict(blob["model"])
                optimizer.load_state_dict(blob["optimizer"])
                if blob["iteration"] != meta["iteration"] or blob["used"] != meta["used"]:
                    raise ValueError("Checkpoint ledger mismatch")
            else:
                initialize(model)
                meta = dict(used=0, iteration=0)
            if meta["used"] in MILESTONES:
                save_policy(model, seed, meta["used"])
            branches[seed] = (model, optimizer, cfg, meta)
        while not (RUN/"pause.requested").exists():
            remaining = [s for s in SEEDS if branches[s][3]["used"] < MILESTONES[-1]]
            if not remaining:
                break
            seed = min(remaining, key=lambda s: branches[s][3]["used"])
            model, optimizer, cfg, meta = branches[seed]
            i = meta["iteration"]
            start = SEEDS[seed]+train.UPDATE_STRIDE*i
            quota = min(train.QUOTA, next(x for x in MILESTONES if x > meta["used"])-meta["used"])
            store.save_json(RUN/"status.json",dict(state="training",pid=os.getpid(),seed=seed,update=i+1,utc=store.now()))
            tick = time.monotonic()
            row = update(model, optimizer, cfg, bank, start, quota)
            used = meta["used"] + row["optimized"]["decisions"]
            dest = RUN / str(seed) / f"resume-{(i+1)%2}.pt"
            store.durable(dest,lambda stream: torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                          used=used,iteration=i+1),stream))
            row.update(seconds=time.monotonic()-tick,seed=seed,iteration=i+1,used=used)
            store.save_json(OUT/CONFIG/str(seed)/f"update-{i+1:05}.json",row)
            meta.update(identity=identity, used=used, iteration=i+1, next_rollout_seed=start+train.UPDATE_STRIDE,
                        resume=str(dest),resume_sha256=train.sha(dest), utc=store.now())
            store.save_json(progress(seed), meta)
            if used in MILESTONES:
                save_policy(model,seed,used)
            print(f"{seed}: {used:,} effective, paid minibatch {row['optimized']['paid']}, {row['seconds']:.1f}s",flush=True)
        state = "paused" if (RUN/"pause.requested").exists() else "completed"
        store.save_json(RUN/"status.json",dict(state=state,utc=store.now(),pid=os.getpid()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train","status","pause","resume"])
    args = parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    if args.mode=="status":
        print((RUN/"status.json").read_text() if (RUN/"status.json").exists() else "not started")
        for s in SEEDS:
            print(s,seed_status(s))
    elif args.mode=="pause":
        (RUN/"pause.requested").touch()
    else:
        if args.mode=="resume":
            (RUN/"pause.requested").unlink(missing_ok=True)
        run()
