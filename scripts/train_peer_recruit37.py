"""Train the same anchored recruit PPO on alternating peer and seven-recorded-opponent games."""
from dataclasses import asdict
from pathlib import Path
import time
from unittest.mock import patch

import peer_recruit_cohort37 as peers

base = peers.training
np, torch, mix, store, train = base.np, base.torch, base.mix, base.store, base.train
OUT = peers.OUT
RUN = base.RUN.parent / "peer-recruit-v1"
NAMESPACES = {19001:1_061_000_000, 29003:1_071_000_000}
CHECKPOINTS = base.CHECK


def update(net, anchor, opt, cfg, pools, key, iteration, quota):
    # Two matched budgets per four updates. The recorded half alternates the
    # entire bank and a rotating disjoint training group, just like the control.
    peer = iteration % 4 in (0, 1)
    field = 0 if iteration % 4 == 3 else 1 + ((iteration-2)//4) % 6
    original = mix.cohort

    def cohort(model, config, seats, unused_pool, seed):
        if peer:
            return peers.collect(model, config, seed, n_games=8)
        return original(model, config, seats, pools[field], seed)

    with patch.object(mix, "cohort", cohort):
        row = base.update(net, anchor, opt, cfg, pools, key, iteration, quota)
    row.update(field=None if peer else field, roster="eight_policy_seats" if peer else "seven_recorded_seats")
    return row


def main(smoke=False):
    OUT.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN), mix.research.run_lock(store.PARENT / "supervisor"):
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.55)
        engine, bank, catalog, parents, ref = train.field.inputs()
        raw = mix.read(base.c.direct.pilot.DATA / "banks/train.json")
        prior = base.donor.war.Composition(catalog, raw)
        pools, groups = mix.fields(bank, raw)
        head = mix.read(base.donor.HEAD)
        train.old.expect_sha(Path(head["path"]), head["sha256"])
        w = mix.read(base.donor.ANCHOR)["weights"]
        def make():
            return base.Composed(base.c.load_policy(head["path"], "cuda"), prior, w)
        anchor = make().eval().requires_grad_(False)
        configs = {s:base.config(s) for s in NAMESPACES}
        protocol = OUT / "protocol.json"
        store.freeze(protocol, dict(seeds=NAMESPACES, native=engine.build_info()["source_hash"],
            train_bank=ref["replay_banks"]["warmstart"], groups=groups, head=head,
            composition=train.sha(base.donor.ANCHOR), donor_control=train.sha(base.PROTOCOL),
            code={p.name:train.sha(p) for p in (Path(__file__), Path(peers.__file__), Path(base.__file__),
                     Path(mix.__file__), Path(train.ppo.__file__), Path(base.donor.war.__file__))},
            configs={s:asdict(v) for s,v in configs.items()}, original_parents={s:h for s,(_,h) in parents.items()},
            checkpoints=CHECKPOINTS, temperature=base.TEMPERATURE, utility=base.REWARD,
            training="Use the anchored PPO weights, optimizer, KL, temperature, native full rules, terminal utility and collection precision. For update number modulo 4 equal to 1 or 0 all eight actual seats independently sample the current shared policy. All eight trajectories terminate in episode zero. The other updates train seat zero against seven unscaled recorded opponents, alternating source groups and the full bank. No weak scripted seats.",
            learning_signal="A peer lobby gives one champion and seven alternatives under actual shared native shopping/combat dynamics. This supplies natural whole trajectories; the champion need not have played optimally. Peer win rate is controlled by design and cannot be evidence of improvement.",
            evaluation="Always seven normal unscaled recorded opponents. All checkpoint results vs both original parents and shared donor. Matched-budget comparison to ordinary anchored PPO at jointly completed milestones. Both paid and above own parent with pooled gain >=.10 to enter 40-source development. Original promotion rules apply."))
        identity = train.sha(protocol)
        if smoke:
            net = make()
            cfg = configs[19001]
            opt = train.old.adamw(net,cfg)
            row = update(net,anchor,opt,cfg,pools,1_102_000_000,1,cfg.minibatch)
            if not row["natural_first_place_decisions"] or not row["paid"] or not row["tier3_plus"]:
                raise ValueError("Self-play winner and investment trajectories did not enter optimization")
            if torch.equal(net.backbone.h_type.weight,anchor.backbone.h_type.weight):
                raise ValueError("No change in the actor after a real peer update")
            store.freeze(OUT/"optimizer-smoke.json",dict(source="engineering self-play only",**row))
            return
        branches = {}
        for s,cfg in configs.items():
            net = make()
            opt = train.old.adamw(net,cfg)
            path = RUN / str(s) / "progress.json"
            state = mix.read(path) if path.exists() else dict(used=0,iteration=0)
            if state["used"]:
                if state["identity"] != identity:
                    raise ValueError("Incompatible peer training version")
                ck = Path(state["resume"])
                train.old.expect_sha(ck,state["sha256"])
                saved = torch.load(ck,map_location="cpu",weights_only=True,mmap=True)
                if (saved["used"],saved["iteration"]) != (state["used"],state["iteration"]):
                    raise ValueError("Peer recovery counters differ")
                net.backbone.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
            branches[s] = (net,opt,state)
        while not (mix.research.RUN/"pause.requested").exists() and not (OUT/"retired.json").exists():
            for s,(net,_,state) in branches.items():
                if state["used"] in CHECKPOINTS:
                    with patch.object(base,"OUT",OUT):
                        if not base.evaluate(engine,bank,net.eval(),s,state["used"]):
                            return
            pending = [s for s in branches if branches[s][2]["used"] < CHECKPOINTS[-1]]
            if not pending:
                store.freeze(OUT/"completed.json",dict(totals={s:branches[s][2]["used"] for s in branches}))
                return
            s = min(pending,key=lambda j:branches[j][2]["used"])
            net,opt,state = branches[s]
            i = state["iteration"]+1
            key = NAMESPACES[s]+10000*(i-1)
            quota = min(train.QUOTA,next(x for x in CHECKPOINTS if x>state["used"])-state["used"])
            tic = time.monotonic()
            row = update(net,anchor,opt,configs[s],pools,key,i,quota)
            used = state["used"]+row["effective"]
            ck = RUN/str(s)/f"resume-{i%2}.pt"
            store.durable(ck,lambda f:torch.save(dict(model=net.backbone.state_dict(),optimizer=opt.state_dict(),used=used,iteration=i),f))
            if used in CHECKPOINTS:
                policy = RUN/str(s)/f"policy-{used}.pt"
                store.durable(policy,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+used),f))
                store.freeze(OUT/f"weight-{s}-{used}.json",dict(path=str(policy),sha256=train.sha(policy),
                    required_composition_sha=train.sha(base.donor.ANCHOR),temperature=base.TEMPERATURE))
            row.update(seed=s,iteration=i,total=used,key=key,seconds=time.monotonic()-tic)
            store.save_json(OUT/str(s)/f"update-{i:05d}.json",row)
            state.update(used=used,iteration=i,next_key=key+10000,identity=identity,resume=str(ck),sha256=train.sha(ck))
            store.save_json(RUN/str(s)/"progress.json",state)
            print(s,used,row["roster"],"paid",row["paid"],"first-place decisions",row["natural_first_place_decisions"],flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
