"""Full-network PPO from two policies that already reach high tavern tiers autonomously."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time
from unittest.mock import patch

import train_anchored_recruit37 as base
import train_opening_economy37 as opening
import evaluate_operating_donor37 as compare

mix, c, torch, np, train, store = base.mix, base.c, base.torch, base.np, base.train, base.store
OUT = mix.research.OUT / "economic-residual-v1"
RUN = base.RUN.parent / "economic-residual-v1"
KEYS = {19001: 565_000_000, 29003: 583_000_000}
CHECK = (100_000, 400_000, 1_200_000)


class Residual(torch.nn.Module):
    def __init__(self, fixed, expert, backbone=None):
        super().__init__()
        self.fixed = fixed
        self.expert = expert
        self.backbone = backbone
        self.cfg = fixed.cfg

    def train(self, mode=True):
        super().train(mode)
        self.fixed.eval()
        return self

    def forward(self, feats, cards, mask, combat=False):
        with torch.no_grad():
            original, value, place = self.fixed(feats, cards, mask, combat=combat)
            f = feats.detach().float().cpu().numpy()
            economic = self.expert(f, cards.detach().cpu().numpy(), original.float().cpu().numpy(),
                                   np.arange(len(f)))
            scores = torch.from_numpy(economic).to(original.device)
        if self.backbone is not None:
            current, value, place = self.backbone(feats, cards, mask, combat=combat)
            delta = current.masked_fill(~mask, 0.) - original.masked_fill(~mask, 0.)
            scores = scores + delta
        return scores / base.TEMPERATURE, value, place


def build(catalog, raw, seed, fixed, path=None):
    prior = base.donor.war.Composition(catalog, raw)
    expert = opening.econ.Economy(prior, mix.read(base.donor.ANCHOR)["weights"],
        mix.read(opening.OUT/"training-source-timing.json")["median_first_observed_turn"],
        mix.read(opening.OUT/str(seed)/"gen-024.json")["params"])
    backbone = c.load_policy(path, "cuda") if path else None
    return Residual(fixed, expert, backbone)


def evaluate(engine, bank, net, seed, used):
    with patch.object(base, "OUT", OUT):
        if not base.evaluate(engine, bank, net.eval(), seed, used):
            return False
    dest = OUT/"dev"/f"{used}-{seed}"
    refs = {"economic_initial": opening.OUT/"dev"/f"24-{seed}"}
    for prefix, folder in [("anchored", base.OUT), ("peer", mix.research.OUT/"peer-recruit-v1")]:
        root = folder/"dev"/f"{used}-{seed}"
        if (root/"metrics.json").exists():
            refs[prefix] = root
    def rows(folder):
        return [c.read_gz(folder/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
    tests = rows(dest)
    result = {k:compare.interval(compare.compare(tests, rows(path), False)) for k,path in refs.items()}
    store.freeze(dest/"starting-policy-and-controls.json", dict(paired=result,
        columns=["rank_gain","first_delta","top4_delta","eighth_delta"]))
    return True


def main(smoke):
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(RUN), mix.research.run_lock(store.PARENT/"supervisor"):
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.50)
        engine, bank, catalog, parents, ref = train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools, groups = mix.fields(bank, raw)
        head = mix.read(base.donor.HEAD)
        train.old.expect_sha(Path(head["path"]), head["sha256"])
        fixed = c.load_policy(head["path"], "cuda").eval().requires_grad_(False)
        configs = {s:replace(base.config(s), lr=4e-5, lr_final=4e-5) for s in KEYS}
        protocol = OUT/"protocol.json"
        store.freeze(protocol, dict(seeds=KEYS, checkpoints=CHECK, bank=ref["replay_banks"]["warmstart"],
            groups=groups, head=head, raw_rank_utility=base.REWARD, temperature=base.TEMPERATURE,
            engine=engine.build_info()["source_hash"], original_parents={s:d for s,(_,d) in parents.items()},
            composition=train.sha(base.donor.ANCHOR),timing=train.sha(opening.OUT/"training-source-timing.json"),
            economic={s:train.sha(opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            code={p.name:train.sha(p) for p in [Path(__file__),Path(base.__file__),Path(opening.econ.__file__),
                 Path(mix.__file__),Path(train.ppo.__file__),Path(base.donor.war.__file__)]},
            configs={s:asdict(cfg) for s,cfg in configs.items()},
            hypothesis="Earlier independently optimized investment policies reach tiers 4/5 with actual payments and new shops, but the 19-parameter family has few ways to manage cards or targets. Start each entire network at its own measured Gen24 policy, then learn all 245 action scores from normal full games. All legal paid or stay choices, every entity target and later deployment remain trainable. Higher PPO learning rate than the peer experiment whose median trust-region KL was below 0.00008; this is a combined method change, not a learning-rate attribution.",
            architecture="Frozen neural forward and published economic scoring yield initial logits. Add current full-network logits minus frozen raw logits on legal actions. Both backbones receive the same public state and native/filtered legal mask. Two neural passes and cheap public economic features per deployment decision. Frozen critic is not used by the actor. Initialize current backbone at identical weights and verify exact native action parity.",
            learning="Normal cold starts against seven full-strength training-only recorded seats; no forced actions or guiding curriculum. New native streams for each training seed, complete trajectory, original official placement utility normalized by 1.60, no shaping. GAE, action sampling and clipped PPO with fixed-initial-policy KL as in anchored training, lr=4e-5. Save full learned weights and separate required economic head identity; each update/checkpoint is durable.",
            decision="Evaluate both on the fixed 192 training-bank ordinary games. Compare both original parents, older common composition donor, each seed's actual economic starting policy, and matching peer/anchored budgets when present. Enter 40-source development only when both paid, both gain over own original parent, mean >=.10 and both also improve over their actual Gen24 start. Proceed past 400k only on fresh, pre-registered development evidence; no selected result is independent final confirmation."))
        identity = train.sha(protocol)
        if smoke and (OUT/"optimizer-smoke.json").exists():
            return
        branches = {}
        for s, cfg in configs.items():
            net = build(catalog,raw,s,fixed,head["path"])
            anchor = Residual(fixed,net.expert).eval()
            opt = train.old.adamw(net.backbone,cfg)
            if smoke:
                k = mix.DEV_BLOCKS[0]
                *_, rr = mix.games.rollout(engine,bank,net.eval(),k,32,trace=True)
                archived = c.read_gz(opening.OUT/"dev"/f"24-{s}"/f"{k}.json.gz")
                if any((a["native_seed"],a["actions"],a["placement"]) != (b["native_seed"],b["actions"],b["placement"])
                       for a,b in zip(rr,archived,strict=True)):
                    raise ValueError("Initial policy differs from original complete Gen24 action tape")
                row = base.update(net,anchor,opt,cfg,pools,KEYS[s]-24000,1,cfg.minibatch)
                if (not row["paid"] or not row["tier3_plus"] or torch.equal(net.backbone.h_type.weight,fixed.h_type.weight)
                        or not torch.isfinite(net.backbone.h_type.weight).all()):
                    raise ValueError("Missing autonomous paid/high-tier learning or actor update")
                branches[s] = dict(exact_greedy_terminal_games=32, update=row)
                continue
            if mix.read(OUT/"optimizer-smoke.json")["protocol"] != identity:
                raise ValueError("Missing verified initial-policy and optimizer receipt")
            p = RUN/str(s)/"progress.json"
            state = mix.read(p) if p.exists() else dict(used=0,iteration=0)
            if state["used"]:
                if state["identity"] != identity:
                    raise ValueError("Training protocol changed")
                ck = Path(state["resume"])
                train.old.expect_sha(ck,state["sha256"])
                blob = torch.load(ck,map_location="cpu",weights_only=True,mmap=True)
                if (blob["used"],blob["iteration"]) != (state["used"],state["iteration"]):
                    raise ValueError("Inconsistent recovery generation")
                net.backbone.load_state_dict(blob["model"])
                opt.load_state_dict(blob["optimizer"])
            branches[s] = net,anchor,opt,state
        if smoke:
            store.freeze(OUT/"optimizer-smoke.json",dict(protocol=identity,by_seed=branches,
                role="Engineering parity and two verified real minibatches on independent training streams."))
            return
        while not (mix.research.RUN/"pause.requested").exists() and not (OUT/"retired.json").exists():
            for s,(net,_,_,state) in branches.items():
                if state["used"] in CHECK and not evaluate(engine,bank,net,s,state["used"]):
                    return
            if min(v[3]["used"] for v in branches.values()) == 400000 and not (OUT/"continue-after-400000.json").exists():
                return
            active = [s for s,v in branches.items() if v[3]["used"]<CHECK[-1]]
            if not active:
                store.freeze(OUT/"completed.json",dict(effective={s:v[3]["used"] for s,v in branches.items()}))
                return
            s = min(active,key=lambda i:branches[i][3]["used"])
            net,anchor,opt,state = branches[s]
            i = state["iteration"]+1
            key = KEYS[s]+10000*(i-1)
            quota = min(train.QUOTA,next(b for b in CHECK if b>state["used"])-state["used"])
            start = time.monotonic()
            row = base.update(net,anchor,opt,configs[s],pools,key,i,quota)
            used = state["used"]+row["effective"]
            ck = RUN/str(s)/f"resume-{i%2}.pt"
            store.durable(ck, lambda f:torch.save(dict(model=net.backbone.state_dict(),optimizer=opt.state_dict(),
                                                       used=used,iteration=i),f))
            if used in CHECK:
                policy = RUN/str(s)/f"policy-{used}.pt"
                store.durable(policy,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+used),f))
                store.freeze(OUT/f"weight-{s}-{used}.json",dict(path=str(policy),sha256=train.sha(policy),
                             required_economic_protocol=identity,seed=s,shared_frozen_head=head))
            store.save_json(OUT/str(s)/f"update-{i:05d}.json",dict(**row,total=used,seed=s,iteration=i,
                                                                  key=key,seconds=time.monotonic()-start))
            state.update(used=used,iteration=i,identity=identity,resume=str(ck),sha256=train.sha(ck),next_key=key+10000)
            store.save_json(RUN/str(s)/"progress.json",state)
            print(s,used,"paid",row["paid"],"tier3+",row["tier3_plus"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
