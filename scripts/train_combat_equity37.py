"""Train from actual independently matched combat outcomes at four ordinary recruit closes."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time
from unittest.mock import patch

from bgagent.library import inject
import train_economic_residual37 as residual

base, mix, c, train, store = residual.base, residual.mix, residual.c, residual.train, residual.store
torch, np = residual.torch, residual.np
OUT = mix.research.OUT / "combat-equity-ppo-v1"
RUN = mix.research.RUN.parent / OUT.name
TURNS = (7, 9, 11, 13)
TRIALS = 4
BONUS = .8 / len(TURNS)
CHECK = (100_000, 400_000)
END = base.donor.war.L.A_END


class Probes:
    def __init__(self, engine, field):
        self.engine = engine
        self.by_turn = {}
        for turn in TURNS:
            sources = {}
            for board, source in zip(field[0][turn], field[1][turn], strict=True):
                sources.setdefault(source, []).append(board)
            if len(sources) < 2:
                raise ValueError("Independent training sources unavailable")
            self.by_turn[turn] = sources
        template = c.orjson.loads(mix.dev.exam.fnd.env_at(engine, 1, 742601017).save(0))["game"]
        self.neutral = c.orjson.dumps(template["players"])

    def measure(self, state, key, lane, turn):
        g = c.orjson.loads(state)["game"]
        rng = np.random.default_rng(np.random.SeedSequence([7123101, key, lane, turn]))
        if g["turn"] != turn or g["phase"] != "Recruit" or g["players"][0]["ended_turn"]:
            raise ValueError("Expected a live, pre-close native state")
        # Run the learner's end effects on an independent copy. An unclosed rival
        # keeps the copy at the recruitment boundary even if the learner closed last.
        rival = next(p for p in g["players"][1:] if p["alive"] and p["health"] > 0)
        rival["ended_turn"] = False
        g["rng"] = {"s": [int(x) for x in rng.bit_generator.random_raw(4)]}
        g["seed"] = int(rng.integers(1, 2**62))
        copy = self.engine.Game.from_json(c.orjson.dumps(g).decode())
        copy.step(0, END)
        closed = c.orjson.loads(copy.state_json())
        own = closed["players"][0]
        if not own["alive"] or own["health"] <= 0:
            return dict(turn=turn, close_death=True, wins=0, ties=0, used=0, scored=0., opponents=[])
        if closed["turn"] != turn or not own["ended_turn"] or closed["phase"] != "Recruit":
            raise ValueError("Isolated end of recruitment crossed the combat boundary")
        neutral = c.orjson.loads(self.neutral)
        for blank, real in zip(neutral, closed["players"], strict=True):
            blank["alive"] = real["alive"]
            blank["pending"] = []
        neutral[0] = own
        closed["players"] = neutral
        closed["last_combats"] = []
        opponents = []
        sources = self.by_turn[turn]
        for source in rng.choice(list(sources), 2, replace=False).tolist():
            index = int(rng.integers(len(sources[source])))
            closed["players"][1] = c.orjson.loads(self.neutral)[1]
            closed["players"][1].update(alive=True, pending=[])
            inject(closed, 1, sources[source][index], scale=1.)
            closed["seed"] = int(rng.integers(1, 2**62))
            battle = self.engine.Game.from_json(c.orjson.dumps(closed).decode())
            info = c.orjson.loads(battle.debug(c.orjson.dumps(dict(cmd="combat_preview", a=0, b=1, n=TRIALS, details=True)).decode()))
            trials = info["trials"]
            if len(trials) != TRIALS or any(x["truncated"] or x["winner"] not in (0, 1, 2) for x in trials):
                raise ValueError("Incomplete independent native combat trials")
            opponents.append(dict(source=source, row=index, combat_seed=closed["seed"], winners=[x["winner"] for x in trials]))
        outcomes = [x for opponent in opponents for x in opponent["winners"]]
        wins, ties = outcomes.count(0), outcomes.count(2)
        return dict(turn=turn, opponents=opponents, close_death=False, wins=wins, ties=ties,
                    used=len(outcomes), scored=(wins+.5*ties)/len(outcomes))


def update(engine, net, anchor, optimizer, cfg, pools, key, it, quota):
    idx = 0 if it % 2 else 1+(it//2-1) % 6
    probes = Probes(engine, pools[idx])
    original_ledger = train.base.TerminalLedger
    original_batch = train.ppo.build_batch
    finished = []
    evidence = []

    class Ledger(original_ledger):
        def __init__(self, native, config):
            super().__init__(native, config)
            self.tapes = [[] for _ in self.active]
            self.measured = [{} for _ in self.active]
            self.probe_key = config.seed

        def step(self, actions):
            offsets = np.flatnonzero(self.last["ready"][::self.width])
            for lane in offsets:
                slot = lane*self.width
                turn = round(20*float(self.last["features"][slot, 0]))
                action = int(actions[slot])
                tape = self.tapes[lane]
                tape.append(action)
                if turn in TURNS and action == END:
                    if turn in self.measured[lane]:
                        raise ValueError("Duplicate close for this recruit turn")
                    row = probes.measure(self.native.save(int(lane)), self.probe_key, int(lane), turn)
                    self.measured[lane][turn] = dict(**row, decision=len(tape)-1)
            before = len(self.completed)
            result = super().step(actions)
            for lane, placement, _ in self.completed[before:]:
                finished.append((placement, self.tapes[lane], self.measured[lane]))
                evidence.append(dict(cohort=self.probe_key, lane=lane, placement=placement,
                                     probes=list(self.measured[lane].values())))
            return result

    def with_equity(episodes, gamma, lam):
        if len(episodes) != len(finished):
            raise ValueError("Cohort count changed before credit assignment")
        shaped = []
        for (steps, rank), (actual, tape, measured) in zip(episodes, finished, strict=True):
            if rank != actual or [int(s[3]) for s in steps] != tape:
                raise ValueError("Credit is not linked to the submitted native action tape")
            adjusted = list(steps)
            for turn, row in measured.items():
                j = row["decision"]
                step = list(steps[j])
                if step[3] != END or turn != round(20*float(step[0][0])):
                    raise ValueError("Credit landed outside the intended recruit close")
                step[6] += BONUS*row["scored"]
                adjusted[j] = tuple(step)
            if not np.isclose(sum(s[6] for s in adjusted), base.REWARD[rank-1]/1.6 +
                              BONUS*sum(v["scored"] for v in measured.values())):
                raise ValueError("Placement or auxiliary credit was lost")
            shaped.append((adjusted, rank))
        return original_batch(shaped, gamma, lam)

    with patch.object(train.base, "TerminalLedger", Ledger), patch.object(train.ppo, "build_batch", with_equity):
        stats = base.update(net, anchor, optimizer, cfg, pools, key, it, quota)
    rows = [p for e in evidence for p in e["probes"]]
    stats.update(native_trials=sum(p["used"] for p in rows), probe_scores={str(t):[p["scored"] for p in rows if p["turn"]==t] for t in TURNS},
                 measured_games=len(evidence), probe_closes=len(rows))
    return stats, evidence


def development(engine, bank, net, seed, used):
    with patch.object(residual, "OUT", OUT):
        if not residual.evaluate(engine, bank, net.eval(), seed, used):
            return False
    dest = OUT/"dev"/f"{used}-{seed}"
    unshaped = residual.OUT/"dev"/f"{used}-{seed}"
    def rows(folder):
        return [c.read_gz(folder/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
    result = residual.compare.interval(residual.compare.compare(rows(dest), rows(unshaped), False))
    store.freeze(dest/"matched-unshaped.json", result)
    return True


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(RUN), mix.research.run_lock(store.PARENT/"supervisor"):
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.47)
        engine, bank, catalog, parents, ref = train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools, groups = mix.fields(bank, raw)
        head = mix.read(base.donor.HEAD)
        configs = {s:replace(base.config(s), lr=4e-5, lr_final=4e-5) for s in parents}
        protocol = OUT/"protocol.json"
        store.freeze(protocol, dict(native=engine.build_info()["source_hash"], starting_protocol=train.sha(residual.OUT/"protocol.json"),
            match_keys=residual.KEYS, head=head, configs={s:asdict(v) for s,v in configs.items()}, bank=ref["replay_banks"]["warmstart"],
            groups=groups, implementation=train.sha(Path(__file__)), turns=TURNS, trials_per_opponent=TRIALS, number_opponents=2,
            hypothesis="Terminal-only PPO from the economic strategy improved only one seed at 400k. The earlier high-tier course credited a single actual win followed by survival from guided/normal starts. Now all starts are ordinary and each reached designated recruit close is scored against two independently and uniformly drawn distinct training sources, four actual native fights per lineup. This should distinguish combat-ready operating trajectories without requiring the next recruit or a rare first place.",
            target="Original terminal placement utility /1.6 plus .2 times win plus half tie at voluntary or forced-by-native-mask END on turns 7,9,11,13. Missing closes contribute zero. Isolated native learner end effects use a fresh random stream before intervention opponents are substituted. Neutral rival hero, retained own private effects for privileged training targets only. No probe, future, opponent identity, or new input in deployed actor. Unaltered actual full lobby, same optimizer, initialization, actor and training key schedule as unshaped economic-residual; compare the exact archived equal-budget unshaped endpoints.",
            qualification="At 100k both must voluntarily pay and improve ordinary training-library mean rank versus own original, actual economic initialization and equal-budget terminal-only model, with pooled gain vs originals >=.10, before any extension to 400k or 40-source development. Raw first/top4/eighth always reported. Apply same rule again at 400k. Neither auxiliary equity nor winning more trial fights qualifies a checkpoint."))
        if mode == "register":
            return
        identity = train.sha(protocol)
        train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed = c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        learners = {}
        fixtures = {}
        for s,cfg in configs.items():
            net = residual.build(catalog,raw,s,fixed,head["path"])
            opt = train.old.adamw(net.backbone,cfg)
            anchor = residual.Residual(fixed,net.expert).eval()
            statefile = RUN/str(s)/"progress.json"
            state = mix.read(statefile) if statefile.exists() else dict(used=0,iteration=0)
            if mode == "smoke":
                ck = residual.KEYS[s]-24000
                row, evidence = update(engine,net,anchor,opt,cfg,pools,ck,1,cfg.minibatch)
                original = mix.read(residual.OUT/"optimizer-smoke.json")["by_seed"][str(s)]["update"]
                if (row["raw_ranks"] != original["raw_ranks"] or row["paid"] != original["paid"]
                    or row["cohorts"] != original["cohorts"] or not row["native_trials"]
                    or not any(0<x<1 for v in row["probe_scores"].values() for x in v)
                    or torch.equal(net.backbone.h_type.weight, fixed.h_type.weight)):
                    raise ValueError("Changed live roll-in or no informative combat-target actor update")
                fixtures[s] = row
                c.gzip_write(OUT/f"fixture-probes-{s}.json.gz", evidence)
                continue
            if mix.read(OUT/"engineering.json")["protocol"] != identity:
                raise ValueError("Missing linked rollout and optimizer qualification")
            if state["used"]:
                if state["identity"] != identity:
                    raise ValueError("Resume protocol mismatch")
                ck=Path(state["resume"])
                train.old.expect_sha(ck,state["sha256"])
                blob=torch.load(ck,map_location="cpu",weights_only=True,mmap=True)
                if (blob["used"],blob["iteration"]) != (state["used"],state["iteration"]):
                    raise ValueError("Resume counter mismatch")
                net.backbone.load_state_dict(blob["model"])
                opt.load_state_dict(blob["optimizer"])
            learners[s] = net,anchor,opt,state
        if mode == "smoke":
            store.freeze(OUT/"engineering.json",dict(protocol=identity,by_seed=fixtures))
            return
        while not (mix.research.RUN/"pause.requested").exists() and not (OUT/"retired.json").exists():
            for s,(net,_,_,state) in learners.items():
                if state["used"] in CHECK and not development(engine,bank,net,s,state["used"]):
                    return
            floor = min(x[3]["used"] for x in learners.values())
            if floor in CHECK:
                tests = {}
                for s in learners:
                    folder = OUT/"dev"/f"{floor}-{s}"
                    rr=mix.read(folder/"metrics.json")
                    tests[s]=dict(parent=rr["vs_parent"][f"parent-{s}"]["gain"], paid=rr["paid_games"],
                        economic=mix.read(folder/"starting-policy-and-controls.json")["paired"]["economic_initial"]["estimate"][0],
                        unshaped=mix.read(folder/"matched-unshaped.json")["estimate"][0])
                go=all(min(v.values())>0 for v in tests.values()) and np.mean([v["parent"] for v in tests.values()])>=.10
                store.freeze(OUT/f"screen-{floor}.json",dict(eligible=bool(go),comparisons=tests))
                if not go or floor==CHECK[-1]:
                    store.freeze(OUT/("completed.json" if go else "retired.json"),dict(used=floor,eligible_for_40=bool(go)))
                    return
            s = min(learners,key=lambda k:learners[k][3]["used"])
            net,anchor,opt,state = learners[s]
            idx,used=state["iteration"]+1,state["used"]
            key=residual.KEYS[s]+10000*(idx-1)
            start=time.monotonic()
            quota=min(train.QUOTA,next(x for x in CHECK if x>used)-used)
            stats,evidence=update(engine,net,anchor,opt,configs[s],pools,key,idx,quota)
            used+=stats["effective"]
            ck=RUN/str(s)/f"resume-{idx%2}.pt"
            store.durable(ck,lambda f:torch.save(dict(model=net.backbone.state_dict(),optimizer=opt.state_dict(),used=used,iteration=idx),f))
            if used in CHECK:
                path=RUN/str(s)/f"policy-{used}.pt"
                store.durable(path,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+used),f))
                store.freeze(OUT/f"weight-{s}-{used}.json",dict(seed=s,path=str(path),sha256=train.sha(path),required_economic_protocol=identity))
            c.gzip_write(OUT/str(s)/f"probes-{idx:05d}.json.gz",evidence)
            store.save_json(OUT/str(s)/f"update-{idx:05d}.json",dict(**stats,seconds=time.monotonic()-start,total=used,key=key))
            state.update(used=used,iteration=idx,identity=identity,resume=str(ck),sha256=train.sha(ck),next_key=key+10000)
            store.save_json(RUN/str(s)/"progress.json",state)
            print(s,used,"effective decisions",stats["native_trials"],"independent combats",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["register","smoke","train"])
    main(parser.parse_args().mode)
