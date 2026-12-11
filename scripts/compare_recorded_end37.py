"""Matched training-field calibration under normal versus native post-recruit opponent closure."""
from importlib.util import module_from_spec, spec_from_file_location
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from bgagent.library import inject
import build_recorded_end37 as build
import check_recorded_close37 as check
import evaluate_operating_donor37 as summary

study, mix, c, np = check.study, check.mix, check.c, check.np
OUT = check.OUT/"matched-field"


def environments(engine, library):
    spec = spec_from_file_location("_recorded_end._core", str(library))
    core = module_from_spec(spec)
    spec.loader.exec_module(core)
    def make(enabled):
        class Batch(engine.BatchEnv):
            def __init__(self, n_games, seed=0, controlled=(0,), config=None, threads=1):
                cfg = json.dumps(config) if config is not None else None
                self._env = core.BatchEnv(int(n_games),int(seed),list(controlled),cfg,int(threads))
                if enabled:
                    self._env.enable_recorded_opponent_close()
        return SimpleNamespace(BatchEnv=Batch)
    return {"original":make(False), "postrecruit":make(True)}


def fixture(base, engines, raw, bank):
    env = mix.dev.exam.fnd.env_at(base,1,673532)
    for _ in range(12):
        state = c.orjson.loads(env.save(0))
        obs = env.observe()
        if state["game"]["phase"] == "Recruit" and obs["action_mask"][:,0].all():
            break
        acts = obs["action_mask"].argmax(1)
        acts[obs["action_mask"][:,check.capture.L.A_FREEZE]] = check.capture.L.A_FREEZE
        env.step(acts)
    else:
        raise ValueError("No normal recruit template")
    # Observed +1/+1 first-turn source board. Give the same board to both seats.
    source = "fs-c2d56014f8b3f563d15a4496"
    ids = [r["game"] for r in raw["rows"] if r["turn"]==1]
    entry = bank[1][ids.index(source)]
    for p in (0,1):
        inject(state["game"], p, entry)
    data = c.orjson.dumps(state).decode()
    pre = check.visible(state["game"]["players"][1]["board"])
    checks = {}
    for name, api in {"installed":base, **engines}.items():
        env = mix.dev.exam.fnd.env_at(api,1,673532)
        env.load(0,data)
        obs = env.observe()
        actions = np.zeros(8, int)
        actions[7] = check.capture.L.A_FREEZE
        if not obs["action_mask"][np.arange(8),actions].all() or not obs["ready"].all():
            raise ValueError("Expected eight legal ordinary seat actions")
        _, _, info = env.step(actions)
        if info["rejected"].any():
            raise ValueError("Native closure rejected")
        saved = c.orjson.loads(env.save(0))
        ps = saved["game"]["players"]
        if not all(ps[i]["ended_turn"] for i in range(7)) or ps[7]["ended_turn"]:
            raise ValueError("Broken seat closure")
        checks[name] = dict(learner=check.visible(ps[0]["last_board"]),
                            opponent=check.visible(ps[1]["last_board"]), state_hash=c.sha(c.orjson.dumps(saved)))
    if (checks["installed"] != checks["original"] or checks["postrecruit"]["learner"]!=checks["installed"]["learner"]
            or checks["postrecruit"]["learner"]==pre or checks["postrecruit"]["opponent"]!=pre
            or checks["original"]["opponent"]==pre):
        raise ValueError(f"Recorded seat preservation or learner native END failed: {checks!r}")
    return dict(source=source, before=pre, modes=checks)


def main(register=False):
    engine, bank, catalog, parents, ref = study.train.field.inputs()
    raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
    field = mix.fields(bank,raw)[0][0]
    receipt = mix.read(build.WORK/"build.json")
    lib = build.WORK/"site/taverngym/_core.pyd"
    if receipt["original"] != engine.build_info()["source_hash"] or receipt["driver"]!=study.train.sha(Path(build.__file__)):
        raise ValueError("Wrong native build or build script")
    study.train.old.expect_sha(lib, receipt["library"])
    engines = environments(engine, lib)
    initial = study.opening.OUT
    head = mix.read(study.donor.HEAD)
    params = {s:initial/str(s)/"gen-024.json" for s in parents}
    timing = initial/"training-source-timing.json"
    prior = study.donor.war.Composition(catalog,raw)
    weights = mix.read(study.donor.ANCHOR)["weights"]
    candidates = {}
    for s,(p,h) in parents.items():
        candidates[f"parent-{s}"] = (p,h,None,mix.OUT/"dev"/f"parent-{s}")
        rule = study.opening.econ.Economy(prior,weights,mix.read(timing)["median_first_observed_turn"],mix.read(params[s])["params"])
        candidates[f"economic-{s}"] = (Path(head["path"]),head["sha256"],rule,initial/"dev"/f"24-{s}")
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        study.store.freeze(OUT/"protocol.json",dict(build=receipt, driver="15c5848955499947a7b6f4b44acb4e6fa06a9e354cf5bd31990d5018e6d27b0c",
            trigger=study.train.sha(check.OUT/"results.json"), bank=ref["replay_banks"]["warmstart"],
            rollout=study.train.sha(Path(mix.games.__file__)), original_field_normal_starts=mix.DEV_BLOCKS,
            learner_native_seat=0, other_seats=list(range(1,8)), paired_games=192,
            policies={k:h for k,(_,h,_,_) in candidates.items()}, model_params={s:study.train.sha(p) for s,p in params.items()},
            timing=study.train.sha(timing), composition=study.train.sha(study.donor.ANCHOR),
            design="Freeze both original 6M baselines and both generation-24 economic policies. Rerun identical 192 warm-bank normal starts and indexed opponent draws per policy in both modes. Verify compiled-default whole action, native seed and rank equality against archived installed-extension traces on every start. In the adjusted field only seven externally injected opponent seats close using the existing native silent end implementation. Rewards, normal learner END, shop and combat rules are identical. Different native RNG consumption after opponent END is part of the field difference. All data here are development/calibration on training sources.",
            analysis="Report raw rank/first/top4/eighth/voluntary paid and changed-minus-legacy within-policy gain; candidate vs both original parents within each mode and paired difference in gain between fields. Resample normal starts jointly across arms, fixed bank only. Do not change original gate, use results to choose an easier field, or claim difficulty calibration against humans. No source holdout."))
        study.store.freeze(OUT/"fixture-amendment.json",dict(driver=study.train.sha(Path(__file__)),
            original_git="b69ae29", reason="Engineering fixture encountered legal hero-specific Discover after hero selection. Resolve initial offers while ordinary seats freeze until all eight have legal END; no comparison outcomes were generated. Same frozen modes, weights, starts and analysis."))
        study.store.freeze(OUT/"native-fixture.json",fixture(engine,engines,raw,bank))
        if register:
            return
        study.donor.torch.set_num_threads(1)
        study.donor.torch.cuda.set_per_process_memory_fraction(.18)
        records = {}
        for label,(p,h,rule,legacy) in candidates.items():
            study.train.old.expect_sha(Path(p),h)
            model = c.load_policy(p,"cuda")
            for mode,api in engines.items():
                records[label,mode] = blocks = []
                for key in mix.DEV_BLOCKS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    dest = OUT/mode/label/f"{key}.json.gz"
                    if not dest.exists():
                        _,_,rows=mix.games.rollout(api,field[0],model,key,32,rule,trace=True,source_order=field[1])
                        c.gzip_write(dest,rows)
                    rows = c.read_gz(dest)
                    old = c.read_gz(legacy/f"{key}.json.gz")
                    for r,o in zip(rows,old,strict=True):
                        if r["native_seed"]!=o["native_seed"] or not r["sources"]:
                            raise ValueError("Mismatched opening or missing training source")
                        if mode=="original" and any(r[k]!=o[k] for k in ("actions","placement","upgrades","end_turn")):
                            raise ValueError("New build with opt-in disabled diverges from the installed engine")
                    blocks.append(rows)
                print(label,mode,"192 verified",flush=True)
        metrics = {mode:{k:mix.dev.score(sum(records[k,mode],[])) for k in candidates} for mode in engines}
        fields = {k:summary.interval(summary.compare(records[k,"postrecruit"], records[k,"original"],False)) for k in candidates}
        gains = {}
        for s in parents:
            for t in parents:
                diffs = {m:summary.compare(records[f"economic-{s}",m],records[f"parent-{t}",m],False) for m in engines}
                gains[f"{s}/{t}"] = {**{m:summary.interval(v) for m,v in diffs.items()},
                                       "interaction":summary.interval(diffs["postrecruit"]-diffs["original"])}
        study.store.freeze(OUT/"results.json",dict(raw=metrics, within_policy_field_change=fields,
            economic_vs_parent=gains, columns=["rank_gain","first","top4","eighth"], total_terminals=8*192))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    main(parser.parse_args().register)
