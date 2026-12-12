"""Run ordinary training-field replications only after the registered joint development gate."""
import argparse
from pathlib import Path

import train_adaptive_rosters37 as adaptive
import train_crown_target37 as crown


stratified = adaptive.ordinary
base, c, r, mix, store = crown.base, crown.c, crown.r, crown.mix, crown.store
SEEDS = tuple(base.KEYS)
STUDIES = {
    "stratified": (stratified, "dev", "stratified", "iid", 511_735_037),
    "course": (adaptive, "dev-384", "course", "normal", 521_735_037),
    "crown": (crown, "development", "candidate", "matched", 501_735_021),
}


def design(family):
    study, screen, candidate, matched, first = STUDIES[family]
    block_count = 16 if family == "crown" else 8
    keys = [first + 64*i for i in range(block_count)]
    roles = ["parent", "economic", "start", matched, candidate]
    if family == "crown":
        roles.insert(2, "initial")
        if keys != mix.read(study.OUT / "protocol.json")["fresh_keys"]:
            raise ValueError("Existing crown evaluation keys differ")
    return dict(family=family, keys=keys, roles=roles, block=32, endpoint=study.END,
                development=screen + "/results.json", candidate=candidate, matched=matched,
                trainer=r.train.sha(study.OUT / "protocol.json"), driver=r.train.sha(Path(__file__)),
                inference="Previously unused normal native openings with identical indexed source streams across "
                          "every policy. The deployment uses ordinary greedy actions and the original field of "
                          "185 training sources. Compare the candidate with each original parent and every "
                          "own control. Bootstrap paired native origins, shared across seeds, conditional on "
                          "the library. Formal source-level, crown, safety and investment evidence remains separate.",
                admission="Same joint rank, first and paid-operation criteria as the registered development gate. "
                          "Crown additionally retains both matched first-place protections. A failed development "
                          "screen does not run any of the reserved openings.")


def freeze_inputs(study, family, plan, parents, donor, fieldinfo, engine):
    locked = mix.read(study.OUT / "locked.json")
    for s in SEEDS:
        if family == "crown":
            observed = mix.read(crown.file(s, study.END))["checkpoint"]
            if observed != locked[str(s)]:
                raise ValueError("Crown model differs from the registered endpoint")
        else:
            for role in (plan["candidate"], plan["matched"]):
                observed = mix.read(study.OUT / str(s) / role / f"update-{study.END:03}.json")["checkpoint"]
                if observed != locked[f"{s}-{role}"]:
                    raise ValueError("Trained model differs from the registered endpoint")
    return dict(development=r.train.sha(study.OUT / plan["development"]), locked=locked, donor=donor,
                parents={s:sha for s, (_, sha) in parents.items()},
                economic={s:r.train.sha(r.opening.OUT / str(s) / "gen-024.json") for s in SEEDS},
                starts={s:mix.read(base.OUT / str(s) / f"online-{384 if family=='crown' else 64:03}.json")["checkpoint"]
                        for s in SEEDS}, native=engine.build_info()["source_hash"],
                additional_crown_controls=(
                    dict(matched={s:crown.control.state_at(s, crown.END) for s in SEEDS},
                         initial=mix.read(base.OUT / "student-lock.json")) if family == "crown" else {}),
                bank=fieldinfo["replay_banks"]["warmstart"], action_filter=base.p.FILTER)


def actor_for(family, study, s, role, catalog):
    if role == "start":
        return base.restore(catalog, s, 384 if family == "crown" else 64)[0]
    if family == "crown":
        if role == "initial":
            return base.restore(catalog, s, 0)[0]
        if role == "matched":
            return crown.control.restore(catalog, s, crown.END)[0]
        return crown.load(catalog, s, crown.END)[0]
    return study.load(catalog, s, role, study.END)[0]


def summary(runs, plan):
    base.source_parity(runs)
    expected = plan["block"] * len(plan["keys"])
    for blocks in runs.values():
        rows = sum(blocks, [])
        if len({g["native_seed"] for g in rows}) != expected or len(rows) != expected:
            raise ValueError("Missing or repeated evaluation root")
        if any(not g["sources"] or g["placement"] not in range(1, 9) for g in rows):
            raise ValueError("Incomplete native terminal")
    absolute = {name:mix.dev.score(sum(blocks, [])) for name, blocks in runs.items()}
    paired, own = {}, []
    admitted, additional_firsts = True, 0
    for s in SEEDS:
        label = f"{s}-{plan['candidate']}"
        controls = [f"{t}-parent" for t in SEEDS]
        controls.extend(f"{s}-{role}" for role in plan["roles"] if role not in ("parent", plan["candidate"]))
        differences = {k:r.compare.compare(runs[label], runs[k], False) for k in controls}
        paired[label] = {k:r.compare.interval(v) for k, v in differences.items()}
        own.append(differences[f"{s}-parent"])
        scores = absolute[label]
        admitted &= all(v[:, 0].mean() > 0 for v in differences.values())
        admitted &= scores["first"] >= 1 and scores["paid_then_buy_and_play_or_magnetize"] >= 16
        diff = scores["first"] - absolute[f"{s}-{plan['matched']}"]["first"]
        additional_firsts += diff
        if plan["family"] == "crown":
            admitted &= diff >= 0
    equal = r.compare.interval(base.np.mean(own, axis=0))
    admitted &= equal["estimate"][0] >= .10
    if plan["family"] == "crown":
        admitted &= additional_firsts >= 2
    return dict(absolute=absolute, paired=paired, equal_seed_own_parent=equal,
                additional_firsts_vs_matched=additional_firsts, qualifies=bool(admitted))


def main(family, mode):
    study = STUDIES[family][0]
    plan = design(family)
    out = study.OUT / "normal"
    store.freeze(out / "protocol.json", plan)
    if mode == "register" or (out / "results.json").exists():
        return
    screen = study.OUT / plan["development"]
    if not screen.exists() or not mix.read(screen)["qualifies"]:
        raise ValueError("Both candidates must pass the fixed development screen before any new opening")
    base.torch.set_num_threads(1)
    with mix.research.run_lock(out), base.p.replay.recover.deferred_opponent_discover():
        eng, bank, cat, parents, info = r.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA / "banks/train.json")
        field = mix.fields(bank, raw)[0][0]
        head = mix.read(r.base.donor.HEAD)
        store.freeze(out / "input-lock.json", freeze_inputs(study, family, plan, parents, head, info, eng))
        r.train.old.expect_sha(Path(head["path"]), head["sha256"])
        experts = base.d.controls.experts(cat, raw)
        base.torch.cuda.set_per_process_memory_fraction(.28)
        donor = c.load_policy(head["path"], "cuda")
        runs = {}
        for s, (path, sha) in parents.items():
            r.train.old.expect_sha(path, sha)
            parent = c.load_policy(path, "cuda")
            for role in plan["roles"]:
                name = f"{s}-{role}"
                blocks = runs[name] = []
                actor = None if role in ("parent","economic") else actor_for(family, study, s, role, cat)
                for key in plan["keys"]:
                    if base.paused():
                        return
                    tape = out / name / f"{key}.json.gz"
                    if not tape.exists():
                        if actor is None:
                            rows = mix.games.rollout(eng, field[0], parent if role == "parent" else donor, key, 32,
                                None if role == "parent" else experts[s], trace=True, source_order=field[1])[2]
                        else:
                            rows = base.play(eng, field, actor, key, 32, False, s)[0]
                        c.gzip_write(tape, rows)
                    blocks.append(c.read_gz(tape))
        store.freeze(out / "results.json", summary(runs, plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=STUDIES)
    parser.add_argument("mode", choices=("register","run"))
    args = parser.parse_args()
    main(args.family, args.mode)
