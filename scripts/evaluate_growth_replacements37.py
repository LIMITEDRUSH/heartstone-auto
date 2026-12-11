"""Replicate eligible native replacement policies on fresh ordinary seven-opponent openings."""
import argparse
from pathlib import Path

import train_growth_replacements37 as study

growth, policy, r, mix, c, np, store = study.growth, study.policy, study.r, study.mix, study.c, study.np, study.store
OUT = study.OUT/"normal"
KEYS = tuple(581_739_000+64*i for i in range(8))


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, bank, cat, parents, ref = r.train.field.inputs()
        store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), train=r.train.sha(study.OUT/"protocol.json"),
            keys=KEYS, block_size=32, bank=ref["replay_banks"]["warmstart"], parents={s:meta[1] for s, meta in parents.items()},
            decision="Only after the reserved paired training-source hold gate. Freeze the two trained heads, all three fixed tracking/operating strategies and both original 6M parents. Actually execute each complete policy in the same 256 new ordinary games per seed. Learned arbitration must exactly reproduce the selected constant arm on its common path for every root. Report local next-round outcomes, all placements and both cross-parent comparisons. Require both seeds to improve over own 6M, Gen24 KEEP and SUMMARY, mean vs own 6M >=.10, at least 12 completed legal deployments per seed and genuine autonomous paid-followed-by-operation. For LEARNED also retain at least 12 actual selections of CARDS in each seed. Only a role which passed the original held gate may advance. This opens 40-source development, not promotion."))
        if register:
            return
        held = mix.read(study.OUT/"held.json")["eligible_for_fresh"]
        if not any(held.values()):
            store.freeze(OUT/"skipped.json", dict(held=r.train.sha(study.OUT/"held.json"), reason="No qualifying two-seed operating policy"))
            return
        locked = mix.read(study.OUT/"locked.json")
        forecasts = mix.read(growth.OUT/"locked.json")
        head = mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"locked.json", dict(models=locked, forecasts=forecasts, eligible=held,
            donor=head, economic=mix.read(study.OUT/"protocol.json")["economic"]))
        r.torch.set_num_threads(1)
        r.torch.cuda.set_per_process_memory_fraction(.22)
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        field = mix.fields(bank, raw)[0][0]
        experts = study.d.controls.experts(cat, raw)
        enc = growth.plays.Encoder(cat)
        r.train.old.expect_sha(Path(head["path"]), head["sha256"])
        fixed = c.load_policy(head["path"], "cuda")
        runs = {}
        for s in study.KEYS:
            p = growth.OUT/str(s)/"weights.json"
            r.train.old.expect_sha(p, forecasts[str(s)])
            draft = policy.Draft(enc, mix.read(p))
            p = study.OUT/str(s)/"weights.json"
            r.train.old.expect_sha(p, locked[str(s)])
            weights = mix.read(p)["weights"]
            p, sha = parents[s]
            r.train.old.expect_sha(p, sha)
            parent = c.load_policy(p, "cuda")
            for role in ("parent", *policy.ROLES, "learned"):
                label = f"{s}-{role}"
                runs[label] = []
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    dest = OUT/label/f"{key}.json.gz"
                    if not dest.exists():
                        if role == "parent":
                            *_, rows = mix.games.rollout(engine, field[0], parent, key, 32, trace=True, source_order=field[1])
                        else:
                            rows = study.rollout(engine, field, fixed, experts[s], draft, s, key, 32, role, weights)
                        c.gzip_write(dest, rows)
                    runs[label].append(c.read_gz(dest))
        absolute = {k:mix.dev.score(sum(v, [])) for k, v in runs.items()}
        outcomes, vs_parents = {}, {}
        for s in study.KEYS:
            weights = mix.read(study.OUT/str(s)/"weights.json")["weights"]
            panels = list(zip(*(runs[f"{s}-{k}"] for k in policy.ROLES), strict=True))
            actual = runs[f"{s}-learned"]
            for input_panel, learned in zip(panels, actual, strict=True):
                for members in zip(*input_panel, learned, strict=True):
                    root = members[0]["opportunity"]
                    a = policy.pick_mode(root["x"], weights) if root else 0
                    if members[-1] != members[a]:
                        raise ValueError("Deployed arbitrator did not reproduce its selected available route")
            outcomes[s] = study.evaluate(panels, weights)
            for role in ("cards", "learned"):
                rows = runs[f"{s}-{role}"]
                vs_parents[f"{s}-{role}"] = {str(p):r.compare.interval(r.compare.compare(rows, runs[f"{p}-parent"], False)) for p in study.KEYS}
        advance = {}
        for role, entry in held.items():
            gains = [vs_parents[f"{s}-{role}"][str(s)]["estimate"][0] for s in study.KEYS]
            ok = entry and min(gains) > 0 and np.mean(gains) >= .10
            for s, data in outcomes.items():
                ok &= (min(data["paired"][role][k]["estimate"][0] for k in ("keep", "summary")) > 0
                       and data["coverage"][role]["completed"] >= 12 and absolute[f"{s}-{role}"]["paid_then_buy_and_play_or_magnetize"] > 0)
                if role == "learned":
                    ok &= data["learned_mode"][2] >= 12
            advance[role] = bool(ok)
        store.freeze(OUT/"results.json", dict(absolute=absolute, replacements=outcomes, vs_parents=vs_parents, eligible_for_40=advance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    main(parser.parse_args().register)
