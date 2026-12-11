"""Train a rank-based decision to keep or replace units using native paired ordinary games."""
import argparse
from pathlib import Path

import round_growth_replacements37 as policy
import train_hero_operations37 as archive

growth, np, L = policy.growth, policy.np, policy.L
d, r, mix, c, store = growth.d, growth.r, growth.mix, growth.c, growth.store
OUT = mix.research.OUT / "growth-replacements-v1"
KEYS = {19001: 570_739_000, 29003: 573_739_000}
BLOCKS, N = 48, 32


def rollout(engine, field, fixed, expert, draft, s, key, n, role, weights=None):
    actor = policy.Policy(expert, draft, n, role, weights)
    *_, rows = mix.games.rollout(engine, field[0], fixed, key, n, actor, trace=True, source_order=field[1])
    for i, row in enumerate(rows):
        if (not row["sources"] or len(row["actions"]) != actor.steps[i] or
                any(u["price"] > 0 for u in row["upgrades"]) != bool(actor.paid[i])):
            raise ValueError("Action/payment/source ledger does not match ordinary terminal")
        row.update(opportunity=actor.roots[i], next_round=actor.after[i], route=int(actor.mode[i]),
                   swap_tape=actor.tape[i], counts=dict(actor.counts[i]), unfinished_transaction=i in actor.pending)
        for trade in row["swap_tape"]:
            choice = trade["chosen"]
            expected = L.A_END if choice is None else L.A_SELL + choice["sell"]
            if row["actions"][trade["decision"]] != expected:
                raise ValueError("Proposed first action was not accepted")
    return rows


def collect(engine, field, fixed, expert, draft, s, key, n):
    panel = [rollout(engine, field, fixed, expert, draft, s, key, n, role) for role in policy.ROLES]
    for group in zip(*panel, strict=True):
        ref = group[0]
        root = ref["opportunity"]
        for row in group[1:]:
            if row["native_seed"] != ref["native_seed"] or row["opportunity"] != root:
                raise ValueError("Paired variants did not share their first possible intervention")
            length = root["decision"] if root else len(ref["actions"])
            if ref["actions"][:length] != row["actions"][:length]:
                raise ValueError("Divergence before the first possible intervention")
            if root is None and (ref["actions"] != row["actions"] or ref["placement"] != row["placement"]):
                raise ValueError("A game with no eligible opportunity diverged")
            if root and row["next_round"] is None and any(e["turn"] > root["turn"] for e in row["end_turn"]):
                raise ValueError("Lost a subsequent owned round")
    return panel


def fit(panels):
    x, y = [], []
    for group in (g for panel in panels for g in zip(*panel, strict=True)):
        root = group[0]["opportunity"]
        if root:
            x.append(root["x"])
            utility = np.asarray([-row["placement"]+2.1*(row["placement"] == 1) for row in group])
            y.append(utility[1:]-utility[0])
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 16:
        raise ValueError("Insufficient training opportunities following engineering qualification")
    penalty = np.full(x.shape[1], 20.)
    penalty[0] = 1.
    coeff = np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ y)
    return dict(weights=coeff.tolist(), opportunities=len(x), different_utility=np.count_nonzero(y, axis=0).tolist())


def next_value(row):
    if row["next_round"] is not None:
        return 1, row["next_round"]["body"]
    return (2, 0) if row["placement"] == 1 else (0, 0)


def evaluate(panels, weights):
    runs = {k: [] for k in (*policy.ROLES, "learned")}
    counts = {k: dict(submitted=0, completed=0, terminals_before_next=0) for k in runs}
    seen = choices_differ = 0
    local = {k: [] for k in runs if k != "keep"}
    for panel in panels:
        chosen = []
        for group in zip(*panel, strict=True):
            root = group[0]["opportunity"]
            a = policy.pick_mode(root["x"], weights) if root else 0
            chosen.append(group[a])
            if root:
                seen += 1
                choices_differ += root["picks"][1] != root["picks"][2]
            for k, row in zip(runs, (*group, group[a]), strict=True):
                counts[k]["submitted"] += row["counts"].get("submitted_sale", 0)
                counts[k]["completed"] += row["counts"].get("deployment_seen", 0)
                counts[k]["terminals_before_next"] += bool(root and row["next_round"] is None)
                if k in local:
                    baseline = next_value(group[0]) if root else (0, 0)
                    outcome = next_value(row) if root else (0, 0)
                    local[k].append(int(outcome > baseline)-int(outcome < baseline))
        for k, rows in zip(runs, (*panel, chosen), strict=True):
            runs[k].append(rows)
    paired = {role: {j:r.compare.interval(r.compare.compare(runs[role], v, False))
                     for j, v in runs.items() if j != role} for role in runs}
    return dict(absolute={k:mix.dev.score(sum(v, [])) for k, v in runs.items()}, paired=paired, coverage=counts,
                first_opportunities=seen, first_proposals_disagree=choices_differ,
                next_round_win_tie_loss={k:[int(np.count_nonzero(np.asarray(v) == i)) for i in (1, 0, -1)]
                                         for k, v in local.items()},
                learned_mode=np.bincount([max(0, v["route"]) for v in sum(runs["learned"], [])], minlength=3).tolist())


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, bank, cat, _, ref = r.train.field.inputs()
        if not mix.read(growth.OUT/"held.json")["eligible_for_intervention"]:
            raise ValueError("Round-growth predictors did not qualify for this intervention")
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields, groups = mix.fields(bank, raw)
        head = mix.read(r.base.donor.HEAD)
        modules = [Path(__file__), Path(policy.__file__), Path(growth.__file__), Path(mix.games.__file__)]
        protocol = OUT/"protocol.json"
        store.freeze(protocol, dict(programs={p.name:r.train.sha(p) for p in modules},
            engine=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"], groups=groups,
            source_field=[archive.field_for(i) for i in range(BLOCKS)], head=head, keys=KEYS, blocks=BLOCKS, roots=N,
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            forecast=mix.read(growth.OUT/"locked.json"), forecast_held=r.train.sha(growth.OUT/"held.json"),
            question="Can estimating persistent boundary growth improve an actual exchange and final rank after voluntary investment? Previous full-board trades used body, generic recurrence, and pairing statistics; the prior Battlecry hand-cycle restricted incoming cards and re-sold them. Here the incoming unit can remain, and per-card growth estimates have qualified on within-opening contrasts.",
            options="Identical Gen24 prefix, including all paid-upgrade decisions, until first natural END at T6..12 after an actual positive-fee upgrade with a full board, an eligible supported sellable unit and an unlocked, uniquely identifiable visible hand minion supported by the fitted forecast. Enumerate KEEP and all such trading pairs. Both proposal models price current body plus 20*sinh(clip(predicted transformed growth,-2.5,4)), require a projected score gain >1 over KEEP. That is a planning heuristic, not expected damage. SUMMARY uses public summary regression, CARDS adds learned per-card identity. First decision to commit requires at least one actual proposed alternative. From then on the chosen method may make one exchange per qualifying round. Each sale must be legal; after the actual sale recheck expected remaining ordered roster, hand identity and legal insertion in sold slot. Pending choices use the same economic policy. Fall back on failure and retain the entire game. No forced upgrade, timewarp shopping intervention or inference-time simulation.",
            design="Both seeds fit separately on 36 fresh training-only blocks. Each of 32 identical ordinary native roots completes three full games (KEEP, SUMMARY, CARDS). Lock ridge coefficients (penalty 20, intercept 1) predicting premium utility differences -rank+2.1*first. At the first eligible root choose the highest predicted positive difference >.05, otherwise KEEP. The whole remainder then follows the selected fixed policy. Fit both models before opening 12 reserved blocks each. Full field and alternate source groups balanced within fit/held; all natural starts included. Unreachable states, early terminal, failed swaps, and matching proposals retained.",
            qualification="Before main fitting check unchanged keep path against archived canonical actions/rank for 32 per seed and exact three-arm prefix on engineering keys. Require >=2 reached roots and >=1 actually submitted legal sale per seed in 16 preassigned engineering openings. If unmet record lack of reach and stop without changing threshold.",
            endpoints="Report all terminal ranks plus per-root T+1 ordinal comparison at the first opportunity: already first beats reached T+1, which beats other prior terminal; among simultaneous survivors use public total attack+HP before the first next learner action. No-opportunity pairs tie. This local score describes only that boundary. Fixed 384 held openings per seed. Fresh normal evaluation may be opened for LEARNED or CARDS if each seed has positive rank gain against KEEP, seed mean >=.10, at least 12 confirmed deployments per seed. CARDS must beat SUMMARY in both seeds and change first proposals >=12 times per seed. LEARNED must beat SUMMARY on both seeds, choose CARDS in >=12 reached roots and beat at least one non-KEEP constant route in each seed. All arms, local failures and both original parents reported at fresh replication. Never activate sealed or claim a policy win based on next-round body."))
        if mode == "register":
            return
        r.torch.set_num_threads(1)
        r.torch.cuda.set_per_process_memory_fraction(.2)
        r.train.old.expect_sha(Path(head["path"]), head["sha256"])
        fixed = c.load_policy(head["path"], "cuda")
        experts = d.controls.experts(cat, raw)
        enc = growth.plays.Encoder(cat)
        drafts = {}
        for s in KEYS:
            p = growth.OUT/str(s)/"weights.json"
            r.train.old.expect_sha(p, mix.read(growth.OUT/"locked.json")[str(s)])
            drafts[s] = policy.Draft(enc, mix.read(p))
        if mode == "smoke":
            checks = {}
            for s in KEYS:
                base = rollout(engine, fields[0], fixed, experts[s], drafts[s], s, mix.DEV_BLOCKS[0], 32, "keep")
                archived = c.read_gz(r.opening.OUT/"dev"/f"24-{s}"/f"{mix.DEV_BLOCKS[0]}.json.gz")
                if any(any(a[k] != b[k] for k in ("actions", "native_seed", "placement")) for a, b in zip(base, archived, strict=True)):
                    raise ValueError("KEEP failed canonical action/placement parity")
                p = collect(engine, fields[0], fixed, experts[s], drafts[s], s, KEYS[s]-64, 16)
                checks[s] = dict(reached=sum(bool(v["opportunity"]) for v in p[0]),
                                 sales=[sum(v["counts"].get("submitted_sale", 0) for v in b) for b in p],
                                 deployments=[sum(v["counts"].get("deployment_seen", 0) for v in b) for b in p])
            ok = all(v["reached"] >= 2 and max(v["sales"]) > 0 for v in checks.values())
            store.freeze(OUT/"engineering.json", dict(checks=checks, eligible=ok, protocol=r.train.sha(protocol)))
            return
        fixture = mix.read(OUT/"engineering.json")
        if fixture["protocol"] != r.train.sha(protocol) or not fixture["eligible"]:
            raise ValueError("Operating intervention not qualified")
        def parts(s, held):
            return [c.read_gz(OUT/str(s)/f"block-{i:03d}.json.gz") for i in range(BLOCKS) if (i % 4 == 3) == held]
        for held in (False, True):
            for i in range(BLOCKS):
                if (i % 4 == 3) != held:
                    continue
                for s in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    p = OUT/str(s)/f"block-{i:03d}.json.gz"
                    if not p.exists():
                        panel = collect(engine, fields[archive.field_for(i)], fixed, experts[s], drafts[s], s, KEYS[s]+64*i, N)
                        c.gzip_write(p, panel)
                        print("held" if held else "fit", s, i, flush=True)
            if not held:
                for s in KEYS:
                    p = OUT/str(s)/"weights.json"
                    if not p.exists():
                        store.freeze(p, fit(parts(s, False)))
                store.freeze(OUT/"locked.json", {s:r.train.sha(OUT/str(s)/"weights.json") for s in KEYS})
        results = {s:evaluate(parts(s, True), mix.read(OUT/str(s)/"weights.json")["weights"]) for s in KEYS}
        passed = {}
        for role in ("cards", "learned"):
            gain = [v["paired"][role]["keep"]["estimate"][0] for v in results.values()]
            eligible = min(gain) > 0 and np.mean(gain) >= .10
            eligible &= all(v["paired"][role]["summary"]["estimate"][0] > 0 and v["coverage"][role]["completed"] >= 12 for v in results.values())
            if role == "learned":
                eligible &= all(v["learned_mode"][2] >= 12 and max(v["paired"][role][k]["estimate"][0]
                                for k in ("summary", "cards")) > 0 for v in results.values())
            else:
                eligible &= all(v["first_proposals_disagree"] >= 12 for v in results.values())
            passed[role] = bool(eligible)
        store.freeze(OUT/"held.json", dict(seeds=results, eligible_for_fresh=passed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "smoke", "train"))
    main(parser.parse_args().mode)
