"""Train investment in spell resources and allocation of their benefits on paired native games."""
import argparse
from collections import Counter
from pathlib import Path

import spell_allocation_policy37 as policy
import train_hero_operations37 as previous

learn = policy.learn
r, mix, c, np, store, d = learn.r, learn.mix, learn.c, learn.np, learn.store, learn.d
OUT = learn.OUT
KEYS = {19001:231_419_000,29003:234_419_000}
NEW = tuple(237_419_000+64*i for i in range(8))
BLOCKS, N = 48, 32


def paused():
    return (mix.research.RUN/"pause.requested").exists()


def play(engine, field, net, expert, supply, key, n, role, weights=None):
    actor = policy.Policy(expert,supply,n,role,weights)
    *_, rows = mix.games.rollout(engine,field[0],net,key,n,actor,trace=True,source_order=field[1])
    for lane,row in enumerate(rows):
        if not row["sources"] or len(row["actions"]) != actor.steps[lane] or (
                any(v["price"] > 0 for v in row["upgrades"]) != bool(actor.paid[lane])):
            raise ValueError("Incomplete sources or mismatched action/payment ledger")
        for event in actor.tapes[lane]:
            if row["actions"][event["step"]] != event["action"]:
                raise ValueError("Spell trace differs from the accepted action")
        row.update(opportunity=actor.root[lane], regime=int(actor.mode[lane]), spell_tape=actor.tapes[lane],
                   spell_counts=dict(actor.counts[lane]), pending_at_terminal=lane in actor.pending)
    return rows


def check(panel):
    roots = set()
    for group in zip(*panel,strict=True):
        ref = group[0]
        if ref["native_seed"] in roots:
            raise ValueError("Duplicate normal opening")
        roots.add(ref["native_seed"])
        for row in group[1:]:
            root = row["opportunity"]
            if row["native_seed"] != ref["native_seed"] or root != ref["opportunity"]:
                raise ValueError("Four alternative spell regimes do not share an opening/invocation")
            step = root["step"] if root else len(ref["actions"])
            if row["actions"][:step] != ref["actions"][:step] or (
                not root and (row["actions"], row["placement"]) != (ref["actions"],ref["placement"])):
                raise ValueError("Intervention diverged before the first qualifying offer")


def fit(panels):
    x, y = [], []
    seen = set()
    for panel in panels:
        for group in zip(*panel,strict=True):
            if group[0]["native_seed"] in seen:
                raise ValueError("Repeated fitting lobby")
            seen.add(group[0]["native_seed"])
            root = group[0]["opportunity"]
            if root:
                x.append(root["x"])
                utility = np.asarray([-v["placement"]+2.1*(v["placement"] == 1) for v in group])
                y.append(utility[1:]-utility[0])
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 16:
        raise ValueError("Insufficient ordinary eligible roots")
    reg = np.full(x.shape[1], 24.)
    reg[0] = 2.
    w = np.linalg.solve(x.T@x+np.diag(reg),x.T@y)
    return dict(weights=w.tolist(), openings=len(seen), eligible=len(x), different_utility=np.count_nonzero(y, axis=0).tolist())


def metrics(panels, weights):
    runs = {k:[] for k in (*policy.ROLES,"learned")}
    selected = Counter()
    for panel in panels:
        chosen = []
        for group in zip(*panel,strict=True):
            root = group[0]["opportunity"]
            idx = policy.selection(root["x"],weights) if root else 0
            chosen.append(group[idx])
            selected[policy.ROLES[idx] if root else "no_opportunity"] += 1
        for k, part in zip(runs, (*panel, chosen), strict=True):
            runs[k].append(part)
    absolute = {k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired = {k:{j:r.compare.interval(r.compare.compare(parts,other,False)) for j,other in runs.items() if j != k}
              for k,parts in runs.items()}
    coverage = {}
    for k, parts in runs.items():
        rows = sum(parts,[])
        totals = Counter()
        for v in rows:
            totals.update(v["spell_counts"])
        coverage[k] = dict(totals=totals, changed_halls=sum(any(e["changed"] for e in v["spell_tape"]) for v in rows),
            directed_cast_halls=sum(v["spell_counts"].get("observed_hand_and_cast",0) > 0 for v in rows),
            targeted_halls=sum(v["spell_counts"].get("target",0) > 0 for v in rows))
    return dict(absolute=absolute,paired=paired,coverage=coverage,selected=dict(selected))


def admission(by_seed, role):
    gains = []
    for val in by_seed.values():
        comparisons = val["paired"][role]
        gains.append(comparisons["economic"]["estimate"][0])
        cov = val["coverage"][role]
        if min(gains[-1],comparisons["buy_body"]["estimate"][0]) <= 0 or cov["changed_halls"] < 16:
            return False
        if min(cov["directed_cast_halls"],cov["targeted_halls"],val["absolute"][role]["paid_then_buy_and_play_or_magnetize"]) < 8:
            return False
    return bool(np.mean(gains) >= .10)


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if not mix.read(OUT/"retention-held.json")["qualified"]:
            raise ValueError("Retention study did not qualify")
        engine, bank, cat, parents, ref = r.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields, groups = mix.fields(bank,raw)
        head = mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"operating-protocol.json", dict(code={p.name:r.train.sha(p) for p in (Path(__file__),Path(policy.__file__),
            Path(learn.__file__),Path(mix.games.__file__))}, engine=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"],
            seed_keys=KEYS, new_keys=NEW, groups=groups, head=head, economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            reference={s:rec[1] for s,rec in parents.items()}, retention=r.train.sha(OUT/"retention-locked.json"),
            accounting={s:r.train.sha(learn.accounting.OUT/f"{s}.json") for s in KEYS}, approved_effects=policy.BUFFS,
            hypothesis="Spell/item use accounted for 22.6%/20.0% of gross observed T8-to-T10 board additions; over 1,080 fitting roots/seed had at least one such addition. Rich public-card identity retention predicts two-turn occupancy better than body alone. Unlike learning a single minion's immediate battlecry, here the causal unit is buying a stat resource, actually resolving it and allocating subsequent qualified spells over three complete recruitment turns, with actual full-game returns.",
            exposure="At most one enrollment per new normal opening. After an autonomous paid upgrade, on T6..10 first ordinary END, refresh or purchase proposal where a whitelisted spell is affordable for positive gold, a hand slot is empty, no page action legal, and its ID is absent from visible hand. Never filter roots on eventual outcomes, targets, rank or whether the incumbent already intended the purchase. Sample 32 ordinary roots in each of 48 blocks/seed. Every fourth whole block held (384 roots), all five regimes per opening share the exact economic prefix, native opening and indexed opponent streams. Record ALL roots, source draws, accepted purchases, casts and target rewrites. No assertion that a unique visible ID is a persistent instance ID.",
            arms="Economic = unchanged. Target = retain economic acquisitions/cast timing but aim supported beneficial spells in the enrolled window. Buy = buy best observed nominal stat gain per actual gold from certified list at most once per turn, then attempt a legal cast of the uniquely matched acquired type on next ordinary decision; all actual targets economic. Buy_body combines buying with a body-only retention targeting model; buy_retention uses same intervention with rich public identity retention instead. Both target rules use the same source-specific doubling/Elemental modifiers, permanent attack/health, Shield, Windfury and Cleave, and require unique owned public ID/attributes with no identical shop or hand ambiguity. Incumbent when unresolved. The window is enrollment and next two recruit turns, after which full original Gen24 resumes. No forced payment. All costs are paid normally, including potential opportunity cost of substituting a spell for a minion purchase.",
            learning="For the first 36 preassigned fitting blocks/seed fit centered utility contrasts for the four interventions vs economic using all 1,152 normal starts, one per root with a public enrollment vector. Utility = -rank +2.1 first, ridge 24 except intercept 2. Commit both conditional policies before opening any reserved block. Select best predicted route only above .08 utility units, otherwise retain economic. No estimates for unavailable roots, which play the economic regime to terminal. Once chosen the complete bounded regime is fixed. Test this learned policy and fixed BUY_RETENTION as prespecified secondary, report all other controls.",
            gates="At 384 reserved ordinary starts/seed require positive mean rank gain vs economic AND buy_body in both seeds, equal-seed gain vs economic >=.10, >=16 changed roots, >=8 roots each with directed casts and targets per seed. Only a qualifying role enters a new 256-root full-field ordinary evaluation vs both original 6M, economic and matched controls; require the same gates plus both positive vs own original, own-seed mean improvement >=.10. A pass opens 40-source development only. Report full absolute raw rank, first/top4/eighth, behavior and fixed-library root intervals."))
        if mode == "register":
            return
        r.torch.set_num_threads(1)
        r.torch.cuda.set_per_process_memory_fraction(.24)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net = c.load_policy(head["path"],"cuda")
        experts = d.controls.experts(cat,raw)
        supply = {s:policy.Supply(cat,mix.read(OUT/str(s)/"retention.json"),mix.read(learn.accounting.OUT/f"{s}.json")) for s in KEYS}
        if not (OUT/"operating-fixture.json").exists():
            tests = {}
            for s in KEYS:
                if paused():
                    return
                k = mix.DEV_BLOCKS[0]
                base = play(engine,fields[0],net,experts[s],supply[s],k,32,"economic")
                known = c.read_gz(r.opening.OUT/"dev"/f"24-{s}"/f"{k}.json.gz")
                if any((a["native_seed"],a["actions"],a["placement"]) != (b["native_seed"],b["actions"],b["placement"])
                       for a,b in zip(base,known,strict=True)):
                    raise ValueError("Changed base deployment")
                active = play(engine,fields[0],net,experts[s],supply[s],k,32,"buy_retention")
                check([base,active])
                counts = Counter()
                for row in active:
                    counts.update(row["spell_counts"])
                tests[s] = dict(halls=32, eligible=sum(v["opportunity"] is not None for v in active), activity=counts)
            store.freeze(OUT/"operating-fixture.json",tests)
        tests = mix.read(OUT/"operating-fixture.json")
        if not all(v["eligible"] >= 4 and min(v["activity"].get(k,0) for k in ("changed_buy","observed_hand_and_cast","changed_target")) >= 2 for v in tests.values()):
            store.freeze(OUT/"retired.json",dict(reason="Insufficient native coverage to isolate acquisition and actual target changes in both seeds"))
            return
        for held in (False,True):
            for i in range(BLOCKS):
                if (i%4 == 3) != held:
                    continue
                for s in KEYS:
                    if paused():
                        return
                    p = OUT/str(s)/f"panel-{i:03d}.json.gz"
                    if p.exists():
                        continue
                    key = KEYS[s]+64*i
                    field = fields[previous.field_for(i)]
                    panel = [play(engine,field,net,experts[s],supply[s],key,N,k) for k in policy.ROLES]
                    check(panel)
                    c.gzip_write(p,panel)
                    print(s,i,"held" if held else "fit",5*N,"native spell-regime endgames",flush=True)
            if not held:
                for s in KEYS:
                    p = OUT/str(s)/"regimes.json"
                    if not p.exists():
                        store.freeze(p,fit(c.read_gz(OUT/str(s)/f"panel-{i:03d}.json.gz") for i in range(BLOCKS) if i%4 != 3))
                store.freeze(OUT/"regimes-locked.json",{s:r.train.sha(OUT/str(s)/"regimes.json") for s in KEYS})
        weights = {s:mix.read(OUT/str(s)/"regimes.json")["weights"] for s in KEYS}
        vals = {s:metrics([c.read_gz(OUT/str(s)/f"panel-{i:03d}.json.gz") for i in range(BLOCKS) if i%4 == 3],weights[s]) for s in KEYS}
        fresh = {k:admission(vals,k) for k in ("learned","buy_retention")}
        store.freeze(OUT/"operating-held.json",dict(by_seed=vals,eligible=fresh))
        if not any(fresh.values()):
            store.freeze(OUT/"normal"/"skipped.json",dict(reason="No eligible two-seed spell operating regime"))
            return
        results, original = {}, {}
        for s,(p,sha) in parents.items():
            r.train.old.expect_sha(p,sha)
            parent = c.load_policy(p,"cuda")
            blocks = []
            for key in NEW:
                if paused():
                    return
                dest = OUT/"normal"/f"{s}-{key}.json.gz"
                if not dest.exists():
                    panel = [play(engine,fields[0],net,experts[s],supply[s],key,32,k,weights[s]) for k in (*policy.ROLES,"learned")]
                    check(panel)
                    for group in zip(*panel,strict=True):
                        root = group[0]["opportunity"]
                        chosen = policy.selection(root["x"],weights[s]) if root else 0
                        if group[-1] != group[chosen]:
                            raise ValueError("Deployment does not reproduce locked regime choice")
                    *_, baseline = mix.games.rollout(engine,fields[0][0],parent,key,32,trace=True,source_order=fields[0][1])
                    c.gzip_write(dest,[*panel,baseline])
                blocks.append(c.read_gz(dest))
            original[s] = blocks
            results[s] = metrics([b[:len(policy.ROLES)] for b in blocks],weights[s])
        parent_tests = {}
        gate = {}
        for role,allowed in fresh.items():
            gains = []
            for s in KEYS:
                index = len(policy.ROLES) if role == "learned" else policy.ROLES.index(role)
                contrasts = {k:r.compare.interval(r.compare.compare([v[index] for v in original[s]],[b[-1] for b in original[k]],False)) for k in KEYS}
                parent_tests[f"{s}-{role}"] = contrasts
                gains.append(contrasts[s]["estimate"][0])
            gate[role] = bool(allowed and admission(results,role) and min(gains) > 0 and np.mean(gains) >= .10)
        store.freeze(OUT/"normal"/"results.json",dict(by_seed=results,parents=parent_tests,eligible_for_40=gate,
            parent_absolute={s:mix.dev.score(sum((v[-1] for v in blocks),[])) for s,blocks in original.items()}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","train"))
    main(parser.parse_args().mode)
