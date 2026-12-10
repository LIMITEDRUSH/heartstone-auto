"""Independently retest four locked local upgrade-only effects from the stabilizer study."""
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import evaluate_upgrade_stabilizer37 as study
from report_post_triple37 import sign_test, stratified


routes, c, L, np, fnd = study.routes, study.c, study.L, study.np, study.fnd
OUT = study.OUT.parent / "stabilizer-upgrade-local-replication-v1"
ARMS = ("model", "upgrade")
FUTURES = tuple(range(401, 433))
OLD_FUTURES = study.PHASES["confirm"][2]


def key(*tokens):
    return fnd.keyed("stabilizer-upgrade-local-replication-v1", *tokens)


def new_stream(archive, meta, future):
    snap = fnd.fork.rerandomized_data(archive[meta["id"]], meta, 0)
    game = dict(snap["native"]["game"], rng={"s": [key("native", meta["id"], future, i) for i in range(4)]})
    return dict(snap, native=dict(snap["native"], game=game), sampler_seed=key("seats", meta["id"], future))


def old_evidence():
    source = study.OUT / "confirm"
    evidence_path = study.OUT / "run-evidence.json"
    evidence = routes.read(evidence_path)
    original = routes.store.FINGERPRINT(study.OUT / "protocol.json")
    if original != evidence["protocol_sha256"] or set(OLD_FUTURES) & set(FUTURES):
        raise ValueError("Invalid source protocol or overlapping future identifiers")
    records, roots, archives, receipts = [], [], {}, {}
    for seed in routes.MODELS:
        manifest = source / f"roots-{seed}.json"
        archive = source / f"states-{seed}.json.gz"
        m = routes.read(manifest)
        if m["protocol_sha256"] != original or m["archive_sha256"] != routes.store.FINGERPRINT(archive):
            raise ValueError("Source manifest or native archive mismatch")
        choices = m["items"]
        archives[seed] = c.read_gz(archive)
        if set(archives[seed]) != {r["id"] for r in choices} or Counter(r["group"] for r in choices) != {"free":8,"paid":8}:
            raise ValueError("Wrong original root allocation")
        roots.extend(choices)
        receipts[str(seed)] = dict(manifest=routes.store.FINGERPRINT(manifest), state_archive=m["archive_sha256"])
        for offset in range(0, len(choices), 2):
            shard = source / "raw" / f"{seed}-{offset:02d}.json.gz"
            receipt = shard.with_suffix(".receipt.json")
            if routes.store.FINGERPRINT(receipt) != evidence["raw_receipts"][receipt.relative_to(study.OUT).as_posix()]:
                raise ValueError("Old shard receipt differs")
            values = routes.read(receipt)
            ids = [r["id"] for r in choices[offset:offset+2]]
            expected = set(product(ids, OLD_FUTURES, study.ARMS))
            if values != dict(protocol_sha256=original, seed=seed, phase="confirm", rows=len(expected),
                              roots=ids, sha256=routes.store.FINGERPRINT(shard)):
                raise ValueError("Old terminal shard differs")
            sample = c.read_gz(shard)
            if set(routes.index_pairs(sample)) != expected or any(x["illegal"] or x["rejected"] for x in sample):
                raise ValueError("Invalid old branch coverage")
            records.extend(sample)
    if len({r["native_seed"] for r in roots}) != 32:
        raise ValueError("Historical roots must be 32 independent native lobbies")
    return roots, archives, routes.index_pairs(records), receipts, routes.store.FINGERPRINT(evidence_path)


def selection(roots, table):
    selected = []
    for arm, other in (ARMS, ARMS[::-1]):
        candidates = []
        for root in roots:
            x = routes.pair_delta(table, root["id"], arm, other, OLD_FUTURES)
            halves = [float(a.mean()) for a in np.split(x, 2)]
            if x.mean() > 0:
                candidates.append(dict(id=root["id"], seed=root["seed"], group=root["group"], direction=arm,
                                       comparator=other, screen_lead=float(x.mean()), screen_halves=halves,
                                       screen_direction_in_both_halves=min(halves)>0))
        candidates.sort(key=lambda x: (not x["screen_direction_in_both_halves"], -x["screen_lead"], x["id"]))
        if len(candidates)<2:
            raise ValueError("Could not lock two historical leads per direction")
        selected.extend(candidates[:2])
    return selected


def analyze(choices, lookup, table):
    results = []
    for selected in choices:
        m = lookup[selected["id"]]
        direction, other = selected["direction"], selected["comparator"]
        x = routes.pair_delta(table, m["id"], direction, other, FUTURES)
        estimate = stratified([x], f"local_upgrade_replication.{m['id']}")
        halves = [float(a.mean()) for a in np.split(x, 2)]
        related = {arm: [table[m["id"], f, arm]["placement"] for f in FUTURES] for arm in ARMS}
        win, tie = int((x>0).sum()), int((x==0).sum())
        preferred = L.A_UPGRADE if direction == "upgrade" else m["model_action"]
        comparator = L.A_UPGRADE if other == "upgrade" else m["model_action"]
        results.append(dict(selected, rank_advantage=estimate["mean"], rank_advantage_ci95=estimate["ci95"],
                            halves=halves, wins=win, ties=tie, losses=len(x)-win-tie, sign_p=sign_test(x),
                            effect_pass=bool(estimate["mean"]>=.5 and estimate["ci95"][0]>0 and min(halves)>0),
                            placements=related, preferred_action=preferred, comparator_action=comparator,
                            native_seed=m["native_seed"], root=m["root"], target=m["target"],
                            mean_terminal_reward_advantage=estimate["mean"]*(2/7)))
    holm = 0.0
    for i, item in enumerate(sorted(results, key=lambda d: (d["sign_p"], d["id"]))):
        holm = max(holm, min(1.0, item["sign_p"]*(len(results)-i)))
        item.update(holm_p=holm, qualified=bool(item["effect_pass"] and holm<=.05))
    return results


def run():
    roots, archives, original_table, receipts, evidence_sha = old_evidence()
    choices = selection(roots, original_table)
    protocol_path = OUT / "protocol.json"
    routes.store.freeze(protocol_path, dict(
        original_evidence_sha256=evidence_sha, original_roots=receipts,
        source_sha256={Path(p).name: routes.store.FINGERPRINT(Path(p)) for p in (__file__, study.__file__, c.__file__)},
        futures=FUTURES, arms=ARMS, training_scope="Same frozen two checkpoint training fields and 185 replay opponents.",
        selection="From 32 previous source lobbies, take two strongest mean advantages per direction on the original "
                  "12 held-future pairs; prefer strictly agreeing direction in both halves, then mean, then root ID. "
                  "Lock selection before fresh outcomes. No fresh native roots and no training labels.",
        assignment="Compare raw frozen greedy to immediate Upgrade then the same unrestricted frozen policy from "
                   "the exact archived starting state, with a shared new RNG namespace for native and opponent draws.",
        verification="Require 32 native terminal paired futures per root. Preassigned direction must lead by at least "
                     "0.50 placements, have positive means in both 16-future halves and a paired 95% percentile lower "
                     "bound above zero. One-sided exact binomial sign tests among non-ties, Holm familywise adjustment "
                     "across all four directions, alpha 0.05. Any success describes a single reused archived root.",
    ))
    digest = routes.store.FINGERPRINT(protocol_path)
    routes.store.freeze(OUT / "selection.json", dict(protocol_sha256=digest, chosen=choices))
    for picked in choices:
        print(f"Locked {picked['id']} {picked['direction']} {picked['screen_lead']:+.3f} {picked['screen_halves']}", flush=True)
    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, _ = study.post.inputs()
    lookup = {r["id"]: r for r in roots}
    rows, hashes = [], {}
    with patch.object(study, "branch_state", new_stream):
        for seed in routes.MODELS:
            model = c.load_policy(paths[seed][0], "cuda")
            for chosen in (x for x in choices if x["seed"] == seed):
                m = lookup[chosen["id"]]
                cases = list(product((m,), FUTURES, ARMS))
                shard = OUT / "raw" / f"{m['id']}.json.gz"
                expected = dict(protocol_sha256=digest, seed=seed, root_id=m["id"], rows=len(cases))
                raw = routes.replay_shard(shard, expected, lambda: study.rollout(engine, model, bank, catalog, archives[seed], cases))
                if (set(routes.index_pairs(raw)) != set(product((m["id"],), FUTURES, ARMS))
                        or len({x["root_sha"] for x in raw}) != len(FUTURES)
                        or any(x["delivery_failure"] or x["actions"][0] != (L.A_UPGRADE if x["arm"] == "upgrade" else m["model_action"])
                               for x in raw)):
                    raise ValueError("Local replication failed exact-action delivery or pairing")
                rows.extend(raw)
                p = shard.with_suffix(".receipt.json")
                hashes[p.relative_to(OUT).as_posix()] = routes.store.FINGERPRINT(p)
                print(f"Verified {m['id']}: {len(raw)} native terminal branches", flush=True)
    results = analyze(choices, lookup, routes.index_pairs(rows))
    routes.store.freeze(OUT / "evidence.json", dict(protocol_sha256=digest, raw_receipts=hashes, roots=4,
                        independent_futures_per_root=len(FUTURES), terminal_rows=len(rows), cases=results,
                        qualifies=dict(Counter(r["direction"] for r in results if r["qualified"]))))


if __name__ == "__main__":
    run()
