"""Replicate two historical gains and two harms from the atomic post-upgrade buy contrast."""

import argparse
from itertools import product
from math import comb
from pathlib import Path
from unittest.mock import patch

import evaluate_post_upgrade_buy37 as trial


OUT = trial.OUT.parent / "post-upgrade-buy-case-replication-v1"
FUTURES = tuple(range(2401, 2433))
ARENA = 2_018_000_000
routes, c, np, fnd = trial.routes, trial.c, trial.np, trial.fnd
sha = routes.store.FINGERPRINT


def key(*tokens):
    return fnd.keyed("post-upgrade-buy-case-replication-v1", *tokens)


def sources():
    protocol_path = trial.OUT / "protocol.json"
    historical = routes.read(protocol_path)
    old_digest = sha(protocol_path)
    evidence_path = trial.OUT / "evidence.json"
    evidence = routes.read(evidence_path)
    if (evidence["protocol_sha256"] != old_digest or set(historical["futures"]) & set(FUTURES)
            or set(historical["native_starts"].values()) & {ARENA}):
        raise ValueError("Historical protocol and new streams must be distinct and intact")
    for name, digest in historical["source_sha256"].items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise ValueError(f"Frozen source implementation changed: {name}")
    members, archives, digests, rows = [], {}, {}, []
    for seed in trial.STARTS:
        manifest_path = trial.OUT / f"roots-{seed}.json"
        archive_path = trial.OUT / f"states-{seed}.json.gz"
        manifest = routes.read(manifest_path)
        if (manifest["protocol_sha256"] != old_digest or manifest["archive_sha256"] != sha(archive_path)
                or evidence["source_manifests"][str(seed)] != sha(manifest_path)):
            raise ValueError(f"Exact source archive and receipt mismatch for seed {seed}")
        members.extend(manifest["items"])
        archives[seed] = c.read_gz(archive_path)
        digests[str(seed)] = dict(manifest=sha(manifest_path), archive=manifest["archive_sha256"])
    for name, digest in evidence["raw_receipt_sha256"].items():
        path = trial.OUT / "raw" / name
        receipt_path = path.with_suffix(".receipt.json")
        receipt = routes.read(receipt_path)
        if sha(receipt_path) != digest or receipt["sha256"] != sha(path) or receipt["protocol_sha256"] != old_digest:
            raise ValueError(f"Historical paired terminal receipt mismatch at {name}")
        rows.extend(c.read_gz(path))
    table = trial.read_pair_rows(rows, members)
    candidates = []
    for m in members:
        if m["choice"] != "model-declines":
            continue
        d = sum(table[m["id"], f, "alternative-now"]["placement"]
                - table[m["id"], f, "buy-now"]["placement"] for f in historical["futures"])
        candidates.append(dict(id=m["id"], seed=m["seed"], native_seed=m["native_seed"],
                               original_paired_sum=d, original_effect=d / len(historical["futures"])))
    picks = []
    for direction, multiplier in (("gain", 1), ("harm", -1)):
        pool = sorted((m for m in candidates if multiplier * m["original_paired_sum"] > 0),
                      key=lambda m: (-multiplier * m["original_paired_sum"], m["id"]))
        if len(pool) < 2:
            raise ValueError(f"Need two independent candidate roots for {direction}")
        strongest = pool[0]
        second = min((m for m in pool[1:] if m["original_paired_sum"] == pool[1]["original_paired_sum"]),
                     key=lambda m: (m["seed"] == strongest["seed"], m["id"]))
        picks.extend(dict(r, direction=direction) for r in (strongest, second))
    if len({m["native_seed"] for m in picks}) != 4:
        raise ValueError("Case replication must use four independent source lobbies")
    return historical, old_digest, sha(evidence_path), members, archives, digests, picks


def lock(historical, old_digest, evidence_sha, archives, picks):
    spec = dict(
        source_protocol_sha256=old_digest, source_evidence_sha256=evidence_sha, archives=archives,
        source_sha256={Path(p).name: sha(Path(p)) for p in (__file__, trial.__file__, trial.stats.__file__)},
        build=historical["build"], native=historical["native"], weights=historical["weights"],
        train_bank=historical["train_bank"], futures=FUTURES, arena=ARENA, cases=picks, arms=trial.ARMS,
        selection="Only original primary model-decline roots. Within each direction, choose the two "
                  "largest signed exact paired placement sums. Break first-place ties by root ID. "
                  "Among exact ties at second place prefer a different checkpoint from the first case, "
                  "then smallest root ID. No case repeats.",
        paired_design="Common exact state after actual Upgrade. Same original buy and excluded-action "
                      "alternative for each case, then unrestricted original policy in both arms. "
                      "Use the new experiment namespace for both native and recorded-opponent RNG keys.",
        test="Report case-specific placement advantage, paired bootstrap 95% intervals, two nonoverlapping "
             "16-future halves in order and the one-sided exact sign test conditional on non-ties, oriented "
             "toward the preselected direction. Holm familywise correction over all four case tests. "
             "Case replication requires corrected p ≤ .05, an oriented 95% lower bound above zero, and "
             "strictly positive means in both halves. The claims are conditional on the selected roots "
             "and fixed continuation policy and opponent data.")
    path = OUT / "protocol.json"
    routes.store.freeze(path, spec)
    return sha(path)


def case_stats(picks, table):
    cases = []
    for p in picks:
        case = p["id"]
        x = routes.pair_delta(table, case, "buy-now", "alternative-now", FUTURES)
        rng = np.random.default_rng(key("boot", case))
        ci = np.quantile(x[rng.integers(0, len(x), size=(10_000, len(x)))].mean(1), (0.025, 0.975))
        halves = [float(half.mean()) for half in np.split(x, 2)]
        direction = 1 if p["direction"] == "gain" else -1
        wins, losses = int((direction * x > 0).sum()), int((direction * x < 0).sum())
        n = wins + losses
        pvalue = sum(comb(n, i) for i in range(wins, n + 1)) / 2 ** n
        cases.append(dict(p, effect=float(x.mean()), ci95=ci.tolist(), half_means=halves,
                          oriented_ci95=np.sort(direction * ci).tolist(),
                          oriented_half_means=[v * direction for v in halves],
                          favorable=wins, unfavorable=losses, ties=len(x) - n, one_sided_sign_p=pvalue,
                          control_original_same_turn=sum(
                              table[case, f, "alternative-now"]["original_entity_purchase"] is not None for f in FUTURES),
                          paired_placement_differences=x.tolist()))
    adjusted = 0.0
    for i, result in enumerate(sorted(cases, key=lambda r: (r["one_sided_sign_p"], r["id"]))):
        adjusted = max(adjusted, min(1.0, result["one_sided_sign_p"] * (len(cases) - i)))
        result["holm_p"] = adjusted
        result["replicated"] = (adjusted <= 0.05 and result["oriented_ci95"][0] > 0
                                and min(result["oriented_half_means"]) > 0)
    return cases


def run(mode):
    routes.torch.set_num_threads(2)
    historical, old_digest, evidence_sha, members, archive, archive_shas, picks = sources()
    engine, bank, catalog, paths, reference = trial.post.inputs()
    if (historical["train_bank"] != reference["replay_banks"]["warmstart"]
            or any(historical[k] != reference[k] for k in ("weights", "build", "native"))):
        raise ValueError("Historical checkpoint or frozen train-only opponent bank changed")
    digest = lock(historical, old_digest, evidence_sha, archive_shas, picks)
    if mode == "prepare":
        print(f"Locked {[(r['id'], r['direction'], r['original_effect']) for r in picks]}", flush=True)
        return
    routes.torch.cuda.set_per_process_memory_fraction(0.30)
    table, raw_shas = {}, {}
    by_id = {m["id"]: m for m in members}
    with patch.multiple(trial, FUTURES=FUTURES, ARENA=ARENA, key=key):
        for seed in sorted({m["seed"] for m in picks}):
            model = c.load_policy(paths[seed][0], "cuda")
            for item in picks:
                if item["seed"] != seed:
                    continue
                meta = by_id[item["id"]]
                path = OUT / "raw" / f"{meta['id']}.json.gz"
                batch = list(product([meta], FUTURES, trial.ARMS))
                expected = dict(protocol_sha256=digest, roots=[meta["id"]], rows=len(batch))
                rows = routes.replay_shard(path, expected,
                    lambda: trial.rollout(engine, model, bank, catalog, archive[seed], batch))
                table.update(trial.read_pair_rows(rows, [meta]))
                raw_shas[path.name] = sha(path.with_suffix(".receipt.json"))
                print(f"{meta['id']}: {len(rows)} exact native terminals", flush=True)
            del model
    if len(table) != len(picks) * len(FUTURES) * len(trial.ARMS):
        raise ValueError("Case replication terminal ledger is incomplete")
    cases = case_stats(picks, table)
    routes.store.freeze(OUT / "evidence.json", dict(protocol_sha256=digest, cases=cases, terminal_rows=len(table),
                                                  raw_receipt_sha256=raw_shas))
    print([(r["id"], r["effect"], r["ci95"], r["holm_p"], r["replicated"]) for r in cases], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    run(parser.parse_args().mode)
