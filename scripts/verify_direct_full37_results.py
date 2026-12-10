"""Independent CPU audit of committed training states and the paired full-tavern experiment."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from verify_curriculum37_stage1_verdict import episode_seeds, read, sha
from verify_direct_full37_controls import PUBLIC, RUNS, same_model


REPORT = PUBLIC / "direct-full-from-zero"
RUN = RUNS / "direct-full-from-zero-v1"
BUDGETS = (1_000_000, 3_000_000, 6_000_000)
SEEDS = (19001, 29003)
TURNS = ("7", "8", "9")


def training(seed, limit, plan, control, exams):
    folder = RUN / f"seed-{seed}"
    origin = control["seeds"][str(seed)]
    assert sha(folder / "policy-0.pt") == origin["checked_policy_files"]["0"]["sha256"]
    sources = (origin["original_stage1"]["training_seed_base"], origin["original_stage2"]["training_seed_base"])
    amounts = [0, 0]
    counts = [0, 0]
    raw = games = resets = 0
    used_native_ids = set()
    for i, file in enumerate(sorted((folder / "updates").glob("*.json")), 1):
        row = read(file)
        total = sum(amounts)
        segment = int(total >= 3_000_000)
        window_seed = sources[segment] + counts[segment] * 10_000
        assert (int(file.stem), row["seed"], row["block"], row["block_iteration"]) == (
            i, window_seed, 1 + segment, counts[segment] + 1)
        assert row["reset_before_update"] == (total == 3_000_000)
        assert row["rejected"] == row["forced"] == row["ppo"]["skipped"] == 0
        quota = min(10_000, min(n for n in plan["quota_boundaries"] if n > total) - total)
        assert row["quota"] == quota and 0 < row["used"] == row["ppo"]["updates"] * 2500 <= quota
        assert row["collected"] >= quota and row["games"] == sum(row["rank_counts"])
        assert row["verified_empty_players"] == row["games"] * 8 and row["cold_cohorts"] * 64 == row["games"]
        native_ids = episode_seeds(window_seed, row["games"], 64)
        assert len(native_ids) == row["games"] and native_ids.isdisjoint(used_native_ids | exams)
        used_native_ids.update(native_ids)
        amounts[segment] += row["used"]
        counts[segment] += 1
        raw += row["collected"]
        games += row["games"]
        resets += int(row["reset_before_update"])
        if sum(amounts) >= limit:
            break
    assert sum(amounts) == limit and len(used_native_ids) == games and resets == int(limit > 3_000_000)
    rec = read(folder / f"milestone-{limit}.json")
    assert rec == read(REPORT / f"seed-{seed}-{limit}.json")
    model, state = folder / f"policy-{limit}.pt", folder / f"state-{limit}.pt"
    assert sha(model) == rec["policy_sha256"] and sha(state) == rec["state_sha256"]
    assert rec["parent_policy_sha256"] == origin["checked_policy_files"]["0"]["sha256"]
    archive = torch.load(state, map_location="cpu", weights_only=True, mmap=True)
    portable = torch.load(model, map_location="cpu", weights_only=True, mmap=True)
    same_model(archive["model"], portable["model"])
    assert all(torch.isfinite(t).all() for t in portable["model"].values())
    assert archive["identity"] == rec["identity"] and archive["parent_policy_sha256"] == rec["parent_policy_sha256"]
    assert portable["ppo_decisions"] == archive["ppo_decisions"] == rec["ppo_decisions"] == limit
    status = archive["status"]
    last_block = int(limit > 3_000_000)
    assert (status["games"], status["collected_decisions"], status["ppo_decisions"]) == (games, raw, limit)
    assert status["block_iteration"] == counts[last_block] and status["iteration"] == rec["iteration"] == sum(counts)
    assert status["optimizer_steps"] * 2500 == amounts[last_block] and status["total_optimizer_steps"] * 2500 == limit
    expect_next = sources[1] if limit == 3_000_000 else sources[last_block] + counts[last_block] * 10_000
    assert expect_next == status["next_rollout_seed"] == rec["next_rollout_seed"]
    assert archive["optimizer"]["param_groups"][0]["lr"] == .00015
    moments = archive["optimizer"]["state"]
    assert len(moments) == 140
    for slot in moments.values():
        assert int(slot["step"]) == status["optimizer_steps"]
        assert torch.isfinite(slot["exp_avg"]).all() and torch.isfinite(slot["exp_avg_sq"]).all()
    return dict(rounds=counts, effective=amounts, collected=raw, games=games, second_block_resets=resets,
                source_sha256=rec["parent_policy_sha256"], state_sha256=rec["state_sha256"],
                policy_sha256=rec["policy_sha256"])


def read_scores(field, label, meta, field_cfg):
    rows = []
    for offset in range(0, 256, 32):
        folder = REPORT / "games" / field / label / str(offset)
        receipt = read(folder / "receipt.json")
        raw = folder / "games.json.gz"
        assert receipt["raw_sha256"] == sha(raw)
        assert receipt["identity"] == dict(protocol=meta["protocol_sha256"], implementation=meta["implementation_sha256"],
                                           native="6c2afe6701810e7c", field=field, bank=field_cfg.get("bank_sha256"),
                                           label=label, policy_sha256=meta["checkpoint_sha256"][label],
                                           seed=field_cfg["first_seed"] + offset, count=32)
        batch = json.loads(gzip.decompress(raw.read_bytes()))
        assert [r["game"] for r in batch] == list(range(offset, offset + 32))
        rows.extend(batch)
    return rows


def hist(values):
    return dict(Counter(map(str, values)))


def free_summary(turns_by_game):
    eligible_game = taken_game = eligible_turn = taken_turn = eligible_action = taken_action = 0
    for data in turns_by_game:
        visits = [t["free_legal"] for t in data]
        accepts = [t["free_taken"] for t in data]
        assert all(0 <= a <= v for a, v in zip(accepts, visits, strict=True))
        eligible_action += sum(visits)
        taken_action += sum(accepts)
        eligible_turn += np.count_nonzero(visits)
        taken_turn += np.count_nonzero(accepts)
        eligible_game += any(visits)
        taken_game += any(accepts)
    result = {}
    for k, v, a in (("decision", eligible_action, taken_action), ("turn", eligible_turn, taken_turn),
                    ("game", eligible_game, taken_game)):
        result[k] = {"opportunities": v, "adoptions": a, "fraction": a / v if v else None}
    return result


def check_stats(rows, stats):
    ranks = np.array([r["placement"] for r in rows])
    assert all(1 <= rank <= 8 for rank in ranks)
    assert stats["mean"] == ranks.mean() and stats["first"] == (ranks == 1).sum()
    assert stats["top4"] == (ranks <= 4).sum() and stats["eighth"] == (ranks == 8).sum()
    firsts = []
    for row in rows:
        assert row["actions"] > 0 and row["outside_mask"] == row["rejected"] == 0
        turns, ups = row["upgrade_turns"], row["upgrades"]
        assert row["recruits_reached"] == sorted({int(k) for k in turns})
        offered = [e["turn"] for e in ups]
        assert offered == sorted(offered)
        assert all(str(e["turn"]) in turns and e["tier_before"] >= 1 and e["price"] >= 0 for e in ups)
        firsts.append(min(offered, default=None))
        assert firsts[-1] == row["first_voluntary_upgrade_turn"]
        for k, val in turns.items():
            assert val["free_taken"] == sum(e["turn"] == int(k) and e["price"] == 0 for e in ups)
    observed = [v for v in firsts if v is not None]
    assert stats["upgrade"] == dict(ever=len(observed), by_t9=sum(v <= 9 for v in observed),
                                    all_lobbies=len(rows), first_turn_counts=hist(observed),
                                    never_eliminated=sum(p != 1 and t is None for p, t in zip(ranks, firsts)),
                                    never_won=sum(p == 1 and t is None for p, t in zip(ranks, firsts)))
    assert stats["free_upgrade"] == free_summary([r["upgrade_turns"].values() for r in rows])
    observed_turns = set.union(*(set(r["upgrade_turns"]) for r in rows))
    assert set(stats["free_by_turn"]) == observed_turns
    for k in observed_turns:
        entries = [r["upgrade_turns"][k] for r in rows if k in r["upgrade_turns"]]
        assert stats["free_by_turn"][k] == dict(reached=len(entries), **free_summary([[e] for e in entries]))
    for k in TURNS:
        mid = stats["middle"][k]
        entries = [r["upgrade_turns"][k] for r in rows if k in r["upgrade_turns"]]
        ends = [r["end_recruit"][k] for r in rows if k in r["end_recruit"]]
        assert len(entries) == mid["reached"] and len(ends) == mid["snapshot_count"]
        for src, name in (("entry_tier", "entry_tier_counts"), ("entry_alive", "entry_alive_counts")):
            assert hist(e[src] for e in entries) == mid[name]
        for src, name in (("tier", "end_tier_counts"), ("board_size", "end_board_size_counts")):
            assert hist(e[src] for e in ends) == mid[name]
        assert mid["all_lobbies"] == len(rows)
        assert mid["first_upgrade_by_turn_in_reached"] == sum(k in r["upgrade_turns"] and t is not None and
                                                             t <= int(k) for r, t in zip(rows, firsts))
        for metric in ("tier", "board_size", "total_atk_hp"):
            if ends:
                assert np.median([e[metric] for e in ends]) == mid["median"][metric]
    return ranks


def pair(new, old, pub, draws):
    ranks = [np.array([r["placement"] for r in arm]) for arm in (new, old)]
    change = ranks[0] - ranks[1]
    interval = np.quantile(change[draws].mean(axis=1), [.025, .975])
    assert pub["mean_placement_difference"] == change.mean() and np.allclose(interval, pub["ci95"], rtol=0, atol=1e-12)
    for k, event in (("first", lambda r: r == 1), ("top4", lambda r: r <= 4), ("eighth", lambda r: r == 8)):
        d = np.subtract(event(ranks[0]).astype(int), event(ranks[1]))
        recorded = pub["rate_differences"][k]
        assert recorded["estimate"] == d.mean() and np.allclose(recorded["ci95"], np.quantile(d[draws].mean(1), [.025,.975]))
    for k in TURNS:
        d = np.array([int(k in a["upgrade_turns"]) - int(k in b["upgrade_turns"]) for a, b in zip(new, old)])
        mid = pub["middle"][k]
        assert mid["reached_rate_difference"] == d.mean() and np.allclose(mid["reached_rate_ci95"], np.quantile(d[draws].mean(1), [.025,.975]))
    for k, event in (
            ("voluntary_upgrade_ever", lambda r: bool(r["upgrades"])),
            ("voluntary_upgrade_by_t9", lambda r: any(e["turn"] <= 9 for e in r["upgrades"])),
            ("r9_tier1_among_reached", lambda r: r["upgrade_turns"]["9"]["entry_tier"] == 1 if "9" in r["upgrade_turns"] else None),
            ("r9_tier1_among_end_snapshots", lambda r: r["end_recruit"]["9"]["tier"] == 1 if "9" in r["end_recruit"] else None)):
        values = [np.array([np.nan if event(r) is None else int(event(r)) for r in arm]) for arm in (new, old)]
        reported = pub["upgrade_rate_differences"][k]
        if any(np.isnan(v).all() for v in values):
            assert reported == dict(estimate=None, ci95=None, valid_draws=0)
            continue
        proportions = []
        for v in values:
            sampled = v[draws]
            totals = np.isfinite(sampled).sum(axis=1)
            proportions.append(np.divide(np.nansum(sampled, axis=1), totals,
                                         out=np.full(len(totals), np.nan), where=totals > 0))
        dif = proportions[0] - proportions[1]
        assert reported["estimate"] == np.nanmean(values[0]) - np.nanmean(values[1])
        assert reported["valid_draws"] == int(np.isfinite(dif).sum())
        assert np.allclose(reported["ci95"], np.nanquantile(dif, [.025,.975]), rtol=0, atol=1e-12)
    return dict(mean_placement_difference=float(change.mean()), ci95=interval.tolist())


def verify(budget):
    study = read(REPORT / "training-protocol.json")
    plan = read(REPORT / "evaluation-protocol.json")
    controls = read(REPORT / "control-audit.json")
    report = REPORT / f"evaluation-paired-{budget}.json"
    pub = read(report)
    assert pub["cumulative_decisions"] == budget and pub["protocol_sha256"] == sha(REPORT / "evaluation-protocol.json")
    impl = REPORT / "evaluation-implementation.json"
    assert pub["implementation_sha256"] == sha(impl)
    for table in (read(impl), study["source_sha256"]):
        assert all(h == sha(Path(__file__).with_name(n)) for n, h in table.items())
    assert study == read(RUN / "protocol.json")
    ids = [episode_seeds(f["first_seed"], 256, 32) for f in plan["fields"].values()]
    assert len(set.union(*ids)) == 512 and set(pub["fields"]) == {"script","validation"}
    draws = np.random.Generator(np.random.PCG64(179)).integers(0,256,(10000,256))
    train = {str(s): training(s, budget, study, controls, set.union(*ids)) for s in SEEDS}
    labels = {"script": "native bot"}
    for seed in SEEDS:
        labels[f"{seed}-direct-{budget}"] = train[str(seed)]["policy_sha256"]
        old = controls["seeds"][str(seed)]["checked_policy_files"][str(budget)]
        assert old["sha256"] == sha(RUNS / old["path"])
        labels[f"{seed}-original-{budget}"] = old["sha256"]
    assert labels == pub["checkpoint_sha256"]
    estimates, lobby_sets = {}, {}
    for field, field_cfg in plan["fields"].items():
        f = pub["fields"][field]
        assert set(f["policies"]) == set(labels)
        raw = {}
        for label in labels:
            rows = read_scores(field, label, pub, field_cfg)
            check_stats(rows, f["policies"][label])
            ordered = [r["initial_sha256"] for r in rows]
            assert len(set(ordered)) == 256
            assert hashlib.sha256("".join(ordered).encode()).hexdigest() == f["ordered_lobby_sha256"]
            raw[label] = rows
        lobby_sets[field] = f["ordered_lobby_sha256"]
        estimates[field] = {str(s): pair(raw[f"{s}-direct-{budget}"], raw[f"{s}-original-{budget}"],
                                         f["direct_minus_original"][str(s)], draws) for s in SEEDS}
    assert len(set(lobby_sets.values())) == 2
    result = dict(cumulative_effective_per_seed=budget, training=train, evaluation_sha256=sha(report),
                  fixed_halls_per_field=256, scored_games_per_budget=2560, distinct_field_lobbies=lobby_sets,
                  scope="Whole paired halls on fixed policies and banks; CPU reaggregation from hashed game records.",
                  direct_minus_original=estimates)
    out = REPORT / f"independent-{budget}.json"
    if out.exists():
        assert result == read(out)
    else:
        temporary = out.with_suffix(".partial")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for limit in ((args.budget,) if args.budget else BUDGETS):
        verified = verify(limit)
        print(f"Verified {limit:,} effective decisions per seed and {verified['scored_games_per_budget']:,} scores.")
