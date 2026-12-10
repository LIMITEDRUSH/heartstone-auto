"""Replay the illustrative growth cases, changing only their first post-upgrade decision."""
from unittest.mock import patch

import report_recruit_plans37 as report
import test_recruit_plans37 as test


def first_change_only(arm, step, elapsed, f, cards, mask, scores, catalog, meta, refreshed):
    preferred = int(scores.argmax())
    if not step:
        return test.L.A_UPGRADE, "initial_upgrade"
    planned = meta["probe"]
    if planned is None or step != planned["step"]:
        return preferred, "model"
    action = planned["plan"]["index"]
    if (not mask[action] or preferred != planned["policy"]["index"]
            or test.recruit._int(f[0], 20) != planned["turn"]
            or test.action_detail(action, f, cards, catalog) != planned["plan"]
            or test.action_detail(preferred, f, cards, catalog) != planned["policy"]):
        raise ValueError("Single-action replay no longer reaches the original decision")
    return action, "isolated_first_post_upgrade_change"


def main():
    protocol_path = test.REPORT / "protocol.json"
    protocol = report.read(protocol_path)
    digest = test.store.FINGERPRINT(protocol_path)
    engine = test.capture.direct.run.exam.full_environment()
    test.torch.set_num_threads(2)
    bank = test.capture.direct.pilot.validation_bank(engine, report.read(test.capture.direct.PROTOCOL))
    catalog = test.recruit.RecruitCatalog(test.orjson.loads(engine.catalog_json()))
    result = dict(protocol_sha256=digest,
                  source_sha256=test.store.FINGERPRINT(test.Path(__file__)),
                  scope="Illustrative outcome-selected cases and their original four paired futures. "
                  "After root upgrade, change only the first action that the growth plan changed. "
                  "Every subsequent action returns to the frozen policy. This uses no fresh futures.",
                  policies={})
    for seed in test.capture.MODELS:
        public, indexed = report.load(seed, protocol, digest)
        source = report.case_choice("growth", [m for m in public["states"] if m["stratum"] == "growth"], indexed)
        ref = [indexed[source["state_id"], future, "grow"] for future in test.FUTURES]
        targets = [next((r for r in row["overrides"] if r["step"] > 0), None) for row in ref]
        staged = [dict(source, probe=target, probe_future=future) for future, target in enumerate(targets)]
        archive = test.LOCAL / f"states-{seed}.json.gz"
        if test.store.FINGERPRINT(archive) != public["archive_sha256"]:
            raise ValueError("Unexpected saved state archive")
        path, _ = test.capture.direct.get_weight("original", seed, test.BUDGET)
        model = test.capture.load_policy(path, "cuda")
        with patch.object(test, "select_plan", first_change_only):
            rows = test.play_shard(engine, model, bank, catalog, public, test.capture.read_gz(archive), staged,
                                   lambda m, f, a: a == "grow" and f == m["probe_future"])
        baseline = [indexed[source["state_id"], f, "upgrade_only"] for f in test.FUTURES]
        for row, base, target in zip(rows, baseline, targets, strict=True):
            changes = [e for e in row["overrides"] if e["step"] > 0]
            if row["restore_sha256"] != base["restore_sha256"] or len(changes) != int(target is not None):
                raise ValueError("Unexpected root or number of action overrides")
            if target is not None and changes[0] | {"reason": target["reason"]} != target:
                raise ValueError("Isolated change differs from the recorded growth intervention")
            if target is None and row["suffix_sha256"] != base["suffix_sha256"]:
                raise ValueError("A replay without an override changed its trajectory")
        result["policies"][seed] = dict(state_id=source["state_id"], targets=targets,
            upgrade_only=[r["placement"] for r in baseline], first_change_only=[r["placement"] for r in rows],
            complete_growth_plan=[r["placement"] for r in ref], isolated_branches=rows)
        print(seed, source["state_id"], result["policies"][seed]["first_change_only"], flush=True)
        del model
        test.torch.cuda.empty_cache()
    test.store.save_json(test.REPORT / "single-action-probe.json", result)


if __name__ == "__main__":
    main()
