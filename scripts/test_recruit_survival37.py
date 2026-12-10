"""Supplement the recruitment test with late, low-health source situations."""
from pathlib import Path
import sys

import test_recruit_plans37 as test


BASE_REPORT, BASE_LOCAL = test.REPORT, test.LOCAL
L, recruit = test.L, test.recruit


def low_health_root(f, cards, mask, catalog):
    turn, tier = recruit._int(f[0], 20), recruit._int(f[10], 6)
    life = recruit._int(f[5], 40) + recruit._int(f[6], 20)
    if not (8 <= turn <= 11 and 0 < life <= 20 and tier == 1
            and f[L.F["pending"][0]] and mask[L.A_UPGRADE]):
        return None
    shop, weak, size = test.action_context(f, cards, mask, catalog)
    action, offer = test.best_tempo(shop, weak, size)
    if action is not None:
        return "survival", action, offer, shop, life
    if size < L.N_BOARD:
        for i, (key, row) in enumerate(zip(recruit._cards(cards, "hand"),
                                           recruit._rows(f, "hand"), strict=True)):
            start = L.A_PLAY + i*L.N_POS
            playable = test.np.flatnonzero(mask[start:start+L.N_POS])
            if key and row[1] and len(playable):
                return "survival", int(start+playable[-1]), None, shop, life
    return None


def lock_protocol(engine):
    original = test.capture.direct.audit.read(BASE_REPORT / "protocol.json")
    if (engine.game_version(), engine.build_info()["source_hash"]) != (original["build"], original["native"]):
        raise ValueError("Wrong engine for supplementary test")
    path = Path(__file__)
    original.update(diagnostic_seed=test.FIRST_SEED, halls_per_policy=test.HALLS,
                    max_per_stratum=test.MAX_PER_STRATUM, paired_futures=list(test.FUTURES),
                    source_sha256=original["source_sha256"] | {path.name:test.store.FINGERPRINT(path)},
                    selection="Supplementary low-health cohort. Sample first ordinary one-tier state per hall "
                    "with legal upgrade, 1–20 health plus armor, turn 8–11, and a visible qualifying tempo "
                    "purchase/replacement or a legal minion play into a free board slot. Select halls by "
                    "fixed salted hash; never read outcomes for selection.",
                    randomness="0 natural; 1–2 independently keyed future streams shared within each state.")
    file = test.REPORT / "protocol.json"
    test.store.freeze(file, original)
    return test.store.FINGERPRINT(file)


def configure():
    test.REPORT, test.LOCAL = BASE_REPORT / "late-survival", BASE_LOCAL / "late-survival"
    test.FIRST_SEED, test.HALLS = 1_806_220_000, 64
    test.STRATA, test.MAX_PER_STRATUM, test.FUTURES = ("survival",), 8, range(3)
    test.root_condition, test.lock_protocol = low_health_root, lock_protocol


def main():
    configure()
    if "--report" in sys.argv:
        import report_recruit_plans37 as report

        report.GROUP["survival"] = "晚期低血量"
        outputs = report.read(test.REPORT / "protocol.json")
        digest = test.store.FINGERPRINT(test.REPORT / "protocol.json")
        result = {}
        for seed in test.capture.MODELS:
            manifest, rows = report.load(seed, outputs, digest)
            state = report.case_choice("tempo", manifest["states"], rows)
            result[seed] = dict(eligible=manifest["eligible_halls"],
                                results=report.group_summary(manifest["states"], rows),
                                case=report.case_stats(state, rows))
        test.store.save_json(test.REPORT / "summary.json", result)
        print(f"Verified low-health supplement for {len(result)} policies.")
    else:
        test.run(smoke=False)


if __name__ == "__main__":
    main()
