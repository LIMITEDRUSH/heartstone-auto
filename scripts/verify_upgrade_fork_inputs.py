"""Verify the frozen 6M inputs and separation of the 48 diagnostic hall IDs on CPU."""
import hashlib

import evaluate_direct_full37 as main_exam


def main():
    pilot, audit, run = main_exam.pilot, main_exam.audit, main_exam.run
    parent = audit.read(main_exam.PROTOCOL)
    n, start = 48, 1_791_000_000
    probe = dict(parent, games_per_field_per_policy=n, lobbies_per_block=n,
                 fields={"diagnostic": dict(first_seed=start)})
    ids = audit.episode_seeds(start, n, n)
    training = main_exam.seed_audit(probe, 6_000_000, direct=True)
    past = dict(direct=[(f["first_seed"], parent["games_per_field_per_policy"])
                        for f in parent["fields"].values()],
                pilot=[(f["first_seed"], 128) for f in audit.read(pilot.PROTOCOL)["fields"].values()],
                original_evaluations=[(s, 128) for s in run.exam.prior.VALIDATION_SEEDS.values()]
                        + [(s, 256) for v in run.exam.prior.CONFIRMATION_SEEDS.values() for s in v.values()]
                        + [(s, 128) for v in run.exam.DISCOVERY.values() for s in v.values()]
                        + [(s, 256) for v in run.exam.CONFIRMATION.values() for s in v.values()]
                        + [(s, 256) for s in run.TESTS.values()])
    for batches in past.values():
        if any(ids & audit.episode_seeds(seed, count, 32) for seed, count in batches):
            raise ValueError("Diagnostic initial hall previously evaluated")
    if len(ids) != n:
        raise ValueError("Repeated new diagnostic hall")
    checked_exam = main_exam.REPORT / "independent-6000000.json"
    verified = audit.read(checked_exam)
    run.old.expect_sha(main_exam.REPORT / "evaluation-paired-6000000.json", verified["evaluation_sha256"])
    policies = {}
    for seed in parent["seeds"]:
        path, fingerprint = main_exam.get_weight("direct", seed, 6_000_000)
        if fingerprint != verified["training"][str(seed)]["policy_sha256"]:
            raise ValueError("Direct checkpoint disagrees with the verified primary endpoint")
        policies[str(seed)] = dict(sha256=fingerprint, filename=path.name)
    bank = pilot.DATA / "banks/validation.json"
    release = parent["fields"]["validation"]
    run.old.expect_sha(bank, release["bank_sha256"])
    metadata = audit.read(bank)
    if (metadata["role"] != "validation" or len(set(metadata["source_games"])) != 40
            or pilot.group_hash(metadata["source_games"]) != release["source_set_sha256"]
            or any(row["split"] != "validation" for row in metadata["rows"])):
        raise ValueError("Unexpected Firestone validation role or source IDs")
    output = dict(build=parent["build"], native=parent["native"], policies=policies,
                  previous_primary_verification_sha256=audit.sha(checked_exam),
                  native_hall_count=n, batch_width=n, initial_batch_seed=start,
                  initial_episode_ids_sha256=hashlib.sha256(b"".join(i.to_bytes(8, "little")
                                                                    for i in sorted(ids))).hexdigest(),
                  training_overlap_audit=training, old_exam_native_id_overlaps=0,
                  earlier_exam_fields={k: len(v) for k, v in past.items()},
                  bank_sha256=release["bank_sha256"], validation_source_games=40,
                  validation_boards=release["boards"])
    run.freeze(main_exam.REPORT.parent / "upgrade-forks/input-audit.json", output)
    print(f"Verified {n} diagnostic halls, both frozen weights, and the 40-source validation bank.")


if __name__ == "__main__":
    main()
