"""Protect or repair exact milestone bytes for the direct-full curriculum contrast."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
import train_direct_full37 as training

old = training.old
storage = training.storage


def matches(path, expected):
    return path.is_file() and training.first.digest(path) == expected


def verified_copy(source, dest, expected):
    """Verify the actual bytes before the durable replacement becomes visible."""
    def write(out):
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                out.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Source checksum mismatch: {source}")
    storage.durable(dest, write)
    old.expect_sha(dest, expected)


def receipt(root, public, seed, budget):
    src = root / f"seed-{seed}/milestone-{budget}.json"
    meta = old.get_json(src)
    spec = old.get_json(root / "protocol.json")
    if (meta != old.get_json(public / f"seed-{seed}-{budget}.json") or
            spec != old.get_json(public / "training-protocol.json") or meta["identity"] != old.hash_json([spec, seed])
            or (meta["seed"], meta["ppo_decisions"]) != (seed, budget)
            or meta["parent_policy_sha256"] != spec["seeds"][str(seed)]["initial_policy_sha256"]):
        raise ValueError("Milestone receipts or protocol disagree")
    return meta


def paths(meta):
    budget = meta["ppo_decisions"]
    return ((f"policy-{budget}.pt", meta["policy_sha256"]), (f"state-{budget}.pt", meta["state_sha256"]))


def protect(folder, backup, meta):
    for name, sha in paths(meta):
        src, dest = folder / name, backup / name
        old.expect_sha(src, sha)
        if not matches(dest, sha) or os.path.samefile(src, dest):
            verified_copy(src, dest, sha)
        if os.path.samefile(src, dest):
            raise ValueError("Backup and canonical file share storage")
    storage.freeze(backup / f"milestone-{meta['ppo_decisions']}.json", meta)


def repair(folder, backup, meta):
    budget = meta["ppo_decisions"]
    if old.get_json(backup / f"milestone-{budget}.json") != meta:
        raise ValueError("Backup receipt differs")
    files = paths(meta)
    for name, sha in files:
        old.expect_sha(backup / name, sha)
    repaired = []
    for name, sha in files:
        if not matches(folder / name, sha):
            verified_copy(backup / name, folder / name, sha)
            repaired.append(name)
    iteration = meta["iteration"]
    gen = folder / f"gen-{iteration:07d}.pt"
    archived = sorted(folder.glob("gen-*.json"), reverse=True)
    # Do not recreate a normally pruned generation. A terminal lost receipt can
    # be recovered even if neither generation file exists.
    if gen.exists() or gen.with_suffix(".json").exists() or not archived or gen.stem >= archived[0].stem:
        if not matches(gen, meta["state_sha256"]):
            verified_copy(backup / f"state-{budget}.pt", gen, meta["state_sha256"])
            repaired.append(gen.name)
        seal = dict(sha256=meta["state_sha256"], identity=meta["identity"], ppo_decisions=budget)
        try:
            prior_seal = old.get_json(gen.with_suffix(".json"))
        except (FileNotFoundError, ValueError):
            prior_seal = None
        if prior_seal != seal:
            storage.save_json(gen.with_suffix(".json"), seal)
            repaired.append(gen.with_suffix(".json").name)
    return repaired


def exercise(root, backup, meta):
    """Damage only fresh test files. The source run and backup are opened read-only."""
    seed, budget = meta["seed"], meta["ppo_decisions"]
    iteration = meta["iteration"]
    if budget != 10_000:
        raise ValueError("Fault test uses the genuine first-update checkpoint")
    source = root / f"seed-{seed}"
    zero = old.get_json(source / "milestone-0.json")
    spec = old.get_json(root / "protocol.json")
    loader = old.load_policy
    with tempfile.TemporaryDirectory(dir=root) as temp, ExitStack() as stack:
        sandbox = Path(temp)
        folder = sandbox / f"seed-{seed}"
        folder.mkdir()
        os.link(source / "state-0.pt", folder / "gen-0000000.pt")
        storage.save_json(folder / "gen-0000000.json", dict(sha256=zero["state_sha256"],
                          identity=zero["identity"], ppo_decisions=0))
        gen = folder / f"gen-{iteration:07d}.pt"
        damaged = b"isolated test bytes"
        (folder / (gen.name + ".partial")).write_bytes(damaged)
        stack.enter_context(patch.object(training, "ROOT", sandbox))
        stack.enter_context(patch.object(training, "REPORT", sandbox / "results"))
        stack.enter_context(patch.object(old, "load_policy", side_effect=lambda p, _:loader(p, "cpu")))
        partial = training.SeedRun(seed, spec).state
        gen.write_bytes(damaged)
        os.link(gen, folder / f"state-{budget}.pt")
        (folder / f"policy-{budget}.pt").write_bytes(damaged)
        storage.save_json(gen.with_suffix(".json"), dict(sha256=meta["state_sha256"],
                          identity=meta["identity"], ppo_decisions=budget))
        corrupt = training.SeedRun(seed, spec).state
        restored_files = repair(folder, backup, meta)
        recovered = training.SeedRun(seed, spec).state
        if (partial["ppo_decisions"] != 0 or corrupt["ppo_decisions"] != 0
                or recovered["ppo_decisions"] != budget or recovered["optimizer_steps"] != meta["optimizer_steps"]
                or recovered["next_rollout_seed"] != meta["next_rollout_seed"]):
            raise ValueError("Unexpected intermediate or recovered state")
        return dict(seed=seed, budget=budget, partial_write_fallback=partial["ppo_decisions"],
                    corrupt_generation_fallback=corrupt["ppo_decisions"], repaired_files=restored_files,
                    recovered_optimizer_steps=recovered["optimizer_steps"], recovered_next_seed=recovered["next_rollout_seed"],
                    recovered_state_sha256=meta["state_sha256"], recovered_policy_sha256=meta["policy_sha256"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("backup", "repair", "test-repair"))
    cli.add_argument("--budget", type=int, choices=training.MILESTONES, required=True)
    cli.add_argument("--seed", type=int, choices=training.SEEDS, help="Default: both seeds")
    args = cli.parse_args()
    root = training.ROOT
    torch.set_num_threads(2)
    with ExitStack() as stack:
        # Repairs can replace canonical bytes, so require exclusive training access.
        if args.command == "repair":
            stack.enter_context(training.run_lock(root))
        backup_root = root / "recovery"
        backup_root.mkdir(exist_ok=True)
        stack.enter_context(training.run_lock(backup_root))
        for seed in (args.seed,) if args.seed else training.SEEDS:
            meta = receipt(root, training.REPORT, seed, args.budget)
            folder = root / f"seed-{seed}"
            backup = backup_root / folder.name
            if args.command == "backup":
                protect(folder, backup, meta)
                result = dict(seed=seed, budget=args.budget, verified_independent_copies=2)
            elif args.command == "repair":
                result = dict(seed=seed, budget=args.budget, repaired=repair(folder, backup, meta))
            else:
                result = exercise(root, backup, meta)
                storage.freeze(training.REPORT / f"fault-recovery-{seed}.json", result)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
