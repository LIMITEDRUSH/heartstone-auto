"""Verify six final portable policies against durable training states and the complete update ledgers."""
import json
from pathlib import Path

import numpy as np
import torch

from build_firestone_season15_bank import save
from decode_firestone_dec05 import file_sha
from verify_curriculum37_stage1_verdict import episode_seeds


PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "results/curriculum-37.2/stage5-pilot"
ROOT = Path.home() / ".local/share/heartstone-37.2/runs/stage5-firestone-pilot-v1"


def read(path):
    return json.loads(path.read_bytes())


def verify_arm(arm, seed, protocol, validation_ids):
    folder = ROOT / arm / f"seed-{seed}"
    final = read(folder / "final.json")
    cfg = protocol["configs"][arm][str(seed)]
    parent_sha = protocol["parent_policy_sha256"][str(seed)]
    policy = folder / f"policy-{final['budget']}.pt"
    if (final["budget"] != 300_000 or final["parent_policy_sha256"] != parent_sha
            or final["seed"] != seed or final["arm"] != arm or file_sha(policy) != final["policy_sha256"]):
        raise ValueError("Unexpected final policy lineage")
    last = sorted(folder.glob("gen-*.json"))[-1]
    receipt = read(last)
    cp = last.with_suffix(".pt")
    if (receipt["identity"] != final["identity"] or file_sha(cp) != receipt["sha256"] or
            receipt["ppo_decisions"] != final["budget"]):
        raise ValueError("Final rolling checkpoint receipt mismatch")
    checkpoint = torch.load(cp, map_location="cpu", weights_only=True)
    state = checkpoint["status"]
    portable = torch.load(policy, map_location="cpu", weights_only=True)
    if (checkpoint["parent_policy_sha256"] != parent_sha or checkpoint["identity"] != final["identity"]
            or portable["ppo_decisions"] != final["budget"] or state["ppo_decisions"] != final["budget"]
            or portable["model"].keys() != checkpoint["model"].keys()
            or any(not torch.equal(p, checkpoint["model"][k]) for k,p in portable["model"].items())):
        raise ValueError("Portable model weights do not match the durable optimizer checkpoint")
    opt = checkpoint["optimizer"]
    if not opt["state"] or any(int(x["step"]) != state["optimizer_steps"] or
            not torch.isfinite(x["exp_avg"]).all() or not torch.isfinite(x["exp_avg_sq"]).all()
            for x in opt["state"].values()):
        raise ValueError("Optimizer step or moments failed validation")
    if any(p["lr"] != cfg["lr"] for p in opt["param_groups"]):
        raise ValueError("Optimizer learning rate does not match its branch")
    progress = read(folder / "progress.json")
    for name in ("ppo_decisions","collected_decisions","games","iteration","next_rollout_seed","optimizer_steps"):
        if state[name] != progress[name]:
            raise ValueError("Status publication does not match the committed state")

    counts = np.zeros(8,dtype=np.int64)
    total = dict(used=0,collected=0,games=0,updates=0,injections=0)
    ppo_sums = dict(kl=0.,clipfrac=0.,ent=0.)
    native_ids = set()
    curves = []
    files = sorted((folder / "updates").glob("*.json"))
    if len(files) != state["iteration"]:
        raise ValueError("Update ledger length differs from the state")
    for i, f in enumerate(files):
        u = read(f)
        budget = min(cfg["decisions_per_iter"], final["budget"] - total["used"])
        if (u["seed"] != protocol["base_seeds"][str(seed)] + protocol["seed_stride_per_iteration"] * i
                or int(f.stem) != i+1 or u["used"] != min(budget, cfg["minibatch"] * u["ppo"]["updates"])
                or u["ppo"]["skipped"] or u["collected"] < budget or u["rejected"] or u["forced"]
                or u["games"] != u["cold_cohorts"] * cfg["n_games"] or u["verified_empty_players"] != 8*u["games"]
                or sum(u["rank_counts"]) != u["games"] or bool(u["injected_seat_turns"]) != (arm != "A")
                or u["projection_max_change"] <= 0):
            raise ValueError(f"Invalid PPO, placement, injection or cold-cohort ledger at {f}")
        total["used"] += u["used"]
        total["collected"] += u["collected"]
        total["games"] += u["games"]
        total["updates"] += u["ppo"]["updates"]
        total["injections"] += u["injected_seat_turns"]
        counts += u["rank_counts"]
        for key in ppo_sums:
            ppo_sums[key] += u["ppo"][key] * u["ppo"]["updates"]
        native_ids.update(episode_seeds(u["seed"],u["games"],cfg["n_games"]))
        curves.append(dict(ppo_decisions=total["used"], sampled_games=u["games"],
                           rollout_mean=np.average(range(1,9),weights=u["rank_counts"]),
                           kl=u["ppo"]["kl"], clipfrac=u["ppo"]["clipfrac"]))
    if (total["used"] != state["ppo_decisions"] or total["games"] != state["games"] or
            total["collected"] != state["collected_decisions"] or total["updates"] != state["optimizer_steps"]
            or len(native_ids) != total["games"] or native_ids & validation_ids or
            state["next_rollout_seed"] != protocol["base_seeds"][str(seed)] + len(files)*protocol["seed_stride_per_iteration"]):
        raise ValueError("Final counts or evaluation seed separation mismatch")
    return dict(policy_sha256=final["policy_sha256"], parent_policy_sha256=parent_sha,
                rolling_state_sha256=receipt["sha256"], optimizer_states=len(opt["state"]),
                **total, rank_counts=counts.tolist(), active_seconds=state["active_seconds"],
                ppo_step_means={k:v/total["updates"] for k,v in ppo_sums.items()},
                sampled_rollout_mean=float(np.average(range(1,9),weights=counts)), curve=curves)


def main():
    torch.set_num_threads(2)
    protocol = read(REPORT / "training-protocol.json")
    exam = read(REPORT / "evaluation-protocol.json")
    if (read(ROOT / "protocol.json") != protocol or
            any(file_sha(PROJECT / "scripts" / f)!=s for f,s in protocol["source_sha256"].items())):
        raise ValueError("Frozen training code or on-disk protocol changed")
    ids = set()
    for field in exam["fields"].values():
        ids.update(episode_seeds(field["first_seed"], exam["games_per_field_per_policy"], exam["lobbies_per_block"]))
    if len(ids) != len(exam["fields"]) * exam["games_per_field_per_policy"]:
        raise ValueError("Validation and script exam seed overlap")
    arms = {f"{seed}-{arm}":verify_arm(arm,seed,protocol,ids) for seed in exam["seeds"] for arm in "ABC"}
    report = dict(branches=arms, training_sha256=file_sha(REPORT / "training-protocol.json"),
                  ppo_decisions=sum(a["used"] for a in arms.values()),
                  collected_decisions=sum(a["collected"] for a in arms.values()),
                  completed_training_lobbies=sum(a["games"] for a in arms.values()),
                  evaluation_seed_overlap_per_arm=0,
                  interpretation="Training placement frequencies describe sampled pre-update policies and branch-specific opponents. PPO diagnostics weight completed optimizer minibatches.")
    save(REPORT / "training-verification.json", report)
    print({k:v for k,v in report.items() if k not in {"branches","interpretation"}})


if __name__ == "__main__":
    main()
