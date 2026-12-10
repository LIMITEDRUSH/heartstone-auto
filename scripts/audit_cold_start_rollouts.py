"""Independently recompute returns and audit replay calls using CPU-only A1 rollouts."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import train_mixed_opponents as tm
from train_stage_a import weights_hash, write_json


SEED = 149_000_117
OUT = tm.ROOT / "results/diagnosis-37.2/cold-start/independent-audit.json"


def audit_arm(arm, parent, net, bank):
    from bgagent.ppo import build_batch
    from cold_start_rollouts import collect_cold
    from optimize_recorded_boards import RecordedSeats

    torch.manual_seed(SEED)
    cfg = replace(tm.configure(parent, arm), n_games=4, threads=1)
    assert cfg.gamma == 1 and cfg.lam == 0.995 and not cfg.placement_utility and cfg.move_cost == 0
    original_actions = RecordedSeats.actions
    calls = 0

    def audit_calls(controller, obs, idx):
        nonlocal calls
        for slot in idx:
            game, seat = controller.env.slot(int(slot))
            assert controller.env.active[game] and controller.env.episode_index(game) == 0
            assert seat in cfg.snapshot_seats and obs["ready"][slot]
        calls += len(idx)
        return original_actions(controller, obs, idx)

    with patch.object(RecordedSeats, "actions", audit_calls):
        trajectories, counts = collect_cold(net, cfg, torch.device("cpu"), bank, SEED, 1)
    batch = build_batch(trajectories, cfg.gamma, cfg.lam)
    first, max_error = 0, 0
    for traj, place in trajectories:
        rewards = [t[6] for t in traj]
        assert not any(rewards[:-1])
        np.testing.assert_allclose(rewards[-1], (9 - 2 * place) / 7, atol=1e-7)
        vals = np.asarray([t[5] for t in traj], dtype=np.float64)
        # Independent repeated one-step lambda-return recursion, with value zero at terminal.
        ret = 0.0
        expected = np.empty_like(vals)
        for k in reversed(range(len(traj))):
            next_v = vals[k + 1] if k + 1 < len(traj) else 0.0
            ret = rewards[k] + cfg.gamma * ((1 - cfg.lam) * next_v + cfg.lam * ret)
            expected[k] = ret
        chunk = slice(first, first + len(traj))
        for actual, ref in ((batch["ret"][chunk], expected), (batch["adv"][chunk], expected - vals)):
            error = np.max(np.abs(actual - ref))
            max_error = max(max_error, float(error))
            np.testing.assert_allclose(actual, ref, rtol=0, atol=2e-6)
        first += len(traj)
    assert len(trajectories) == 4 and first == counts["observed_actions"] == len(batch["act"])
    assert bool(calls) == bool(cfg.snapshot_seats) and not (counts["dropped"] or counts["rejected"])
    return dict(terminal_placements=[p for _,p in trajectories], complete_trajectories=len(trajectories),
                replay_action_slots=calls, max_abs_return_or_advantage_error=max_error, **counts)


def main():
    sys.path.insert(0, str(tm.S15 / ".venv/Lib/site-packages"))
    import taverngym
    from bgagent import ppo, library
    from bgagent.model import TavernNet
    from bgagent.policy import model_config_from
    from evaluate_season15_transfer import recorded_exam

    torch.set_num_threads(1)
    parent = tm.S15 / "runs/cold-matched-v1/A1-transferred.pt"
    blob = torch.load(parent, map_location="cpu", weights_only=True)
    net = TavernNet(model_config_from(blob)).eval()
    net.load_state_dict(blob["model"])
    protocol = tm.read(parent.parent / "protocol.json")
    assert protocol["initial_weights_sha256"] == weights_hash(net)
    assert protocol["a1_sha256"] == tm.digest(tm.A1) == tm.A1_SHA
    catalog = json.loads(taverngym.catalog_json())
    raw, info = recorded_exam(tm.DATA / "train.json", catalog)
    assert not info["rejected"]
    middle = tm.middle_boards(raw)
    sizes = {turn:[len(raw[turn]), len(middle[turn])] for turn in sorted(raw)}
    assert all({id(x) for x in raw[t]} == {id(x) for x in middle[t]} for t in raw)
    validation = tm.read(tm.DATA / "validation.json")
    native = taverngym.build_info()["source_hash"]
    assert native == protocol["native"] and taverngym.build_is_current(tm.S15 / "alternative")
    files = ["audit_cold_start_rollouts.py", "cold_start_rollouts.py", "train_mixed_opponents.py",
             "evaluate_mixed_opponents.py", "evaluate_season15_transfer.py", "optimize_recorded_boards.py"]
    report = dict(status="PASS", device="cpu", seed=SEED, cohort_size=4, build=taverngym.game_version(),
                  native_hash=native, inference="A1 stochastic training sampler on CPU, no optimizer update",
                  a1_source_sha256=tm.A1_SHA, transfer_file_sha256=tm.digest(parent),
                  transfer_weights_sha256=weights_hash(net), trainer_commit=tm.UPSTREAM,
                  file_sha256={name:tm.digest(tm.ROOT / "scripts" / name) for name in files},
                  upstream_sha256={module.__name__:tm.digest(Path(module.__file__)) for module in (ppo, library)},
                  bank_sha256={k:tm.digest(tm.DATA / (k + ".json")) for k in ("train","validation","provenance")},
                  training_rows_before_after_central_half=sizes,
                  training_rows_retained=sum(map(len,middle.values())),
                  validation_rows_by_turn=dict(sorted(Counter(r["turn"] for r in validation["rows"]).items())),
                  evidence="Only the last decision receives a reward, (9-2*placement)/7. All advantages and returns are checked against an independent float64 recursion. Every replay action request is checked for an active ready replay slot in episode zero.",
                  arms={arm:audit_arm(arm, parent, net, middle) for arm in tm.ARMS},
                  scope="Two four-game CPU cohorts for collection semantics. GPU weights, optimizer state and sealed evaluation seeds were not used or changed.",
                  reproduction="From the project root run & \"$env:USERPROFILE/.local/share/heartstone-stage-a/.venv/Scripts/python.exe\" -X utf8 scripts/audit_cold_start_rollouts.py")
    write_json(OUT, report)
    print(json.dumps(report["arms"], indent=2))


if __name__ == "__main__":
    main()
