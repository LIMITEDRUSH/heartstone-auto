"""CPU-only placement-reward pilot with matched seats and predeclared paired seeds."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from curriculum37_rules import simple_rules
from train_stage_a import write_json


ROOT = Path(__file__).resolve().parents[1]
S15 = Path.home() / ".local/share/heartstone-37.2"
OUT = ROOT / "results/curriculum-37.2/stage1/reward-signal-pilot.json"
GAMES = 64
BATCH = 16
GAME_SEED = 881_230_000
POLICY_SEED = 881_240_000
BOOTSTRAP_SEED = 881_250_000
CONTROLLED = (0, 2, 4, 6)


def placement_reward(place):
    return 1 - 2 * (place - 1) / 7


def run(engine, rules, mixed):
    result, initial = [], []
    width = len(CONTROLLED)
    active_rules = None
    for first in range(0, GAMES, BATCH):
        env = engine.BatchEnv(BATCH, seed=GAME_SEED + first, controlled=CONTROLLED, config=rules, threads=2)
        cohort = [env.save(i) for i in range(BATCH)]
        states = [json.loads(saved) for saved in cohort]
        for state, saved in zip(states, cohort, strict=True):
            current = state["game"]["cfg"]
            current.setdefault("experimental_mode", False)
            if any(current.get(k) != v for k, v in rules.items()) or (active_rules is not None and active_rules != current):
                raise ValueError("Nominal and effective Stage 1 rules differ")
            active_rules = current
            if state["index"] != 0 or any(p["previous_warband"] for p in state["game"]["players"]):
                raise ValueError("Expected an empty first lobby")
            initial.append(hashlib.sha256(saved.encode()).hexdigest())
        if tuple(env.controlled) != CONTROLLED:
            raise ValueError("Unexpected slot order")
        rng = [np.random.default_rng(np.random.SeedSequence([POLICY_SEED, first + lane, seat]))
               for lane in range(BATCH) for seat in CONTROLLED]
        place = np.zeros(BATCH, dtype=int)
        raw_return = np.zeros(BATCH)
        attempted = np.zeros((BATCH, width), dtype=int)
        rejected = np.zeros_like(attempted)
        outside_mask = np.zeros_like(attempted)
        counterexamples = []
        for step in range(1, 4001):
            active = place == 0
            obs = env.observe()
            slots = np.flatnonzero(obs["ready"] & np.repeat(active, width))
            actions = np.zeros(env.n_slots, dtype=np.int64)
            for slot in slots:
                lane, offset = divmod(int(slot), width)
                seat = CONTROLLED[offset]
                mask = obs["action_mask"][slot]
                if seat == 0 or mixed:
                    action = rng[slot].choice(np.flatnonzero(mask))
                else:
                    action = env.game(lane).bot_action(seat)
                outside_mask[lane, offset] += not mask[action]
                actions[slot] = action
                attempted[lane, offset] += 1
            reward, done, info = env.step(actions)
            # Read only slots that were active for the first observed learner episode.
            raw_return[active] += reward[::width][active]
            rejected += (info["rejected"] & np.repeat(active, width)).reshape(BATCH, width)
            for slot in slots[info["rejected"][slots]]:
                lane, offset = divmod(int(slot), width)
                counterexamples.append(dict(game=first + lane, step=step, seat=CONTROLLED[offset],
                                            action=int(actions[slot]), observed_legal=bool(obs["action_mask"][slot, actions[slot]])))
            ended = active & done[::width]
            place[ended] = info["placement"][::width][ended]
            if np.any(ended & ((place < 1) | (place > 8))):
                raise ValueError("Unexpected terminal learner placement")
            if place.all():
                break
        if not place.all():
            raise RuntimeError("Driver guard before all learner episodes ended")
        for lane in range(BATCH):
            if not np.isclose(raw_return[lane], placement_reward(place[lane]) - 0.01 * rejected[lane, 0], rtol=0, atol=1e-6):
                raise ValueError("Engine return disagrees with separately audited placement and rejection amounts")
            result.append(dict(game=first + lane, placement=int(place[lane]),
                               terminal_placement_reward=placement_reward(int(place[lane])),
                               raw_native_return=float(raw_return[lane]), attempted=attempted[lane].tolist(),
                               rejected=rejected[lane].tolist(), outside_observed_mask=outside_mask[lane].tolist(),
                               rejection_witnesses=[r for r in counterexamples if r["game"] == first + lane]))
    return result, initial, active_rules


def summary(rows):
    ranks = np.array([r["placement"] for r in rows])
    reward = np.array([r["terminal_placement_reward"] for r in rows])
    return dict(learner_mean_placement=float(ranks.mean()), rank_counts={k: int((ranks == k).sum()) for k in range(1, 9)},
                learner_reward_mean=float(reward.mean()), learner_reward_sample_sd=float(reward.std(ddof=1)),
                attempted_by_controlled_seat=np.array([r["attempted"] for r in rows]).sum(axis=0).tolist(),
                rejected_by_controlled_seat=np.array([r["rejected"] for r in rows]).sum(axis=0).tolist(),
                outside_observed_mask_by_controlled_seat=np.array([r["outside_observed_mask"] for r in rows]).sum(axis=0).tolist())


def main():
    sys.path.insert(0, str(S15 / ".venv/Lib/site-packages"))
    import taverngym as engine

    if (engine.game_version() != "37.2.0.258741" or engine.build_info()["source_hash"] != "6c2afe6701810e7c"
            or not engine.build_is_current(S15 / "alternative")):
        raise ValueError("Expected verified 37.2 simulator")
    rules = simple_rules()
    pure, p_init, p_rules = run(engine, rules, mixed=False)
    mixed, m_init, m_rules = run(engine, rules, mixed=True)
    if p_init != m_init or p_rules != m_rules or len(set(p_init)) != GAMES:
        raise ValueError("Paired lobby starts or effective rules are inconsistent")

    p_place = np.array([r["placement"] for r in pure])
    m_place = np.array([r["placement"] for r in mixed])
    p_reward, m_reward = placement_reward(p_place), placement_reward(m_place)
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(GAMES, size=(10_000, GAMES))
    rank_gains = p_place - m_place
    reward_gains = m_reward - p_reward
    def paired(value, draws):
        return dict(estimate=float(value), ci95=np.quantile(draws, [.025, .975]).tolist())

    skipped_pairs = sum(bool(sum(a["rejected"]) or sum(b["rejected"])) for a, b in zip(pure, mixed, strict=True))
    report = dict(build=engine.game_version(), native_hash=engine.build_info()["source_hash"], sample=GAMES,
                  initial_state_pair_sha256=hashlib.sha256("".join(p_init).encode()).hexdigest(),
                  effective_rules=p_rules, game_seed=GAME_SEED, action_rng_seed=POLICY_SEED,
                  batch_size=BATCH, controlled_slots=list(CONTROLLED), fixed_native_script_seats=[1, 3, 5, 7],
                  controlled_action_order="ascending native slots; one observe then one batch step in both conditions",
                  policies=dict(learner="uniform legal, matched decision RNG seed per lobby and seat",
                                pure="native bot_action on controlled seats 2/4/6",
                                mixed="uniform legal on controlled seats 2/4/6"),
                  reward="native terminal placement reward 1 - 2*(placement-1)/7; rejection fees are audited separately",
                  summaries=dict(pure=summary(pure), mixed=summary(mixed)),
                  pairs_with_any_rejection=skipped_pairs,
                  paired_bootstrap=dict(seed=BOOTSTRAP_SEED,replicates=10_000,
                      mean_placement_improvement=paired(rank_gains.mean(),rank_gains[samples].mean(axis=1)),
                      mean_reward_increase=paired(reward_gains.mean(),reward_gains[samples].mean(axis=1)),
                      reward_sample_sd_increase=paired(m_reward.std(ddof=1)-p_reward.std(ddof=1),
                          m_reward[samples].std(axis=1,ddof=1)-p_reward[samples].std(axis=1,ddof=1)),
                      learner_games_improved=int((rank_gains>0).sum()),learner_games_tied=int((rank_gains==0).sum()),
                      learner_games_worsened=int((rank_gains<0).sum())),
                  interpretation="Pre-training diagnostic at one fixed legal-action policy. A different terminal-reward distribution can motivate an opponent-only ablation. It does not establish PPO learnability, convergence, or final policy strength. Seven scripts here retain three controlled script seats to hold the driver order fixed.",
                  records=dict(pure=pure,mixed=mixed))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        if json.loads(OUT.read_bytes()) != json.loads(json.dumps(report)):
            raise ValueError("Existing pilot differs; preserve its frozen output")
    else:
        write_json(OUT, report)
    print(json.dumps({k:report[k] for k in ("sample","summaries","pairs_with_any_rejection","paired_bootstrap")},indent=2))
    if skipped_pairs:
        raise RuntimeError("Review asynchronous-mask rejection witnesses before interpreting the placement contrast")


if __name__ == "__main__":
    main()
