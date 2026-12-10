"""Evaluate frozen Stage 2 weights with two last-opponent memory encodings on the same CPU lobbies."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import audit_curriculum37_visibility as visibility
import evaluate_curriculum37_stage1 as exam
from curriculum37_model import load_policy, require_engine
from curriculum37_rules import full_rules


ROOT = exam.ROOT
REPORT = ROOT / "results/curriculum-37.2/stage3"
NATIVE = visibility.RUNTIME / "alternative/crates/taverngym/src"
RUN = visibility.RUNTIME / "runs/stage2-cold-budget-3m-v1"
SEEDS = (19001, 29003)
FIELD_SEED = 968_320_000
GAMES = 16
VIEWS = ("baseline", "reduced")
REMOVED = {6: "attachment_count", 7: "shield_hits", 32: "mission_open", 33: "mission_progress"}


def reduced_memory(features):
    """Use visible current health for max health and omit four counters on historical opponents only."""
    layout = visibility.layout
    if (layout.MINION_F, layout.N_OPP, layout.N_BOARD) != (34, 7, 7):
        raise ValueError("Unknown native opponent layout")
    result = features.copy()
    remembered = result[:, slice(*layout.F["opp_board"])].reshape(-1, 49, 34)
    remembered[:, :, 3] = remembered[:, :, 2]
    for offset in REMOVED:
        remembered[:, :, offset] = 0
    return result


class ViewEnv:
    def __init__(self, env, view):
        self.env = env
        self.view = view
        self.live = np.ones(env.n_slots, dtype=bool)
        self.initial = []
        self.exposures = dict.fromkeys((*REMOVED.values(), "different_max_health", "any_change", "decisions"), 0)
        for lane in range(env.n_slots):
            raw = env.save(lane)
            state = json.loads(raw)
            if state["index"] or any(p["sees_all_boards"] or p["previous_warband"] for p in state["game"]["players"]):
                raise ValueError("Unexpected lobby history or observation privileges")
            self.initial.append(hashlib.sha256(raw.encode()).hexdigest())

    def __getattr__(self, name):
        return getattr(self.env, name)

    def observe(self):
        obs = self.env.observe()
        active = obs["ready"] & self.live
        memory = obs["features"][active, slice(*visibility.layout.F["opp_board"])].reshape(-1, 49, 34)
        changed = (memory[:, :, 3] != memory[:, :, 2]).any(axis=1)
        self.exposures["different_max_health"] += int(changed.sum())
        for offset, field in REMOVED.items():
            on = (memory[:, :, offset] != 0).any(axis=1)
            self.exposures[field] += int(on.sum())
            changed |= on
        self.exposures["any_change"] += int(changed.sum())
        self.exposures["decisions"] += int(active.sum())
        if self.view == "reduced":
            obs["features"] = reduced_memory(obs["features"])
        return obs

    def step(self, actions):
        _, done, _ = result = self.env.step(actions)
        self.live &= ~done
        return result


def play(model, view):
    instances = []

    def make_env(*args, **kwargs):
        env = ViewEnv(visibility.native.BatchEnv(*args, **kwargs), view)
        instances.append(env)
        return env

    rows = exam.simulate(SimpleNamespace(BatchEnv=make_env), full_rules(),
                         "policy" if model is not None else "script", FIELD_SEED, GAMES, model)
    if len(instances) != 1 or instances[0].live.any() or any(r["outside_mask"] or r["rejected"] for r in rows):
        raise ValueError("Incomplete or illegal rollout")
    env = instances[0]
    if sum(r["actions"] for r in rows) != env.exposures["decisions"]:
        raise ValueError("Ready-state count differs from evaluated action count")
    for row, identity in zip(rows, env.initial, strict=True):
        row["lobby_sha256"] = identity
    return dict(exposures=env.exposures, summary=exam.summary(rows), games=rows)


def test_transform():
    layout = visibility.layout
    rng = np.random.default_rng(19483)
    original = rng.normal(size=(3, layout.OBS_FLOATS)).astype("float32")
    variant = original.copy()
    left, right = layout.F["opp_board"]
    memory = variant[:, left:right].reshape(-1, 49, 34)
    memory[:, :, [3, *REMOVED]] += 3
    changed = reduced_memory(variant)
    if not np.array_equal(changed, reduced_memory(original)):
        raise ValueError("Removed fields can influence input")
    if not np.array_equal(changed[:, :left], original[:, :left]):
        raise ValueError("Non-memory fields changed")
    retained = [i for i in range(34) if i not in {3, *REMOVED}]
    expected = original[:, left:right].reshape(-1, 49, 34)
    actual = changed[:, left:right].reshape(-1, 49, 34)
    if not np.array_equal(expected[:, :, retained], actual[:, :, retained]):
        raise ValueError("A retained memory field changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    require_engine()
    if not visibility.native.build_is_current(visibility.RUNTIME / "alternative"):
        raise ValueError("Native source differs from extension")
    visibility.torch.set_num_threads(4)
    visibility.torch.set_num_interop_threads(1)
    test_transform()
    hashes = {}
    for seed in SEEDS:
        folder = RUN / f"seed-{seed}"
        digest = exam.digest(folder / "policy-3000000.pt")
        final = exam.read(folder / "final.json")
        if final["budget"] != 3_000_000 or final["policy_sha256"] != digest:
            raise ValueError("Unverified Stage 2 policy")
        hashes[str(seed)] = digest
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(build=visibility.native.game_version(), native=visibility.native.build_info()["source_hash"],
                rules=full_rules(), first_episode_all_previous_empty=True, field="seven native bots",
                seed=FIELD_SEED, lobbies=GAMES, inference="greedy CPU FP32, four intra-op threads",
                weights=hashes, arms=["script", *[f"{s}-{v}" for s in SEEDS for v in VIEWS]],
                reduced="Prior-opponent max HP replaced with current HP; exact attachment count, remaining shield hits, open Mission and progress zeroed. Card IDs, keyword bits, own view and native legal mask are unchanged.",
                purpose="Matched input-sensitivity diagnostic; no weights updated, no promotion threshold.",
                sources={p.name:exam.digest(p) for p in (Path(__file__), Path(exam.__file__), NATIVE / "obs.rs",
                                                        NATIVE / "flow.rs", NATIVE / "actions.rs")})
    exam.locked(args.out / "protocol.json", plan)
    arms = {}
    for label in plan["arms"]:
        path = args.out / f"{label}.json"
        if path.exists():
            data = exam.read(path)
        else:
            model = None
            view = "baseline"
            if label != "script":
                seed, view = label.split("-")
                model = load_policy(RUN / f"seed-{seed}" / "policy-3000000.pt", "cpu")
            data = play(model, view)
            exam.locked(path, data)
        ranks = data["games"]
        if len(ranks) != GAMES or len(set(r["lobby_sha256"] for r in ranks)) != GAMES:
            raise ValueError("Lost lobby identity")
        if arms and [r["lobby_sha256"] for r in ranks] != [r["lobby_sha256"] for r in arms["script"]["games"]]:
            raise ValueError("Mismatched initial lobbies")
        if data["summary"] != exam.summary(ranks) or any(r["rejected"] or r["outside_mask"] for r in ranks):
            raise ValueError("Invalid cached arm")
        arms[label] = data
        print(f"{label}: {data['summary']['mean']:.3f}", flush=True)
    comparisons = {}
    for seed in SEEDS:
        reduced = arms[f"{seed}-reduced"]["games"]
        comparisons[str(seed)] = {k:exam.paired(reduced, arms[v]["games"]) for k,v in
                                  (("reduced_minus_baseline", f"{seed}-baseline"), ("reduced_minus_bot", "script"))}
    exam.locked(args.out / "paired.json", dict(plan_sha256=exam.digest(args.out / "protocol.json"),
                arms={k:dict(sha256=exam.digest(args.out / f"{k}.json"), **v["summary"]) for k,v in arms.items()},
                paired=comparisons, legality="zero outside-mask or rejected actions on the focal seat in all five arms",
                uncertainty="Percentile bootstrap over 16 paired scripted lobbies; source of training seeds and model uncertainty excluded."))


if __name__ == "__main__":
    main()
