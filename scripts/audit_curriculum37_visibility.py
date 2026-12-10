"""CPU-only perturbation audit of the 37.2 curriculum policy's player-view inputs."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from train_stage_a import DEFAULT_TRAINER


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / ".local/share/heartstone-37.2"
OUT = ROOT / "results/curriculum-37.2/visibility-audit.json"
SEEDS = tuple(range(209_371_700, 209_371_703))

sys.path.insert(0, str(RUNTIME / ".venv/Lib/site-packages"))
sys.path.insert(0, str(DEFAULT_TRAINER))

import numpy as np
import orjson
import taverngym as native
import torch

from bgagent import layout
from curriculum37_model import action_filter, new_policy, require_engine
from curriculum37_rules import full_rules, simple_rules


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect_fixtures(seed, rules):
    env = native.BatchEnv(1, seed=seed, controlled=(0,), config=rules, threads=1)
    samples = {"hero_selection": env.save(0)}
    for _ in range(1500):
        if env.episode_index(0) != 0:
            break
        obs = env.observe()
        frozen = env.save(0)
        state = orjson.loads(frozen)["game"]
        pl = state["players"][0]
        if not obs["ready"][0] or state["turn"] > 9:
            break
        assert not any(p["sees_all_boards"] for p in state["players"])
        if pl["pending"] and "Timewarp" in pl["pending"][-1] and state["turn"] in (6, 9):
            samples.setdefault(f"timewarp_{state['turn']}", frozen)
        buy = []
        if state["turn"] == 5 and not pl["pending"] and pl["board"] and "recruitment" not in samples:
            buy = [layout.A_BUY + i for i, slot in enumerate(pl["shop"])
                   if "Minion" in slot["item"] and obs["action_mask"][0, layout.A_BUY + i]]
        action = buy[0] if buy else env.game(0).bot_action(0)
        _, _, info = env.step([action])
        assert not info["rejected"][0]
        if buy:
            samples["recruitment"] = env.save(0)
    if "recruitment" not in samples:
        raise ValueError(f"Seed {seed} did not produce the expected own-hand/board fixture")
    return env, samples


def change_snapshot(snapshot, edit):
    doc = orjson.loads(snapshot)
    edit(doc["game"])
    out = orjson.dumps(doc).decode("utf-8")
    assert doc != orjson.loads(snapshot), "No test state changed"
    return out


class Audit:
    def __init__(self, model):
        self.model = model
        self.results = []

    def inputs(self, env, snapshot):
        env.load(0, snapshot)
        obs = env.observe()
        assert obs["ready"][0]
        feat, cards = obs["features"], obs["cards"]
        mask = action_filter(self.model, env.n_slots).apply(feat, obs["action_mask"], np.array([0]))
        assert mask.any()
        tensors = [torch.from_numpy(v.copy()) for v in (feat, cards, mask)]
        with torch.inference_mode():
            tokens = self.model.tokens(*tensors[:2])
            logits, value, placement = self.model(*tensors)
        return {**obs, "filtered_mask": mask, "tokens": tokens.numpy(), "logits": logits.numpy(),
                "value": value.numpy(), "placement": placement.numpy()}

    def compare(self, env, fixture, name, before, baseline, after, require=(), identical=False):
        observed = self.inputs(env, after)
        changes = {key for key, array in baseline.items()
                   if not np.array_equal(array, observed[key])}
        if identical and changes:
            raise AssertionError(f"Hidden-state invariance failed in {fixture}/{name}: {sorted(changes)}")
        if not set(require) <= changes:
            raise AssertionError(f"Positive control failed in {fixture}/{name}: {sorted(changes)}")
        peers = orjson.loads(before)["game"]["players"]
        assert len(peers) == 8 and env.episode_index(0) == 0
        self.results.append(dict(fixture=fixture, case=name,
                                 expectation="identical" if identical else "changes_detected",
                                 changed_arrays=sorted(changes)))
        return observed


def activate_hero_hidden(game):
    other = game["players"][1]
    offer = deepcopy(game["players"][0]["pending"][-1])
    options = offer["HeroSelect"]["options"]
    other["hero"] = next(hero for hero in reversed(options) if hero != other["hero"])
    options.reverse()
    other["pending"].append(offer)


def put_hidden_hand(game):
    own = game["players"][0]
    for other in game["players"][1:]:
        hand_card = deepcopy(own["hand"][-1])
        game["next_eid"] += 1
        hand_card["hid"] = game["next_eid"]
        other["hand"] = [hand_card]
        other["hand_queue"].append(deepcopy(hand_card["item"]))


def hide_other_shops(game):
    for other in game["players"][1:]:
        other["shop"] = []


def perturb_current_boards(game):
    for other in game["players"][1:]:
        for pile in ("board", "last_board"):
            if other[pile]:
                other[pile][0]["atk"] += 100


def perturb_all_global_seen(game):
    for other in game["players"][1:]:
        if other["seen_board"]:
            other["seen_board"][0]["atk"] += 100


def perturb_other_counters(game):
    card = game["players"][0]["board"][0]["card"]
    for other in game["players"][1:]:
        other["gold"] += 2
        other["stats"]["spell_atk"] += 11
        other["counters"].append([card, 7])
        other["effects"].append({"card": card, "stacks": 1})
        other["scouted"] = []


def perturb_future(game):
    game["rng"]["s"][0] ^= 1
    game["next_eid"] += 32
    counts = game["pool"]["counts"]
    slot = next(i for i, count in enumerate(counts) if count > 0)
    counts[slot] -= 1


def compare_hand_pages(audit, env, fixture, snapshot, alternate_card):
    def add_hand_cards(game):
        hand = game["players"][0]["hand"]
        while len(hand) <= layout.N_HAND:
            card = deepcopy(hand[-1])
            game["next_eid"] += 1
            card["hid"] = game["next_eid"]
            card["item"]["Minion"]["eid"] = game["next_eid"]
            hand.append(card)

    def replace_last(game):
        unit = game["players"][0]["hand"][-1]["item"]["Minion"]
        unit["card"] = alternate_card

    starting = change_snapshot(snapshot, add_hand_cards)
    alternative = change_snapshot(starting, replace_last)
    baseline = audit.inputs(env, starting)
    assert baseline["action_mask"][0, 196]
    audit.compare(env, fixture, "own_inactive_hand_page_identity", starting, baseline, alternative, identical=True)

    def next_page(game):
        game["players"][0]["hand_page"] = 1

    first = change_snapshot(starting, next_page)
    second = change_snapshot(alternative, next_page)
    baseline = audit.inputs(env, first)
    audit.compare(env, fixture, "own_active_hand_page_identity", first, baseline, second,
                  require=("cards", "tokens", "logits"))


def compare_fixture(audit, env, key, phase, snapshot, mission_id):
    base = audit.inputs(env, snapshot)
    game = orjson.loads(snapshot)["game"]
    own = game["players"][0]
    assert own["sees_all_boards"] is False

    def check(name, edit, *require):
        variant = change_snapshot(snapshot, edit)
        return audit.compare(env, key, name, snapshot, base, variant,
                             require=require, identical=not require)

    if phase == "hero_selection":
        check("other_unselected_hero_and_private_offer_order", activate_hero_hidden)
        check("own_visible_hero_offer_order",
              lambda g: g["players"][0]["pending"][-1]["HeroSelect"]["options"].reverse(),
              "cards", "tokens", "logits")
        return
    if phase.startswith("timewarp_"):
        def other_choice(g):
            g["players"][1]["pending"].append(deepcopy(g["players"][0]["pending"][-1]))

        def own_offer_price(g):
            g["players"][0]["pending"][-1]["Timewarp"]["options"][0][1] += 1

        check("other_private_timewarp_selection", other_choice)
        check("own_visible_timewarp_offer_price", own_offer_price, "features", "tokens", "logits")
        return

    for name, edit in {
        "other_hand_and_waiting_cards": put_hidden_hand,
        "other_current_shops": hide_other_shops,
        "other_current_and_ended_recruitment_boards": perturb_current_boards,
        "other_global_last_round_boards": perturb_all_global_seen,
        "other_gold_effects_counters_and_own_scouting_memory": perturb_other_counters,
        "rng_pool_and_next_entity": perturb_future,
    }.items():
        check(name, edit)
    met = next(p for p in range(1, 8) if own["scouted"][p]["board"])
    unseen = next(p for p in range(1, 8)
                  if not own["scouted"][p]["board"] and game["players"][p]["seen_board"])
    opp_start = layout.C["opp_board"][0]
    unseen_span = slice(opp_start + (unseen - 1) * layout.N_BOARD, opp_start + unseen * layout.N_BOARD)
    assert not base["cards"][0, unseen_span].any()
    diag = check("explicit_omniscient_diagnostic_flag",
                 lambda g: g["players"][0].__setitem__("sees_all_boards", True),
                 "features", "cards", "tokens", "logits")
    assert diag["cards"][0, unseen_span].any()

    seen_unit = own["scouted"][met]["board"][0]
    check("own_remembered_opponent_board_attack",
          lambda g: g["players"][0]["scouted"][met]["board"][0].__setitem__("atk", seen_unit["atk"] + 8),
          "features", "tokens", "logits")
    check("own_remembered_turn_stamp_not_in_tokens",
          lambda g: g["players"][0]["scouted"][met].__setitem__("turn", 0))
    check("public_opponent_health", lambda g: g["players"][met].__setitem__("health", 1),
          "features", "tokens", "logits")
    check("own_visible_shop_price", lambda g: g["players"][0]["shop"][0].__setitem__("price", 9),
          "features", "tokens", "logits")
    hand_minion = own["hand"][-1]["item"]["Minion"]
    check("own_visible_hand_stats",
          lambda g: g["players"][0]["hand"][-1]["item"]["Minion"].__setitem__("atk", hand_minion["atk"] + 8),
          "features", "tokens", "logits")
    check("own_engine_action_cap_changes_mask",
          lambda g: g["players"][0].__setitem__("actions_this_turn", 50),
          "action_mask", "filtered_mask", "logits")

    def mission(g):
        g["players"][0]["scouted"][met]["board"][0].update(card=mission_id, mission=1, mission_done=False)

    first = change_snapshot(snapshot, mission)
    second = change_snapshot(first,
                             lambda g: g["players"][0]["scouted"][met]["board"][0].__setitem__("mission", 2))
    original = audit.inputs(env, first)
    learned = audit.compare(env, key, "stored_scouted_mission_counter_is_encoded", first, original, second,
                            require=("features", "tokens", "logits"))
    expected = layout.F["opp_board"][0] + (met - 1) * layout.N_BOARD * layout.MINION_F + layout.MINION_F - 1
    assert np.flatnonzero(original["features"][0] != learned["features"][0]).tolist() == [expected]
    if hand_minion["card"] != mission_id:
        compare_hand_pages(audit, env, key, snapshot, mission_id)


def report_layout():
    return dict(features=layout.OBS_FLOATS, card_ids=layout.OBS_CARDS, actions=layout.N_ACTIONS,
                tokens=layout.N_TOKENS, slices={name: list(bounds) for name, bounds in layout.T.items()},
                width=layout.MINION_F, item_width=layout.ITEM_F)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    require_engine()
    assert native.build_is_current(RUNTIME / "alternative")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(220_037)
    model = new_policy().eval()
    assert all(p.device.type == "cpu" for p in model.parameters())
    mission_id = next(c["cid"] for c in orjson.loads(native.catalog_json()) if c["id"] == "BG37_008")
    audit = Audit(model)
    counts = Counter()
    for name, rules in (("simple", simple_rules()), ("full", full_rules())):
        for seed in SEEDS:
            env, fixtures = collect_fixtures(seed, rules)
            for phase, snapshot in fixtures.items():
                compare_fixture(audit, env, f"{name}/{seed}/{phase}", phase, snapshot, mission_id)
                counts[f"{name}/{phase}"] += 1
    assert all(counts[f"full/timewarp_{turn}"] > 0 for turn in (6, 9))
    native_source = RUNTIME / "alternative/crates/taverngym/src"
    trainer_source = DEFAULT_TRAINER / "bgagent"
    sources = {**{f"native/{f}": native_source / f for f in ("obs.rs", "flow.rs", "state.rs", "batch.rs", "actions.rs")},
               **{f"bgagent/{f}": trainer_source / f for f in ("model.py", "layout.py", "filters.py", "ppo.py")},
               **{f"scripts/{f}": ROOT / "scripts" / f for f in
                  ("curriculum37_model.py", "curriculum37_rules.py", "train_curriculum37.py", Path(__file__).name)}}
    report = dict(status="PASS_FOR_TESTED_NATIVE_FIELDS", native_hash=native.build_info()["source_hash"],
                  client_build=native.game_version(), observer_seat=0, layout=report_layout(),
                  threads=1, fresh_random_policy=True, fixture_counts=counts, seeds=SEEDS,
                  test_counts=Counter(case["expectation"] for case in audit.results),
                  source_sha256={name: digest(path) for name, path in sources.items()}, tests=audit.results)
    report["traced_inputs"] = {
        "native": "BatchEnv observe returns per-controlled-seat floats, static card indices, ready, and the engine's legal action mask. The curriculum collector uses only seat 0; other seats are native bots.",
        "self": "Global public and self-mechanics floats; own board, active hand page, shop, pending choices; own hero, powers, deity, pending source, quests/rewards, secrets and trinkets contribute global context. Native globals include effects count and derived pricing, Counters and ability flags. No other seat hand/shop fields are encoded.",
        "other": "Player-relative other seats: presence, alive, public health/armor/tier/placement, last/next pairing flags, hero. Hero selection hides the other heroes by default. Board feature and card slots derive from the learner's last fought snapshot for each other seat, or zero if unseen; ghosts populate the snapshot after combat. Current board, the ended-turn board and global seen_board are excluded when sees_all_boards is false.",
        "network": "The policy inherits TavernNet.tokens from bgagent: feature clipping, static printed-card + learned ID embeddings, context-card pooling, 7 board, 10 active hand, 8 shop, 16 choice, 7 opponent slots. Each opponent board is mean-pooled across present minions. The masked head also receives the curriculum action filter's own action-history limits.",
    }
    report["limits"] = [
        "Native simulator cohort fixtures plus named synthetic interventions. No live client, policy updates, evaluation libraries or GPU used.",
        "The native diagnostic override sees_all_boards=true supplied otherwise unscouted board features. The production fixtures retained false; future wrappers must keep it false unless intentionally comparing views.",
        "Each remembered board retains encoded Mission progress, stats, keyword bits, shield hit count and attachment count from its historical copy. The Mission control proves that progress is readable from that historical input; whether all exact stored fields can be observed or reconstructed from the target live client remains unverified.",
        "Engine own fields include derived effects/counts, pending ability usability and exact action validity; the action-cap control changes the legal mask without changing underlying board state. The trained model also depends on a client-compatible action mask if deployed.",
        "The native record has the last-seen turn but the model receives no direct age scalar. Opponent minions are pooled without a position embedding. The hand-page controls change only card identity and verify that alternate page card IDs reach the model after the page is selected.",
        "The experiment does not exhaust every card, side-effect path, rare hidden-information edge, alternate site or additional seat. It tests one decision state at a time, not future draws, rewards, or combat invariance under hidden-state changes.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
