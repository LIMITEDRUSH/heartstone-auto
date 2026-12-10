"""Fork the observed turn-nine choice to consume or protect the Interpreter."""
from itertools import product
from pathlib import Path
from unittest.mock import patch

import report_upgrade_routes37 as report
import test_upgrade_routes37 as routes


ROOT_ID = "19001.16.ready.t7"
CAPTURE_STEP = 73
OUT = routes.OUT.parent / "transition-followup" / "consume-target"
FUTURES = tuple(range(301, 317))


def capture(engine, model, bank, catalog, root, archive):
    c, fnd = routes.c, routes.fnd
    original_move, original_step = routes.make_move, c.step
    mapped_init, action_filter = c.MappedSeats.__init__, c.action_filter
    memory = {}

    def tracked_init(seats, *args, **kwargs):
        mapped_init(seats, *args, **kwargs)
        memory["seats"] = seats

    def tracked_filter(*args, **kwargs):
        filt = action_filter(*args, **kwargs)
        memory["filter"] = filt
        return filt

    def tracked_move(meta, arm, step, turn, f, cards, mask, scores, catalog, traits, tracker):
        choice = original_move(meta, arm, step, turn, f, cards, mask, scores, catalog, traits, tracker)
        if step == CAPTURE_STEP:
            memory["capture"] = True
            memory["tracker"] = dict(tracker)
        return choice

    def tracked_step(env, live, actions, obs):
        if memory.pop("capture", False):
            snapshot, sha = fnd.snapshot_payload(env, 0, memory["filter"], memory["seats"])
            mask = memory["filter"].apply(obs["features"][:1], obs["action_mask"][:1], routes.np.array([0]))[0]
            choices = {
                int(i): routes.prior.action_detail(int(i), obs["features"][0], obs["cards"][0], catalog)["card"]
                for i in routes.np.flatnonzero(mask)
            }
            if int(actions[0]) != 34 or choices.get(34) != "BG31_177":
                raise ValueError("Expected the original Interpreter target")
            memory["snapshot"] = snapshot
            memory["meta"] = dict(
                root, state_sha256=sha, feature_sha256=c.array_sha(obs["features"][0]),
                cards_sha256=c.array_sha(obs["cards"][0]), effective_mask_sha256=c.array_sha(mask),
                native_mask_sha256=c.array_sha(obs["action_mask"][0]), choices=choices,
            )
        return original_step(env, live, actions, obs)

    with patch.object(routes, "make_move", tracked_move), patch.object(c, "action_filter", tracked_filter), \
         patch.object(c.MappedSeats, "__init__", tracked_init), patch.object(c, "step", tracked_step):
        reproduced, = routes.terminal_routes(engine, model, bank, catalog, archive, [(root, 1, "up-growth")])
    if reproduced["placement"] != 8 or memory["snapshot"]["native"]["game"]["turn"] != 9:
        raise ValueError("Original loss or target turn did not reproduce")
    return memory["meta"], memory["snapshot"], memory["tracker"]


def run():
    engine, bank, catalog, paths, protocol = routes.items_and_bank()
    manifest, archive = routes.capture(19001, engine, None, bank, catalog, protocol)
    root = next(m for m in manifest["items"] if m["id"] == ROOT_ID)
    model = routes.c.load_policy(paths[19001][0], "cuda")
    meta, snapshot, saved_tracker = capture(engine, model, bank, catalog, root, archive)
    board = snapshot["native"]["game"]["players"][0]["board"]
    by_card = {}
    for entity in board:
        card = catalog.cards[entity["card"] + 1]["id"]
        by_card.setdefault(card, []).append(entity)
    eligible = []
    for action, card in meta["choices"].items():
        bodies = by_card.get(card, ())
        if card != "BG31_177" and len(bodies) == 1:
            unit, = bodies
            eligible.append((unit["atk"] + unit["hp"], action, card))
    if not eligible:
        raise ValueError("No identifiable alternative consume target")
    _, other, other_card = min(eligible)
    print(f"Observed targets: {meta['choices']}; comparing Interpreter to {other_card}", flush=True)
    spec = dict(
        prior_protocol=protocol, driver_sha256=routes.store.FINGERPRINT(Path(__file__)),
        root=ROOT_ID, step=CAPTURE_STEP, root_sha256=meta["state_sha256"], futures=FUTURES,
        default=34, alternative=other, alternative_card=other_card,
        contrast="Weakest uniquely mapped legal body except the original Interpreter. Preserve exact decision "
                 "state, then reseed only native RNG and opponent stream. Same growth controller resumes.",
    )
    routes.store.freeze(OUT / "protocol.json", spec)
    original_move = routes.make_move

    def next_move(m, arm, step, turn, feats, cards, mask, scores, cat, traits, tracker):
        if step == 0:
            tracker.update(saved_tracker)
            return (34 if arm == "consume-interpreter" else other), arm
        return original_move(root, "up-growth", CAPTURE_STEP + step, turn, feats, cards, mask,
                             scores, cat, traits, tracker)

    original_check = routes.fnd.root_check

    def check(m, f, cards, mask, native, scores, cat):
        metadata = dict(m, tempo_plan={"index": 34}, growth_plan={"index": other})
        return original_check(metadata, f, cards, mask, native, scores, cat)

    arms = ("consume-interpreter", "protect-interpreter")
    configs = list(product((meta,), FUTURES, arms))
    with patch.object(routes, "make_move", next_move), patch.object(routes.fnd, "root_check", check):
        rows = routes.replay_shard(
            OUT / "raw" / "pairs.json.gz",
            dict(protocol_sha256=routes.store.FINGERPRINT(OUT / "protocol.json"), rows=len(configs)),
            lambda: routes.terminal_routes(engine, model, bank, catalog, {ROOT_ID: snapshot}, configs),
        )
    index = routes.index_pairs(rows)
    effect = routes.pair_delta(index, ROOT_ID, "protect-interpreter", "consume-interpreter", FUTURES)
    summary = dict(
        alternative_card=catalog.by_id[other_card]["name"], continuations=len(rows), paired_lead=report.ops.interval(effect),
        ranks={arm: [index[ROOT_ID, f, arm]["placement"] for f in FUTURES] for arm in arms},
    )
    routes.store.freeze(OUT / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    run()
