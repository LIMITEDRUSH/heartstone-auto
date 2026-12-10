"""Measure CPU policy probabilities at the locked pre-purchase transition roots."""
import argparse
from pathlib import Path

import evaluate_post_triple37 as post
import evaluate_triple_upgrade37 as factorial
import test_upgrade_routes37 as routes


fnd, c, np = routes.fnd, routes.c, routes.np
OUT = factorial.OUT.parent / "exploration-audit"


def analyze(engine, bank, path, data, seed, phase):
    manifests = routes.read(data / phase / f"roots-{seed}.json")
    items = manifests["items"]
    archive_path = data / phase / f"states-{seed}.json.gz"
    expected = manifests.get("state_archive", manifests.get("archive_sha256"))
    if expected != routes.store.FINGERPRINT(archive_path):
        raise ValueError("Unexpected root archive")
    archive = c.read_gz(archive_path)
    seals = [fnd.fork.rerandomized_data(archive[item["id"]], item, 0) for item in items]
    model = c.load_policy(path, "cpu")
    env = fnd.env_at(engine, len(seals), 1_968_000_000)
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in seals], [s["sampler_seed"] for s in seals])
    filt = c.action_filter(model, env.n_slots)
    for lane, seal in enumerate(seals):
        fnd.fork.install(env, lane, seal, seats, filt)
    obs, own, _ = c.observation(env, seats, np.ones(len(seals), dtype=bool))
    features, cards = obs["features"][own], obs["cards"][own]
    mask = filt.apply(features, obs["action_mask"][own], own)
    for i, item in enumerate(items):
        for array, name in ((features[i], "feature_sha256"), (cards[i], "cards_sha256"),
                            (mask[i], "effective_mask_sha256")):
            if c.array_sha(array) != item[name]:
                raise ValueError(f"Policy observation differs at {item['id']}")
    with c.torch.inference_mode():
        logits = model(*(c.torch.from_numpy(a) for a in (features, cards, mask)))[0]
        prob = logits.softmax(1).numpy()
    upgrade = prob[:, routes.L.A_UPGRADE]
    buys = [item.get("buy_action") for item in items]
    return dict(
        roots=len(items), legal_upgrade=sum(bool(x) for x in mask[:, routes.L.A_UPGRADE]),
        upgrade_median=float(np.median(upgrade)), upgrade_min=float(upgrade.min()),
        upgrade_max=float(upgrade.max()), expected_upgrades_one_choice_per_root=float(upgrade.sum()),
        greedy_upgrades=int(sum(prob.argmax(1) == routes.L.A_UPGRADE)),
        greedy_target_buys=int(sum(int(a) == b for a, b in zip(prob.argmax(1), buys, strict=True))),
        rows=[dict(id=m["id"], upward_probability=float(upgrade[i]),
                   triple_purchase_probability=float(prob[i, buys[i]]) if buys[i] is not None else None,
                   greedy=int(prob[i].argmax())) for i, m in enumerate(items)],
    )


def run(stage):
    c.torch.set_num_threads(2)
    engine, bank, _, weights, protocol = post.inputs()
    data = factorial.OUT if stage == "pre-buy" else post.OUT
    result = {}
    for seed in routes.MODELS:
        result[str(seed)] = analyze(engine, bank, weights[seed][0], data, seed, "confirm")
    record = dict(
        root_protocol_sha256=routes.store.FINGERPRINT(data / "protocol.json"),
        producer_sha256=routes.store.FINGERPRINT(Path(__file__)),
        build=protocol["build"], weights=protocol["weights"], results=result,
        scope="CPU float32 softmax over the original effective legal mask. Selected training-side roots "
              "describe this decision family. One-choice expectation is not a whole-game rate.",
    )
    routes.store.freeze(OUT / f"{stage}.json", record)
    print({seed: {k: v for k, v in summary.items() if k != "rows"} for seed, summary in result.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pre-buy", "post-buy"))
    run(parser.parse_args().stage)
