"""Measure an upgrade's payoff when six recorded opponents switch to native scripts next turn."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from unittest.mock import patch

import evaluate_upgrade_stabilizer37 as source
from report_post_triple37 import stratified


post, routes, fnd, c, np = source.post, source.routes, source.fnd, source.c, source.np
OUT = source.OUT.parent / "upgrade-opponent-switch-v1"
FIELDS = {"recorded": tuple(range(8)), "mixed": (0, 1)}
ARMS = ("upgrade", "alternative")
FUTURES = tuple(range(1501, 1509))
UP = routes.L.A_UPGRADE


def key(*tokens):
    return fnd.keyed("upgrade-opponent-switch-v1", *tokens)


def source_data():
    digest = routes.store.FINGERPRINT(source.OUT / "protocol.json")
    roots, archive, hashes = {}, {}, {}
    for seed in routes.MODELS:
        path = source.OUT / "confirm" / f"roots-{seed}.json"
        state_path = path.with_name(f"states-{seed}.json.gz")
        manifest = routes.read(path)
        state_sha = routes.store.FINGERPRINT(state_path)
        if manifest["protocol_sha256"] != digest or state_sha != manifest["archive_sha256"]:
            raise ValueError("Stabilizer source or native archive changed")
        roots[seed] = manifest["items"]
        archive.update(c.read_gz(state_path))
        hashes[str(seed)] = dict(manifest=routes.store.FINGERPRINT(path), states=state_sha)
    members = sum(roots.values(), [])
    if (len(members) != 32 or len({r["native_seed"] for r in members}) != len(members)
            or set(archive) != {r["id"] for r in members} or any(r["model_action"] == UP for r in members)):
        raise ValueError("Expected 32 unique source lobbies with an archived non-upgrade greedy action")
    return roots, archive, hashes, digest


def root_seal(m, raw, future):
    s = fnd.fork.rerandomized_data(raw, m, 0)
    g = dict(s["native"]["game"], rng={"s": [key("native", m["id"], future, i) for i in range(4)]})
    return dict(s, native=dict(s["native"], game=g), sampler_seed=key("opponents", m["id"], future))


class ProjectedSeats(c.MappedSeats):
    def __init__(self, env, bank, controls, seals):
        c.RecordedSeats.__init__(self, env, controls[1:], bank, 0)
        self.original_halls = [s["logical_hall"] for s in seals]
        self.draw_seeds = [s["sampler_seed"] for s in seals]
        self.board_draws = [Counter() for _ in seals]

    def draw(self, game, episode, seat, turn, label, count):
        if label == "board":
            self.board_draws[game][int(seat)] += 1
        return super().draw(game, episode, seat, turn, label, count)


def restore(engine, bank, model, controls, seals):
    width = len(controls)
    env = engine.BatchEnv(len(seals), seed=2_045_000_000, controlled=controls,
                          config=routes.store.old.full_rules(), threads=6)
    seats = ProjectedSeats(env, bank, controls, seals)
    filt = c.action_filter(model, env.n_slots)
    for i, s in enumerate(seals):
        native = dict(s["native"], finished=[s["native"]["finished"][k] for k in controls])
        env.load(i, c.orjson.dumps(native).decode())
        if c.orjson.loads(env.save(i)) != native or native["index"] != 0:
            raise ValueError("Projecting finished flags modified native game state")
        seats.rng.bit_generator.state = s["sampler_rng"]
        for j, seat in enumerate(controls):
            slot = i * width + j
            done = s["sampler_done"][seat]
            if done is not None:
                seats.done[slot] = tuple(done)
            for f, values in s["filter"].items():
                getattr(filt, f)[slot] = values[seat]
        if (seats.draw_seeds[i] != s["sampler_seed"] or seats.original_halls[i] != s["logical_hall"]
                or any(getattr(filt, f)[i*width+j] != s["filter"][f][seat]
                       for j, seat in enumerate(controls) for f in s["filter"])):
            raise ValueError("External sampler or action-filter restore failed")
    return env, seats, filt


def scores(model, obs, slots, filt, device):
    if device == "cuda":
        return c.policy_scores(model, obs, slots, filt)
    feat, card = obs["features"][slots], obs["cards"][slots]
    mask = filt.apply(feat, obs["action_mask"][slots], slots)
    values = np.empty(mask.shape, np.float32)
    if len(slots):
        with routes.torch.inference_mode():
            values[:] = model(*(routes.torch.from_numpy(x) for x in (feat, card, mask)))[0].numpy()
    if not np.array_equal(np.isfinite(values), mask):
        raise ValueError("CPU scorer and effective mask disagree")
    return mask, values


def start_fingerprint(obs, lane, width, filt):
    slot = lane * width
    f, card, native = (obs[k][slot] for k in ("features", "cards", "action_mask"))
    effective = filt.apply(f[None, :], native[None, :], np.array([slot]))[0] if obs["ready"][slot] else native
    return [bool(obs["ready"][slot]), *(c.array_sha(x) for x in (f, card, native, effective))]


def play(engine, bank, model, controls, seals, cases, device, prefix):
    width = len(controls)
    with patch.object(c, "WIDTH", width):
        env, seats, filt = restore(engine, bank, model, controls, seals)
        live = np.ones(len(cases), bool)
        initial = env.observe()
        events = [dict(actions=[], first_obs=start_fingerprint(initial, i, width, filt))
                  for i in range(len(cases))]
        boundaries = {}
        for _ in range(4000):
            if prefix:
                # Inspect before RecordedSeats.prepare can install the first next-turn replay board.
                o = env.observe()
                t = np.rint(o["features"][:, 0]*20).astype(int).reshape(-1, width)
                ready = o["ready"].reshape(-1, width)
                for i in np.flatnonzero(live):
                    root_turn = cases[i][0]["root"]["turn"]
                    if np.any(ready[i] & (t[i] > root_turn)):
                        seal = c.seal_lane(env, int(i), filt, seats)
                        g = seal["native"]["game"]
                        if g["turn"] != root_turn+1 or any(d and d[1] > root_turn for d in seal["sampler_done"]):
                            raise ValueError("Switch did not precede every next-turn replay injection")
                        boundaries[int(i)] = seal
                        events[i]["boundary_game_sha256"] = c.sha(c.canonical(g))
                        live[i] = False
            if not live.any():
                for i, row in enumerate(events):
                    row["board_draws"] = dict(seats.board_draws[i])
                    if set(row["board_draws"]) - set(controls[1:]):
                        raise ValueError("A scripted seat received a replay board")
                return events, boundaries
            obs, own, acts = c.observation(env, seats, live)
            mask, logits = scores(model, obs, own, filt, device)
            greedy = logits.argmax(1)
            for j, slot in enumerate(own):
                i = int(slot) // width
                m, _, arm = cases[i]
                row = events[i]
                action = int(greedy[j])
                if prefix and not row["actions"]:
                    expected = [True, *(m[k] for k in ("feature_sha256", "cards_sha256",
                                                       "native_mask_sha256", "effective_mask_sha256"))]
                    if row["first_obs"] != expected or not mask[j, [UP, m["model_action"]]].all():
                        raise ValueError("Source observation or legal root choices changed")
                    if device == "cuda" and action != m["model_action"]:
                        raise ValueError("Archived raw non-upgrade action changed")
                    action = UP if arm == "upgrade" else m["model_action"]
                if not mask[j, action]:
                    raise ValueError("Learner left effective mask")
                acts[slot] = action
                row["actions"].append(action)
            filt.record(own, acts[own])
            ended, info = c.step(env, live, acts, obs)
            for i in ended:
                events[i]["placement"] = int(info["placement"][i*width])
        raise ValueError("Opponent-switch run did not finish")


def run_shard(engine, bank, model, archive, cases, device):
    seals = [root_seal(m, archive[m["id"]], f) for m, f, _ in cases]
    prefix, boundaries = play(engine, bank, model, FIELDS["recorded"], seals, cases, device, True)
    survivors = sorted(boundaries)
    outcomes = {}
    if survivors:
        for field, controls in FIELDS.items():
            outcomes[field], _ = play(engine, bank, model, controls, [boundaries[i] for i in survivors],
                                      [cases[i] for i in survivors], device, False)
        for j in range(len(survivors)):
            if outcomes["recorded"][j]["first_obs"] != outcomes["mixed"][j]["first_obs"]:
                raise ValueError("Field switch altered learner observation before opponent preparation")
    index = {lane: j for j, lane in enumerate(survivors)}
    rows = []
    for i, (m, future, arm) in enumerate(cases):
        p = prefix[i]
        shared = dict(id=m["id"], future=future, arm=arm, seed=m["seed"], price=m["group"],
                      source_sha256=m["state_sha256"], prepared_root_sha256=c.lane_hash(seals[i]),
                      root_action=p["actions"][0], prefix_actions=p["actions"],
                      boundary_game_sha256=p.get("boundary_game_sha256"), illegal=0, rejected=0)
        for field in FIELDS:
            end = outcomes[field][index[i]] if i in index else p
            rows.append(dict(shared, field=field, placement=end["placement"], switched=i in index,
                             boundary_observation=end["first_obs"] if i in index else None,
                             suffix_board_draws=end["board_draws"] if i in index else {},
                             suffix_actions=end["actions"] if i in index else []))
    return rows


def summarize(rows, roots):
    table = {(r["id"], r["future"], r["arm"], r["field"]): r for r in rows}
    expected = set(product((m["id"] for m in roots), FUTURES, ARMS, FIELDS))
    if len(table) != len(rows) or set(table) != expected:
        raise ValueError("Missing matched source/future/action/field")
    cells = defaultdict(list)
    for m in roots:
        gains = {field: [] for field in FIELDS}
        for f in FUTURES:
            same = [table[m["id"], f, arm, field] for arm, field in product(ARMS, FIELDS)]
            if len({r["prepared_root_sha256"] for r in same}) != 1:
                raise ValueError("Action comparisons used different root states")
            for arm in ARMS:
                a, b = (table[m["id"], f, arm, field] for field in FIELDS)
                for k in ("prefix_actions", "boundary_game_sha256", "boundary_observation", "switched"):
                    if a[k] != b[k]:
                        raise ValueError("Opponent fields did not share recruitment and first fight")
            for field in FIELDS:
                gains[field].append(table[m["id"], f, "alternative", field]["placement"]
                                    - table[m["id"], f, "upgrade", field]["placement"])
        values = {k: float(np.mean(v)) for k, v in gains.items()}
        values["mixed_minus_recorded"] = values["mixed"] - values["recorded"]
        cells[m["seed"], m["group"]].append(values)
    return {metric: stratified([[r[metric] for r in cell] for cell in cells.values()], "switch."+metric)
            for metric in ("recorded", "mixed", "mixed_minus_recorded")}


def main(mode):
    roots, archive, hashes, source_digest = source_data()
    engine, bank, _, paths, reference = post.inputs()
    routes.torch.set_num_threads(2)
    if mode == "smoke":
        seed = next(iter(roots))
        m = roots[seed][0]
        model = c.load_policy(paths[seed][0], "cpu")
        rows = run_shard(engine, bank, model, archive, [(m, 1500, a) for a in ARMS], "cpu")
        if (len(rows) != 4 or not all(r["switched"] for r in rows)
                or any(set(r["suffix_board_draws"]) != set(FIELDS[r["field"]][1:]) for r in rows)):
            raise ValueError("CPU smoke did not exercise both projected layouts")
        routes.store.freeze(OUT / "cpu-smoke.json", dict(
            source_protocol_sha256=source_digest, source_sha256=routes.store.FINGERPRINT(Path(__file__)),
            seed=seed, root=m["id"], future=1500, weights=paths[seed][1], device="cpu-float32",
            rows=[{k: v for k, v in row.items() if k not in ("prefix_actions", "suffix_actions")} for row in rows]))
        print("CPU round-trip and matched root-turn prefix passed:", [(r["arm"], r["field"], r["placement"]) for r in rows])
        return
    spec = dict(source_protocol_sha256=source_digest, manifests=hashes, weights=reference["weights"],
                native=reference["native"], train_bank=reference["replay_banks"]["warmstart"],
                sources={Path(x).name: routes.store.FINGERPRINT(Path(x)) for x in
                         (__file__, source.__file__, post.__file__, c.__file__, fnd.fork.__file__)},
                fields=FIELDS, arms=ARMS, futures=FUTURES,
                design="All 32 locked stabilizer confirmation roots. Assign Upgrade or the archived raw non-upgrade "
                       "action at the same observation. Resume the frozen greedy policy with no later restriction. "
                       "Keep the seven recorded seats for the rest of the current recruit and first fight. "
                       "At the first future recruit, copy the identical native game to both fields before replay "
                       "injection. Mixed retains recorded seat 1 and releases seats 2-7 to native bots; replayed "
                       "boards and the bots' inherited resources/history persist. Carry early terminals into both "
                       "fields. This measures switching from these roots, conditional on their recorded history.",
                inference="Positive = mean rank gain from immediate Upgrade. Primary difference of gains, mixed "
                          "minus recorded. Average futures within native lobby, equally weight the two checkpoint "
                          "and price strata and bootstrap lobbies. Development diagnostic with fixed weights and bank.")
    protocol = OUT / "protocol.json"
    routes.store.freeze(protocol, spec)
    if mode == "prepare":
        print("Locked", protocol)
        return
    digest = routes.store.FINGERPRINT(protocol)
    rows = []
    for seed, members in roots.items():
        model = c.load_policy(paths[seed][0], "cuda")
        for start in range(0, len(members), 2):
            subset = members[start:start+2]
            cases = list(product(subset, FUTURES, ARMS))
            receipt = dict(protocol_sha256=digest, seed=seed, roots=[m["id"] for m in subset],
                           rows=len(cases)*len(FIELDS))
            path = OUT / "raw" / f"{seed}-{start:02d}.json.gz"
            rows.extend(routes.replay_shard(path, receipt, lambda: run_shard(engine, bank, model, archive, cases, "cuda")))
            print("Finished", seed, start+len(subset), "/", len(members), flush=True)
        del model
    effects = summarize(rows, sum(roots.values(), []))
    routes.store.freeze(OUT / "evidence.json", dict(protocol_sha256=digest, effects=effects,
                      roots=32, terminal_rows=len(rows), shared_prefix_terminals=sum(not r["switched"] for r in rows)//2))
    print(effects)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("smoke", "prepare", "run"))
    main(cli.parse_args().mode)
