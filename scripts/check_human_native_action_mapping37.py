"""Exercise recorder-to-native action-family primitives on frozen, training-side native clones."""
from pathlib import Path

import evaluate_post_triple37 as post
import evaluate_upgrade_stabilizer37 as source
from firestone_human_action_mapping37 import resolve_native, verify_layout
import firestone_human_action_mapping37 as mapping


c, routes = post.c, post.routes
OUT = source.OUT.parent / "firestone-human-routes-v1" / "mapping"


def player(clone):
    return c.orjson.loads(clone.state_json())["players"][0]


def legal(clone):
    return tuple(bool(v) for v in clone.legal_mask(0))


def hand_minion(p, eid):
    return next((h for h in p["hand"] if h["item"].get("Minion", {}).get("eid") == eid), None)


def run():
    engine, _, _, _, foundation = post.inputs()
    verify_layout(engine)
    digest = routes.store.FINGERPRINT(source.OUT / "protocol.json")
    env = post.fnd.env_at(engine, 1, 2_051_000_000)
    evidence, manifests = {}, {}
    for seed in routes.MODELS:
        directory = source.OUT / "confirm"
        path = directory / f"roots-{seed}.json"
        archive_path = directory / f"states-{seed}.json.gz"
        m = routes.read(path)
        if (m["protocol_sha256"] != digest or m["archive_sha256"] != routes.store.FINGERPRINT(archive_path)):
            raise ValueError("Training-side native fixtures changed")
        manifests[str(seed)] = routes.store.FINGERPRINT(path)
        archive = c.read_gz(archive_path)
        for root in m["items"]:
            seal = post.fnd.fork.rerandomized_data(archive[root["id"]], root, 0)
            env.load(0, c.orjson.dumps(seal["native"]).decode())
            p = seal["native"]["game"]["players"][0]
            for family in ("upgrade", "refresh", "sell", "buy"):
                if family in evidence:
                    continue
                clone = env.game(0)
                entity = (root["target"]["sid"] if family == "buy" else
                          p["board"][0]["eid"] if family == "sell" and p["board"] else None)
                choice = resolve_native(family, p, legal(clone), entity=entity)
                if not choice.actions:
                    continue
                action = choice.unique()
                clone.step(0, action)
                after = player(clone)
                old_sids = {s["sid"] for s in p["shop"]}
                new_sids = {s["sid"] for s in after["shop"]}
                delivered = (after["tier"] == p["tier"]+1 if family == "upgrade" else
                             new_sids != old_sids if family == "refresh" else
                             entity not in {b["eid"] for b in after["board"]} if family == "sell" else
                             entity not in new_sids and hand_minion(after, root["target"]["eid"]) is not None)
                if not delivered:
                    raise ValueError(f"Accepted {family} failed native entity/tier proof")
                evidence[family] = dict(root=root["id"], action=action, entity=entity, native_effect_verified=True)
            # Use the same non-triple target the capture validated. Test targeted follow-through
            # only when the real native card opens a Target choice after deployment.
            if "target" in evidence and "play" in evidence:
                continue
            clone = env.game(0)
            purchase = resolve_native("buy", p, legal(clone), entity=root["target"]["sid"]).unique()
            clone.step(0, purchase)
            after_buy = player(clone)
            h = hand_minion(after_buy, root["target"]["eid"])
            if h is None:
                continue
            positions = resolve_native("play", after_buy, legal(clone), entity=h["hid"])
            if not positions.actions:
                continue
            pos = len(after_buy["board"])
            choice = resolve_native("play", after_buy, legal(clone), entity=h["hid"], position=pos)
            if not choice.actions:
                continue
            action = choice.unique()
            clone.step(0, action)
            after = player(clone)
            if root["target"]["eid"] not in {m["eid"] for m in after["board"]}:
                raise ValueError("Target minion did not land on board")
            evidence.setdefault("play", dict(root=root["id"], buy=purchase, hand_hid=h["hid"], action=action,
                inserted_position=pos, admissible_positions_before_choosing=list(positions.actions),
                deployed_eid=root["target"]["eid"], native_effect_verified=True))
            pending = after["pending"][-1] if after["pending"] else {}
            options = pending.get("Target", {}).get("options", [])
            legal_options = [(eid, resolve_native("target", after, legal(clone), target_entity=eid)) for eid in options]
            for target, choices in legal_options:
                if choices.actions:
                    selected = choices.unique()
                    clone.step(0, selected)
                    evidence["target"] = dict(root=root["id"], play=action, pending_options=options, target_eid=target,
                                              action=selected, native_acceptance=True)
                    break
    expected = {"upgrade", "refresh", "buy", "sell", "play"}
    if not expected <= set(evidence):
        raise ValueError(f"Missing native fixture proofs: {expected-set(evidence)}")
    result = dict(build=foundation["build"], native=foundation["native"], native_action_count=engine.N_ACTIONS,
                  native_layout=mapping.LAYOUT, source_sha256={Path(p).name: routes.store.FINGERPRINT(Path(p))
                  for p in (__file__, mapping.__file__)}, train_bank=foundation["replay_banks"]["warmstart"],
                  fixture_manifests=manifests, tests=evidence,
                  scope="Native legal action and post-step effects on saved training-side simulator states. "
                        "These tests do not provide native snapshots of the human games.")
    routes.store.freeze(OUT / "native-action-checks.json", result)
    print("Native fixture proofs:", ", ".join(evidence), flush=True)


if __name__ == "__main__":
    run()
