"""Exercise voluntary End versus Freeze+End on shared archived T2 native games."""
from collections import Counter
from pathlib import Path

import audit_firestone_human_mapping37 as mapping
import evaluate_firestone_human_route37 as study


def game_state(clone):
    return study.c.orjson.loads(clone.state_json())


def shop_snapshot(game):
    p = game["players"][0]
    return dict(turn=game["turn"], tier=p["tier"], gold=p["gold"], ended=p["ended_turn"],
                actions_this_turn=p["actions_this_turn"], freezes_this_turn=p["freezes_this_turn"],
                slots=[dict(sid=s["sid"], frozen=s["frozen"], kept=s["kept"], filled=s["filled"],
                            minion_tier=s["item"].get("Minion", {}).get("tier")) for s in p["shop"]])


def issue(clone, seat, action):
    if not clone.legal_mask(seat)[action]:
        raise ValueError("Action not legal in cloned game")
    clone.step(seat, action)


def rollout(clone, freeze):
    before = shop_snapshot(game_state(clone))
    issue(clone, 0, 3)
    upgraded = shop_snapshot(game_state(clone))
    if (before["turn"], before["tier"], upgraded["turn"], upgraded["tier"]) != (2,1,2,2):
        raise ValueError("Upgrade delivered at wrong time")
    if freeze:
        issue(clone, 0, 2)
    pre_end = shop_snapshot(game_state(clone))
    issue(clone, 0, 0)
    closed = shop_snapshot(game_state(clone))
    if closed["turn"] == 2 and not closed["ended"]:
        raise ValueError("Native End left seat actionable on T2")
    for _ in range(8):
        if clone.turn != 2:
            break
        # This is a state-transition fixture. Other seats finish their current recruitment
        # without purchases; clear mandatory prompts via a legal option only when necessary.
        for seat in range(1,8):
            if clone.turn != 2:
                break
            if not clone.needs_action(seat):
                continue
            mask = clone.legal_mask(seat)
            action = 0 if mask[0] else next(i for i, ok in enumerate(mask) if ok)
            issue(clone, seat, action)
    opening = shop_snapshot(game_state(clone))
    if opening["turn"]!=3 or opening["tier"]!=2 or opening["ended"] or opening["actions_this_turn"]:
        raise ValueError("The natural T3 opening was not captured before the learner acted")
    start_sids = {s["sid"] for s in pre_end["slots"]}
    next_sids = {s["sid"] for s in opening["slots"]}
    return dict(before=before, after_upgrade=upgraded, before_end=pre_end, after_end=closed, opening=opening,
                start_shop_size=len(start_sids), opening_shop_size=len(next_sids), retained=len(start_sids & next_sids),
                new=len(next_sids-start_sids), opening_tier_two=sum(s["minion_tier"]==2 for s in opening["slots"]))


def run():
    engine, _, _, _, _ = study.prior.inputs()
    env = study.fnd.env_at(engine, 1, 2_068_000_027)
    folder = study.OUT/"confirm"
    protocol = study.sha(study.OUT/"protocol.json")
    results, manifests = {}, {}
    for seed in (19001,29003):
        fp, ap = folder/f"roots-{seed}.json", folder/f"states-{seed}.json.gz"
        meta = study.routes.read(fp)
        if meta["protocol_sha256"] != protocol or study.sha(ap) != meta["archive_sha256"]:
            raise ValueError("Saved native confirmation roots have inconsistent provenance")
        archive = study.c.read_gz(ap)
        manifests[seed] = study.sha(fp)
        for r in meta["items"]:
            seal = study.prepare_state(archive, r, 1901)
            env.load(0, study.c.orjson.dumps(seal["native"]).decode())
            results[r["id"]] = {mode:rollout(env.game(0), flag) for mode,flag in (("end",False),("freeze_end",True))}
    counts = {}
    for mode in ("end","freeze_end"):
        c = Counter()
        for v in results.values():
            a = v[mode]
            orig = a["before"]["slots"]
            c["roots"] += 1
            c["initially_partially_or_fully_frozen"] += any(s["frozen"] for s in orig)
            c["upgrade_changed_shop_identity_or_flags"] += orig != a["after_upgrade"]["slots"]
            c["immediate_ended_turn_flag_T2"] += a["after_end"]["turn"]==2 and a["after_end"]["ended"]
            c["opening_all_old_slots_replaced"] += a["retained"]==0
            c["opening_at_least_one_retained"] += a["retained"]>0
            c["opening_at_least_one_new_slot"] += a["new"]>0
            c["opening_size_larger_than_pre_end"] += a["opening_shop_size"] > a["start_shop_size"]
            c["opening_has_printed_tier_two_minion"] += a["opening_tier_two"]>0
            c["opening_contains_kept"] += any(s["kept"] for s in a["opening"]["slots"])
            c["all_initially_unfrozen_still_retains_any"] += not any(s["frozen"] for s in orig) and a["retained"]>0
        counts[mode] = dict(c)
    payload = dict(protocol_sha256=protocol, manifest_sha256=manifests, source_sha256=study.sha(Path(__file__)),
                   scope="32 existing native V1 confirmation roots, shared first confirm RNG key, other seats close "
                   "immediately in the fixture. Tests transition and shop identity only; no ranking or new-lobby inference.",
                   counts=counts, by_root=results)
    mapping.publish(mapping.OUT/"native-shop-close-checks.json", payload)
    print(counts)


if __name__=="__main__":
    run()
