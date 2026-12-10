"""Replay the early human route with an explicit immediate T2 End Turn."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import firestone_early_open_shop_route37 as original


L, mapping = original.L, original.mapping
ARMS = ("model", "route", "upgrade-and-end-only", "raw-close-route")
CONTRASTS = (("route", "model"), ("upgrade-and-end-only", "model"),
             ("route", "upgrade-and-end-only"), ("route", "raw-close-route"), ("raw-close-route", "model"))
CAPTURE_THROUGH_TURN = original.CAPTURE_THROUGH_TURN
ROOT_QUOTAS = original.ROOT_QUOTAS
DEPENDENCIES = (original.__file__, mapping.__file__, Path(__file__).with_name("evaluate_firestone_human_direct_end37.py"))
verify_engine = original.verify_engine


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(proof_files):
    named = {p.name:p for p in proof_files}
    protocol_path, summary_path, cases_path = (named[k] for k in ("protocol.json", "summary.json", "candidate-routes.json"))
    summary, cases, native, mapped = [json.loads(path.read_bytes()) for path in (
        summary_path,cases_path,named["native-action-checks.json"],named["mapping-evidence.json"])]
    source_protocol = json.loads(protocol_path.read_bytes())
    if (summary["protocol_sha256"] != sha(protocol_path) or summary["candidate_routes_sha256"] != sha(cases_path)
            or cases["protocol_sha256"] != summary["protocol_sha256"]
            or mapped["candidate_routes_sha256"] != sha(cases_path) or mapped["human_summary_sha256"] != sha(summary_path)
            or mapped["human_protocol_sha256"] != sha(protocol_path) or mapped["ledger_sha256"] != sha(named["mapped-actions.json.gz"])
            or mapped["sequences_sha256"] != sha(named["early-route-original-xml.json.gz"])
            or mapped["native_mapper_sha256"] != sha(Path(mapping.__file__))
            or mapped["train_sha256"] != source_protocol["train_bank_sha256"]
            or native["train_bank"]["bank_sha256"] != source_protocol["train_bank_sha256"]
            or native["native"] != "6c2afe6701810e7c" or native["native_action_count"] != mapping.N_ACTIONS
            or source_protocol["build"] != 258741 or source_protocol["eligible_sources"] != 185
            or mapped["pattern"] != original.PATTERN or mapped["independent_discrepancies"]):
        raise ValueError("Train-only V2 human sequence, native action proof and mapping do not agree")
    examples = cases["patterns"][original.PATTERN]["examples"]
    counts = Counter()
    for case in examples:
        entry = summary["source_records"][case["source_game"]]
        path = (summary_path.parent / entry["path"]).resolve()
        if not path.is_relative_to((summary_path.parent / "records").resolve()) or sha(path) != entry["sha256"]:
            raise ValueError("Human reconstruction record does not match its V2 proof")
        data = json.loads(gzip.decompress(path.read_bytes()))
        by_turn = {r["turn"]:r for r in data["rounds"]}
        after, t2 = case["ordinals"], by_turn[2]
        located = [a for a in t2["events"] if a["ordinal"] == after["upgrade"]]
        if len(located) != 1 or located[0]["family"] != "upgrade" or not located[0]["receipt"]:
            raise ValueError("Human T2 Upgrade landmark is absent")
        remaining = [a for a in t2["events"] if a["ordinal"] > after["upgrade"]]
        first_two = [a["ordinal"] for a in by_turn[3]["events"][:2]] == [after["buy"], after["field"]]
        counts.update(sources=1, no_logged_T2_action_after_upgrade=int(not remaining),
                      only_logged_T2_action_upgrade=int(len(t2["events"]) == 1),
                      recorded_freeze_after_upgrade=int(any(a["family"]=="freeze" for a in remaining)),
                      only_logged_T2_action_upgrade_and_T3_buy_deploy_first_two=int(len(t2["events"])==1 and first_two))
    if counts["no_logged_T2_action_after_upgrade"] < 2 or counts["sources"] != mapped["coverage"]["positive_sources"]:
        raise ValueError("V2 sources did not support the immediate-close inference")
    return dict(
        source_pattern=original.PATTERN, V2_wire_counts=dict(counts), V2_recorder_mapping=mapped["coverage"],
        source_close_inference="No subsequent recorder action was logged before the verified T2 recruit-to-combat boundary. "
                               "The XML does not directly record the End Turn press. Use explicit End in the simulator.",
        root="First ordinary T2 Tier 1 paid Upgrade which uses all current Gold, at zero native T2 actions. "
             "All current native ordinary shop slots must have frozen=false. A kept slot from T1 whose freeze "
             "was cleared at T2 opening can be eligible; retained counts are recorded.",
        route="Upgrade T2 and immediately issue native End, with live masks and the no-frozen-slot guard checked "
              "again after Upgrade. At first ordinary T3 decision at Tier 2, apply the existing exact highest-score "
              "affordable Tier 2 opening-shop Buy then same-EID Play. If opening contains any retained or overlapping "
              "T2 shop slot, fall back to the model. This includes potential automatic hero freeze at End.",
        comparator="Upgrade-and-End-only applies the identical legal T2 pair, then raw T3; unrestricted model "
                   "receives no intervention. Raw-close-route replicates the older rule, using raw T2 remainder "
                   "after Upgrade and the same Tier 2 opening Buy/Play without a clean-shop restriction. "
                   "Direct-End versus raw-close-route is diagnostic for the changed close policy.",
        verification="Native End proof requires prior T2 actions_this_turn=1, unfrozen shop and actual ended_turn "
                     "or advanced native turn. When the route reaches T3, record retained flags and T2/T3 SID overlap. "
                     "All assigned failures remain in terminal comparison. No voluntary Freeze is forced or masked.")


def unfrozen(native):
    return bool(native["shop"]) and all(s.get("frozen") is False for s in native["shop"])


def prefilter(view, catalog):
    return original.prefilter(view,catalog) and bool(view["mask"][L.A_END])


def eligible(view, catalog):
    if not prefilter(view,catalog):
        return None
    base = original.eligible(view,catalog)
    native = view["native"]
    if base is None or not unfrozen(native) or native.get("game_turn") != 2 or native.get("ended_turn") is not False:
        return None
    return dict(base, initial_shop_sids=[s["sid"] for s in native["shop"]],
                initial_kept_from_T1=sum(bool(s.get("kept")) for s in native["shop"]))


def choose(arm, meta, view, history, catalog):
    if not history:
        if eligible(view,catalog) != meta["context"]:
            return {"stop":"early_unfrozen_upgrade_unavailable"}
        return dict(phase="T2-upgrade", action=L.A_UPGRADE)
    if arm == "raw-close-route":
        return original.choose("route",meta,view,history,catalog)
    native = view["native"]
    if len(history) == 1:
        if (view["turn"] != 2 or view["tier"] != 2 or not view["ordinary"] or native["actions_this_turn"] != 1
                or native["ended_turn"] or not unfrozen(native) or
                mapping.resolve_native("end",native,view["mask"]).actions != (L.A_END,)):
            return {"stop":"immediate_unfrozen_T2_end_unavailable"}
        return dict(phase="T2-direct-end", action=L.A_END, complete_after=arm=="upgrade-and-end-only",
                    pre_end_shop_sids=[s["sid"] for s in native["shop"]])
    if len(history) == 2:
        if view["turn"] != 3 or view["tier"] != 2 or not view["ordinary"] or native["actions_this_turn"]:
            return {"stop":"first_ordinary_T3_opening_unavailable"}
        old = set(history[-1]["command"]["pre_end_shop_sids"])
        opening = {s["sid"] for s in native["shop"]}
        kept = sum(bool(s.get("kept")) for s in native["shop"])
        details = dict(opening_shop_sids=sorted(opening), T2_to_T3_overlap=sorted(opening & old), T3_kept_slots=kept)
        history[-1]["proof"].update(details)
        if kept or opening & old:
            return {"stop":"T3_shop_contains_carried_offer"}
        candidate = original.opening_candidate(view,catalog)
        return candidate if candidate else {"stop":"no_legal_affordable_fresh_T3_tier_2_purchase"}
    return original.choose("route",meta,view,[history[0],history[-1]],catalog)


def verify(arm, meta, command, before, after, receipt):
    if command["phase"] != "T2-direct-end":
        return original.verify(arm,meta,command,before,after,receipt)
    proved = (receipt["verified"] and before["game_turn"] == 2 and before["actions_this_turn"] == 1
              and not before["ended_turn"] and unfrozen(before) and (after["ended_turn"] or after["game_turn"] > 2))
    result = dict(receipt, verified=bool(proved), game_turn_before=before["game_turn"],
                  game_turn_after=after["game_turn"], actions_before=before["actions_this_turn"],
                  ended_flag_after=after["ended_turn"],
                  frozen_shop_sids_immediately_after_end=[s["sid"] for s in after["shop"] if s.get("frozen")])
    if not proved:
        result["reason"] = "native_end_turn_transition_unverified"
    return result
