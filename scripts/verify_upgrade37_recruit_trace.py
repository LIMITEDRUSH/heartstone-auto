"""Independently check card-identity and observation accounting from committed fork traces."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path


OUT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/upgrade-forks"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_snapshot(s):
    assert s["board_size"] == len(s["board"]) <= 7
    assert s["total_atk_hp"] == sum(m["atk"] + m["hp"] for m in s["board"])
    assert s["growth_sources"] == [m["card"] for m in s["board"] if m["growth"]]


def board_eids(turn):
    end = turn.get("end")
    if end is None:
        assert turn["end_timing"] == "no_explicit_end"
        return None
    assert turn["end_timing"] == "chosen_end"
    check_snapshot(end)
    ids = set(end["board_eids"])
    assert len(ids) == end["board_size"]
    return ids


def check_trace(row, result):
    tr, start = row["trace"], row["turn"]
    assert tr["fork_was_override"] == (row["root_action"] != row["preferred_action"])
    assert tr["turns"][str(start)]["start"] == row["root"]
    assert all(int(t) in (start, start + 1) for t in tr["turns"])
    if tr["next_turn_entry"] is not None:
        check_snapshot(tr["next_turn_entry"])
        assert tr["next_turn_entry"]["turn"] == start + 2
    final = board_eids(tr["turns"][str(start + 1)]) if str(start + 1) in tr["turns"] else None
    events = []
    result["branches"] += 1
    for turn, rec in sorted(tr["turns"].items(), key=lambda item: int(item[0])):
        t = int(turn)
        check_snapshot(rec["start"])
        endids = board_eids(rec)
        assert rec["start"]["turn"] == t
        assert row["assist"] or rec["assisted_changes"] == 0
        changes = sum(e["helper_changed"] for e in rec["events"])
        assert changes <= rec["assisted_changes"]
        result["all_action_overrides_after_root"] += rec["assisted_changes"]
        result["reached_turns"] += 1
        result["observed_ends"] += int(endids is not None)
        observed = False
        for view in rec["shop_views"]:
            assert view["source"] in ("normal","timewarp")
            for offer in view["cards"]:
                assert offer["above_start_tier"] == (offer["tier"] > row["root"]["tier"])
                observed |= view["source"] == "normal" and offer["minion"] and offer["above_start_tier"]
        result["turns_above_start_tier_minion_shown_in_normal_shop"] += int(observed)
        for i, e in enumerate(rec["events"]):
            if e["is_fork"]:
                assert i == 0 and t == start and not e["helper_changed"]
            if e["helper_changed"]:
                assert row["assist"] and e["kind"] in ("buy","sell","play")
            if e["kind"] in ("buy","play","sell") and e["minion"]:
                assert isinstance(e["eid"], int) and isinstance(e["card"], str)
                if e["kind"] != "sell":
                    assert e["retained_at_end"] == (e["eid"] in endids if endids is not None else None)
                    assert e["retained_at_window_end"] == (e["eid"] in final if final is not None else None)
            events.append(e)
    purchased = set()
    chains = set()
    for e in events:
        if e["eid"] is None:
            continue
        if e["kind"] == "buy":
            purchased.add((e["eid"],e["card"]))
        if e["kind"] == "play" and (e["eid"],e["card"]) in purchased:
            chains.add(e["eid"])
    result["distinct_purchased_minions"] += len(purchased)
    result["distinct_purchased_then_played_minions"] += len(chains)
    if final is not None:
        result["branches_with_window_end"] += 1
        result["distinct_purchased_then_played_with_window_end"] += len(chains)
        result["distinct_purchased_then_played_and_retained_at_window_end"] += len(chains & final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Only inspect available receipts, without publishing.")
    args = parser.parse_args()
    plan = (OUT / "protocol.json").read_bytes()
    fingerprints, groups, result = {}, set(), defaultdict(Counter)
    for path in sorted((OUT / "raw").glob("*.receipt.json")):
        receipt = json.loads(path.read_bytes())
        raw = path.with_name(path.name.replace(".receipt.json", ".json.gz")).read_bytes()
        assert receipt["sha256"] == sha(raw) and receipt["protocol_sha256"] == sha(plan)
        rows = json.loads(gzip.decompress(raw))
        assert len(rows) == receipt["rows"] == len(receipt["state_ids"]) * 12
        for r in rows:
            group = (r["seed"], r["state_id"], r["future"], r["immediate"], r["assist"])
            assert group not in groups and r["state_id"] in receipt["state_ids"]
            groups.add(group)
            check_trace(r, result[f"{r['seed']}/{r['immediate']}/{'assisted' if r['assist'] else 'model'}"])
        fingerprints[path.name] = receipt["sha256"]
    print(f"Verified {len(groups)} card-event traces from {len(fingerprints)} committed shards.")
    if args.partial:
        return
    expected = {(s, st["state_id"], f, a, h) for s in (19001,29003)
                for st in json.loads((OUT / f"states-{s}.json").read_bytes())["states"]
                for f in range(3) for a in ("up","stay") for h in (False,True)}
    assert groups == expected
    payload = dict(protocol_sha256=sha(plan), traces=len(groups), source_shards=fingerprints,
                   totals=result, scope="Action and entity counts use repeated counterfactual paths. Same-entity "
                   "buy/play/window-end chains only count the original purchased minion on the final board; "
                   "window-end rates have a separate denominator to represent missing END or death.")
    target = OUT / "recruit-trace-audit.json"
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf8")
    partial.replace(target)


if __name__ == "__main__":
    main()
