"""Aggregate trace quantities. All medians condition on reaching the end-recruit snapshot."""
from collections import Counter
import gzip
import json
from statistics import mean, median

from audit import OUT, CAT


BY_ID = {c["id"]: c for c in CAT.values()}


def size(board):
    return sum(u["atk"] + u["hp"] for u in board)


def summarize(games):
    places = [g["placement"] for g in games]
    summary = dict(mean=mean(places), placements=places, top4=sum(p <= 4 for p in places),
                   bottom2=sum(p >= 7 for p in places), turns={})
    summary["first_upgrade_through_T9"] = dict(Counter(
        str(next((a["turn"] for a in g["actions"] if a["kind"] == "upgrade"), "none")) for g in games))
    for t in range(5, 10):
        records = [g for g in games if str(t) in g["turns"]]
        rows = [g["turns"][str(t)] for g in records]
        boards = [r["board"] for r in rows]
        actions = [[a for a in g["actions"] if a["turn"] == t] for g in records]
        first_cost = [next(a["cost"] for a in aa if a["can_upgrade"]) for aa in actions if any(a["can_upgrade"] for a in aa)]
        buys = Counter(a["subject"] for aa in actions for a in aa if a["kind"] == "buy")
        summary["turns"][t] = dict(
            end_recruit=len(records), tier=median(r["tier"] for r in rows), gold=median(r["gold"] for r in rows),
            atk_hp=median(size(b) for b in boards), full=sum(len(b) == 7 for b in boards),
            actions_by_kind=Counter(a["kind"] for aa in actions for a in aa),
            most_bought=dict(buys.most_common(6)), could_upgrade=len(first_cost),
            free_upgrade_available=sum(any(a["can_upgrade"] and a["cost"] == 0 for a in aa) for aa in actions),
            upgrade_taken=sum(any(a["kind"] == "upgrade" for a in aa) for aa in actions),
            median_first_legal_upgrade_cost=median(first_cost) if first_cost else None,
            completed_gatherer_on_board=sum(any(u["id"].startswith("BG37_400") and u["mission_done"] for u in b) for b in boards),
            golden_units=median(sum(u["golden"] for u in b) for b in boards),
            boards_with_above_tavern_pool_minion=sum(any(BY_ID[u["id"]]["tier"] > r["tier"] and
                BY_ID[BY_ID[u["id"]]["normal_id"] or u["id"]]["in_pool"] for u in r["board"]) for r in rows),
            boards_with_timewarped_minion=sum(any(BY_ID[u["id"]]["name"].startswith("Timewarped ") for u in b) for b in boards),
            used_timewarp=sum(any(a["pending"] == "Timewarp" and a["subject"] for a in aa) for aa in actions))
    return summary


if __name__ == "__main__":
    combined = {}
    for label in ("A1", "script", "mixed"):
        data = json.loads(gzip.decompress((OUT / f"{label}.json.gz").read_bytes()))
        combined[label] = summarize(data["games"])
    (OUT / "summary.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
