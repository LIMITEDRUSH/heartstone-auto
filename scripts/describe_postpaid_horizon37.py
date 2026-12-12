"""Count remaining recruit opportunities after a natural investment in existing fitting games."""
from collections import Counter
from pathlib import Path

from describe_reverse_warbands37 import ROOT, archive, digest, frozen, read


DATA = ROOT / "postpaid-target-policy-v1"
OUT = DATA / "horizon"


def analyze():
    lock = read(DATA / "data-lock.json")
    fitting = [i for i in range(1, 97) if i % 4]
    frozen(OUT / "definition.json", dict(
        program=digest(Path(__file__)), data=digest(DATA / "data-lock.json"), blocks=fitting,
        population="Only the unmodified native actor from the 72 fitting blocks per seed. All roots in the denominator. "
                   "After the first elective positive-price upgrade count subsequent submitted actions and distinct later "
                   "turns with an explicit accepted END. The END count is a lower bound when a turn ends via a native "
                   "transition without an explicit END. These are descriptive opportunities under fixed actors, not causal "
                   "returns, willingness to invest earlier, or an independent transfer check. No new simulations."))
    result = {}
    for seed in (19001, 29003):
        counts, turns, remaining, later_ends, by_rank = (Counter() for _ in range(5))
        roots = set()
        for i in fitting:
            idx = DATA / str(seed) / f"block-{i:03}.json"
            if digest(idx) != lock[f"{seed}/{i}"]:
                raise ValueError("Original fitting reference changed")
            ref = read(idx)
            for row in archive(Path(ref["path"]), ref["sha256"])["arms"]["natural"]:
                if row["native_seed"] in roots:
                    raise ValueError("Repeated normal opening")
                roots.add(row["native_seed"])
                counts["all"] += 1
                fee = row["first_fee"]
                if fee is None:
                    continue
                at, t = fee["at"], fee["turn"]
                if row["actions"][at] != 3 or fee["price"] <= 0 or not any(
                    u["decision"] == at and u["turn"] == t and u["price"] == fee["price"] for u in row["upgrades"]
                ):
                    raise ValueError("First fee does not match the actual submitted upgrade")
                future_actions = len(row["actions"]) - at - 1
                later = len({v["turn"] for v in row["end_turn"] if v["turn"] > t})
                counts["paid"] += 1
                counts["paid_with_two_later_explicit_ends"] += later >= 2
                counts["paid_with_ten_more_submissions"] += future_actions >= 10
                counts["paid_then_bought_and_fielded_higher_tier_by_following_turn"] += any(
                    a["printed"] > a["paid"]["tier"] and a["board"] is not None and
                    a["board"][1] <= a["paid"]["turn"] + 1 for a in row["acquisitions"])
                turns[t] += 1
                later_ends[later] += 1
                remaining[future_actions] += 1
                by_rank[row["placement"]] += 1
        if counts["all"] != len(fitting)*32:
            raise ValueError("Incomplete fitting archive")
        result[seed] = dict(counts=counts, first_paid_turn=turns, later_explicit_ends=later_ends,
                            later_submissions=remaining, paid_placement=by_rank)
    frozen(OUT / "results.json", dict(definition=digest(OUT / "definition.json"), seeds=result))


if __name__ == "__main__":
    analyze()
