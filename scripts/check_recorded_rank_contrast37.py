"""Measure distinct actual recorded-rival placement targets within existing mixed training lobbies."""
import argparse
from math import comb
from pathlib import Path

import check_mixed_table_coverage37 as source

r,c,mix=source.r,source.c,source.mix
OUT=mix.research.OUT/"recorded-rank-ppo-v1"


def score_order(order,fixed):
    if sorted(order)!=list(range(8)) or len(set(fixed))!=len(fixed):
        raise ValueError("Invalid actual final order")
    return {seat:sum(other in fixed for other in order[j+1:])/len(fixed)
            for j,seat in enumerate(order) if seat not in fixed}


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        src=source.OUT
        result=mix.read(src/"coverage.json")
        if result["eligible_for_training"] or result["native_lobbies"]!=288:
            raise ValueError("This change follows the failed winner-curriculum gate")
        r.store.freeze(OUT/"contrast-protocol.json",dict(driver=r.train.sha(Path(__file__)),source=r.train.sha(src/"coverage.json"),
            prior_exposure="We already know frequencies of first and recorded second. This is an exploratory measure for a different training objective on the existing 288 training-only lobbies, not an independent test.",
            hypothesis="Peer-only first-place wins seldom include a recorded runner-up. A different signal may nonetheless be available from the whole actual order: which learning seats finished above the recorded opponents in the same table. In seven-recorded normal games this fraction is exactly (8-native_rank)/7. No participant, human identity, opponent roster label or result is an actor input.",
            measurement="For each roster compute fraction of learner-vs-recorded placement pairs won, per-table learner score range, fraction of distinct peer pairs with different recorded-rival scores, and actually paid high-tier learner trajectories above at least one recorded rival. With a single learner on a normal seven-recorded table verify exact equivalence to (8-rank)/7.",
            gate="For each seed and each of one- and three-recorded rosters require at least 8 of 48 distinct lobbies with two learning seats achieving different fractions, and at least 8 separate paid high-tier lobbies with a learner beating a recorded rival. Across the two rosters require at least 5% of within-table peer pair comparisons to have unequal recorded-rival outcomes, and require nonzero observed wins and losses versus recorded opponents in both rosters. Otherwise do not train this new signal. No change to earlier winner qualification."))
        if register:
            return
        summary={};passed=True
        for s in source.KEYS:
            summary[s]={}
            for n in (1,3,7):
                counts=dict(halls=0,learner_rival_pairs=0,outranked_recorded=0,informative_halls=0,
                            paid_high_win_halls=0,unequal_peer_pairs=0,all_peer_pairs=0)
                for i in range(6):
                    record=c.read_gz(src/str(s)/f"recorded-{n}-{i:02d}.json.gz")
                    pos=record["recorded_positions"]
                    for lane,h in enumerate(record["halls"]):
                        scores=score_order(h["finish_order"],pos)
                        ranks={a["seat"]:a for a in record["learners"] if a["lane"]==lane}
                        if set(ranks)!=set(scores):
                            raise ValueError("Unmatched owned seats")
                        if n==7 and any(abs(v-(8-ranks[p]["rank"])/7)>1e-7 for p,v in scores.items()):
                            raise ValueError("Seven-rival placement equivalence failed")
                        counts["halls"]+=1
                        counts["learner_rival_pairs"]+=len(scores)*n
                        counts["outranked_recorded"]+=round(sum(scores.values())*n)
                        counts["informative_halls"]+=len(set(scores.values()))>1
                        counts["all_peer_pairs"]+=comb(len(scores),2)
                        counts["unequal_peer_pairs"]+=sum(v!=w for p,v in scores.items() for q,w in scores.items() if q>p)
                        counts["paid_high_win_halls"]+=any(v>0 and ranks[p]["paid"] and ranks[p]["high"] for p,v in scores.items())
                if counts["halls"]!=48:
                    raise ValueError("Missing training coverage")
                summary[s][n]=counts
                if n<7:
                    passed=passed and min(counts["informative_halls"],counts["paid_high_win_halls"])>=8 and 0<counts["outranked_recorded"]<counts["learner_rival_pairs"]
            sub=[summary[s][n] for n in (1,3)]
            passed=passed and sum(v["unequal_peer_pairs"] for v in sub)>=.05*sum(v["all_peer_pairs"] for v in sub)
        r.store.freeze(OUT/"contrast.json",dict(eligible_for_training=bool(passed),new_lobbies=0,by_seed=summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
