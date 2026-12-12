"""Train and assess both continuations at independently coverage-qualified funding decisions."""
import argparse
from pathlib import Path
from unittest.mock import patch

import qualify_matched_market_roots37 as coverage
import assess_matched_market37 as assessment

train, fork, market = coverage.train, coverage.fork, coverage.market
ORIGINAL = train.OUT
OUT = ORIGINAL.parent/"matched-funding-continuation-v2"
RUN = train.RUN.parent/OUT.name


class Funding(fork.Controller):
    def opportunity(self,f,ids,mask,j,a,core,warm):
        buy = coverage.alternative(f,mask,j,a,warm,self.previous[j])
        if buy is None:
            return None
        h, pos = self.slots[j]//8, buy-fork.L.A_BUY
        item = f[j,slice(*fork.L.F["shop"])].reshape(fork.L.N_SHOP,fork.L.ITEM_F)[pos]
        turn, fee, gold = round(20*float(f[j,0])), round(10*float(f[j,11])), round(10*float(f[j,7]))
        price = round(5*float(item[2]))
        card = int(ids[j,fork.L.C["shop"][0]-fork.L.C["board"][0]+pos])
        exclusive = fee+price>gold
        x = fork.timing.features(f[j],mask[j],core[j],buy)
        x.extend([a==fork.L.A_UPGRADE,self.fees[h] is not None,price/5,float(item[10]),float(item[11]),exclusive])
        return dict(at=int(self.at[h]),turn=turn,tier=round(6*float(f[j,10])),fee=fee,gold=gold,
                    price=price,card=card,buy=buy,original=a,exclusive=exclusive,features=list(map(float,x)))


def register():
    result = train.mix.read(coverage.OUT/"results.json")
    if result["selected"]!="alternative" or result["optimization_steps"] or result["terminal_ranks_used"]:
        raise ValueError("The outcome-blind enrollment selection does not license this route")
    old = train.mix.read(ORIGINAL/"protocol.json")
    if (old["collector"]!=train.sha(Path(fork.__file__)) or old["trainer"]!=train.sha(Path(train.__file__))
            or old["assessment"]!=train.sha(Path(assessment.__file__))):
        raise ValueError("Locked training or assessment implementation changed")
    train.store.freeze(ORIGINAL/"insufficient.json",dict(training_updates=0,
        evidence=train.sha(coverage.OUT/"results.json"),original_counts=result["counts"],
        why="Too few natural fees at the original first competing transaction before learning. The unchanged direction-reversal criterion is at risk. Original fixture optimized only discarded gradient checks. No accepted training checkpoints or new independent performance outcomes."))
    train.store.freeze(OUT/"protocol.json",dict(old, version=2, wrapper=train.sha(Path(__file__)),
        enrollment_implementation=train.sha(Path(coverage.__file__)), original_design=train.sha(ORIGINAL/"protocol.json"),
        coverage_screen=train.sha(coverage.OUT/"protocol.json"),coverage_evidence=train.sha(coverage.OUT/"results.json"),
        decision="On the first ordinary first-visit menu T5..10 where the warm whole policy proposes a genuine paid upgrade with an individually affordable positive-price normal minion, compare paying with the frozen trader's highest-scoring affordable normal minion. Otherwise, a genuinely proposed T10 minion purchase can qualify when paying would make it unaffordable. Apply the first reached case chronologically. After the single choice both arms can immediately pay/buy again. A funded fee-origin node can be an order contrast if both spends fit. Store this flag and include it in both timing models; interpret all funding contrasts in their corresponding scope. Exact eligibility is the rule locked before the outcome-blind support scan. Training forced charges always separate from free-running behavior.",
        change="The two initial engineering fixtures had zero originally paid offers. On 512 archived inputs per seed, original natural charge counts were 2 and 6; the prospectively specified alternative reached 38 and 287, and also reached 146 and 132 genuine purchases. No timing model, continuation optimizer, fresh endpoint or score was used in that choice. Practice arms, endpoint weights, roots, costs, original five success contrasts/protection and reversal count thresholds retained.",
        gate_fit="One independent ridge per seed and frozen continuer, learn U(pay)-U(buy). Include predecision fields and printed purchase IDs with >=16 train occurrences; normalize training only with floor .1 and ridge .08*n, intercept penalty 1. Choose pay for estimate >.10, buy if below -.10, and the original warm choice otherwise. All timing models lock before held roots."))


def verify_fixture(play):
    def checked(field,cat,actors,warm,learner,s,key,route,*args,**kwargs):
        result = play(field,cat,actors,warm,learner,s,key,route,*args,**kwargs)
        if route=="natural" and kwargs.get("evidence") and key in market.KEYS[:2]:
            doc = train.mix.read(coverage.OUT/str(s)/f"block-{market.KEYS.index(key):03}.json")
            for g,origin,expect in zip(result[0],doc["roots"],doc["matches"]["alternative"],strict=True):
                n = g["node"]
                actual = [n["original"]==fork.L.A_UPGRADE,n["turn"],n["exclusive"]] if n else None
                if origin!=g["native_seed"] or actual!=expect:
                    raise ValueError("New live controller failed to realize the locked public eligibility rule")
        return result
    return checked


def run(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    register()
    if mode=="register":
        return
    with patch.multiple(train,OUT=OUT,RUN=RUN),patch.object(fork,"Controller",Funding),patch.object(assessment,"OUT",OUT/"assessment"):
        if mode=="assess":
            assessment.run()
        elif mode=="engineering":
            with patch.object(fork,"play",verify_fixture(fork.play)):
                train.run(mode)
            if all(train.mix.read(OUT/str(s)/"engineering.json")["qualifies"] for s in train.TRAIN):
                train.store.freeze(OUT/"ready.json",dict(protocol=train.sha(OUT/"protocol.json"),
                    fixtures={str(s):train.sha(OUT/str(s)/"engineering.json") for s in train.TRAIN}))
        else:
            ready = train.mix.read(OUT/"ready.json")
            if ready["protocol"]!=train.sha(OUT/"protocol.json"):
                raise ValueError("Training engineering belongs to another protocol")
            train.run(mode)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","train","assess"))
    mode = cli.parse_args().mode
    market.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with train.mix.research.run_lock(OUT),train.base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        run(mode)
