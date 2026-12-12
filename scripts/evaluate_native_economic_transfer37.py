"""Transfer a fixed learned economic policy into a fully native position policy using separate encoders."""
import argparse
from pathlib import Path

import train_native_order37 as order
import evaluate_native_order37 as terminal
import evaluate_sequential_payment37 as pay

base,study,c,mix,r,store,np,torch=order.base,order.study,order.c,order.mix,order.r,order.store,order.np,order.torch
OUT=order.OUT.parent/"native-economic-transfer-v1"
ROLES=("whole64","earlier384","ordinary768")
KEYS=tuple(831735037+64*i for i in range(8))


class Transfer(order.OrderedPolicy):
    def __init__(self,actor,position):
        super().__init__(actor,"whole")
        # The position decoder stays with the exact encoder in which it was learned.
        self.position=position

    def slot_scores(self,f,ids):
        return self.position.slot_scores(f,ids)


def protocol():
    result=study.OUT/"runs/ordinary/dev-0768/results.json"
    if mix.read(result)["qualifies"]:
        raise ValueError("Unexpected prior gate outcome")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),prior=r.train.sha(result),
        order=r.train.sha(order.OUT/"protocol.json"),native=study.repair.NEW,
        composition={s:dict(formation=mix.read(order.receipt(s,"whole",64))["checkpoint"],
            early=study.control.state_at(s,384),late=mix.read(study.receipt("ordinary",s,768))["checkpoint"]) for s in order.KEYS},
        normal_keys=KEYS,roles=ROLES,
        question="Ordinary768 under historical training filters had 2/3 firsts but only limited improvement "
        "over its own initializer; using a regular compact actor unrestricted previously caused move loops. "
        "The independent whole64 position function is learned on the corrected full-native support. Does "
        "the ordinary768 ECONOMIC policy transfer its decisions into a deployable fully native system, when "
        "early and late economic backbones both receive exactly the same stable position function? This "
        "differs from starting whole-board training at compact384. Copying its final slot matrix alone would "
        "assume hidden encoders stayed aligned; run the entire original public position encoder each time.",
        contract="All roles keep every native legal action including all rearrangements. The shared whole64 "
        "position function and public architecture supply move scores, each economic backbone scores all "
        "nonmove actions. Same group support/mixture, fully greedy and no trainer ceilings. Fixture reconstructs "
        "whole64 from its own economic and position components and compares both actual action histories and "
        "ranks. Economic and formation components both use the current legal public state, no training/online "
        "replanning or private inputs. No source change. Report complete paid/free and same-entity fielding.",
        screen="256 new normal native openings, shared across seeds and roles. Independent root-paired bootstrap "
        "for this 185-source library. Fixed economic768 must improve raw mean vs both earlier384 and intact "
        "whole64 in EACH seed, gain against whole64 >=.10 pooled with 95% lower >0, >=1 first, >=32 naturally "
        "paid origins and >=8 paid/higher-tier purchase/fielded per seed, <=10% native cap closes with 3+ gold "
        "per seed. No choosing among weights after looking. Success permits subsequent matched fine-tuning, "
        "not formal validation or deployment. Failure stops this transfer recipe."))


def models(cat,s):
    position=order.restore(cat,s,"whole",64)[0].eval()
    earlier=base.restore(cat,s,384)[0].eval()
    later=study.restore(cat,"ordinary",s,768)[0].eval()
    return dict(whole64=position,earlier384=Transfer(earlier,position).eval(),ordinary768=Transfer(later,position).eval())


def run():
    if (OUT/"results.json").exists():
        return
    field,cat,_,_=study.inputs()
    runs={}
    absolute,paired,gates={}, {}, {}
    diffs=[]
    for s in order.KEYS:
        actors=models(cat,s)
        check=OUT/str(s)/"engineering.json"
        if not check.exists():
            orig=actors["whole64"]
            identity=Transfer(orig.actor,orig).eval()
            key=KEYS[0]-512
            a=base.play(study.engine,field,orig,key,8,False,s)[0]
            b=base.play(study.engine,field,identity,key,8,False,s)[0]
            if a!=b:
                raise ValueError("Position and economic components failed to reproduce their exact original operator")
            store.freeze(check,dict(key=key,origins=8,decisions=sum(len(g["actions"]) for g in a),
                future_sources_and_terminals_identical=True))
        for role in ROLES:
            blocks=runs[s,role]=[]
            for k in KEYS:
                if base.paused():
                    return
                path=OUT/str(s)/role/f"{k}.json.gz"
                if not path.exists():
                    with pay.track_deployments(cat) as units, terminal.count_native_caps() as caps:
                        rows,cost,_=base.play(study.engine,field,actors[role],k,32,False,s)
                    for g,u,v in zip(rows,units,caps,strict=True):
                        g.update(acquisitions=list(u.values()),cap_closes=v)
                    c.gzip_write(path,dict(rows=rows,cost=cost))
                blocks.append(c.read_gz(path)["rows"])
            rows=sum(blocks,[])
            if len({g["native_seed"] for g in rows})!=256:
                raise ValueError("Incomplete normal games")
            absolute[f"{s}-{role}"]=dict(terminal.summarize(blocks),higher_tier_fielded=sum(
                any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1 for e in g["acquisitions"]) for g in rows))
        late=absolute[f"{s}-ordinary768"]
        ok=late["first"]>=1 and late["paid_games"]>=32 and late["higher_tier_fielded"]>=8 and late["funded_cap_games"]<=25
        for other in ROLES[:2]:
            delta=r.compare.compare(runs[s,"ordinary768"],runs[s,other],False)
            p=paired[f"{s}-vs-{other}"]=r.compare.interval(delta)
            ok &= p["estimate"][0]>0
            if other=="whole64":
                diffs.append(delta)
        gates[str(s)]=bool(ok)
    base.source_parity(runs)
    equal=r.compare.interval(np.mean(diffs,axis=0))
    gates["joint"]=bool(equal["estimate"][0]>=.10 and equal["interval"][0][0]>0)
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,gates=gates,
        qualifies=all(gates.values()),sealed_exposures=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    protocol()
    if mode=="run":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
