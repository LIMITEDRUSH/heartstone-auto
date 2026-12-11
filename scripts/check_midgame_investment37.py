"""Fresh normal-start comparison of the learned T5–7 investment margin with the common donor."""
import argparse
from pathlib import Path

import evaluate_operating_donor37 as paired
import train_economic_stages37 as study

mix,c,np,stage=study.mix,study.c,study.np,study.stage
OUT=mix.research.OUT/"midgame-investment-v1"
KEYS=tuple(886_400_000+i*64 for i in range(12))


class Timing:
    def __init__(self,expert,count,enabled):
        self.rule=stage.Policy(expert,{},count)
        self.enabled=enabled
        self.decisions=[[] for _ in range(count)]

    def __call__(self,f,ids,logits,lanes):
        turn=np.rint(20*f[:,0]).astype(int)
        active=np.searchsorted(stage.STARTS,turn,side="right")-1
        self.rule.stage[lanes]=active
        self.rule.mode[lanes]=(active==1)&self.enabled
        out=self.rule(f,ids,logits,lanes)
        u=stage.L.A_UPGRADE
        for j in np.flatnonzero((active==1)&np.isfinite(out[:,u])&(f[:,11]>0)):
            a=int(out[j].argmax())
            self.decisions[lanes[j]].append(dict(turn=int(turn[j]),tier=round(6*float(f[j,10])),
                gold=round(10*float(f[j,7])),price=round(10*float(f[j,11])),actual=a))
        return out


def verify_tapes(rows,control):
    tally=dict(identical=0,first_differ_paid_by_candidate=0,first_differ_paid_by_donor=0,
               same_rank=0,better=0,worse=0)
    for r,d in zip(rows,control,strict=True):
        if r["native_seed"]!=d["native_seed"]:
            raise ValueError("Native opening differs")
        if r["actions"]==d["actions"]:
            if r["placement"]!=d["placement"] or r["sources"]!=d["sources"]:
                raise ValueError("Identical exact action tape has a different outcome")
            tally["identical"]+=1
        else:
            j=next((i for i,(a,b) in enumerate(zip(r["actions"],d["actions"])) if a!=b),None)
            if j is None:
                raise ValueError("One complete action tape is a strict prefix of another")
            ups=[v for arm in (r,d) for v in arm["upgrades"] if v["decision"]==j]
            if len(ups)!=1 or not 5<=ups[0]["turn"]<=7 or ups[0]["price"]<=0:
                raise ValueError("First real difference is not a paid decision in the registered window")
            tally["first_differ_paid_by_candidate" if r["actions"][j]==stage.L.A_UPGRADE else "first_differ_paid_by_donor"]+=1
        gain=d["placement"]-r["placement"]
        tally["better" if gain>0 else "worse" if gain<0 else "same_rank"]+=1
    return tally


def main(register=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        h=mix.read(study.donor.HEAD)
        evidence={s:study.OUT/str(s)/"fit-060.json" for s in parents}
        discovery={}
        for s,p in evidence.items():
            held=mix.read(p)["held"]["1"]
            m=held["mean_ranks"]
            discovery[s]=dict(original_held_roots=held["held_roots"],timing_gain_donor_ops=m[0]-m[1],
                              timing_gain_economic_ops=m[2]-m[3])
        if min(v[k] for v in discovery.values() for k in ("timing_gain_donor_ops","timing_gain_economic_ops"))<=0:
            raise ValueError("Registered discovery signal absent")
        study.store.freeze(OUT/"protocol.json",dict(driver=study.train.sha(Path(__file__)),
            scorer=study.train.sha(Path(stage.__file__)),rollout=study.train.sha(Path(mix.games.__file__)),
            full_training=study.train.sha(study.OUT/"protocol.json"),discovery=discovery,
            exposed_held_blocks={s:study.train.sha(p) for s,p in evidence.items()},
            price_model={s:study.train.sha(study.opening.OUT/str(s)/"gen-008.json") for s in parents},
            timing=study.train.sha(study.opening.OUT/"training-source-timing.json"),composition=study.train.sha(study.donor.ANCHOR),
            common_backbone=h,original_parents={s:w for s,(_,w) in parents.items()},
            keys=KEYS,normal_starts=384,bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],
            hypothesis="Exploratory stage-60 held summaries suggested positive T5..7 investment effects with both operating policies in both seeds, whereas selecting at all four stage boundaries failed. Test once on new complete normal train-library openings whether using ONLY the previously fitted seed-specific economic margin for legal positive-price upgrades on turns 5..7 improves actual rank over the unchanged common donor. Every non-upgrade score uses the donor, no required upgrade or target rate. Outside T5..7 and for free upgrades use the donor. Earlier discovery used mixed prefixes and later learned stage choices; new cold treatment is intentionally narrow.",
            analysis="Five policies share each of 384 native openings and indexed source streams: both historical parents, one shared operating donor, two seed-specific economic timing models. Primary paired donor rank minus candidate rank; average by opening then equal seeds and resample independent simulated openings jointly. Count first paid differences, including donor pays where candidate waits. Keep identical games. Supplementary both-parent and first/top4/eighth comparisons. Development, conditional on the fixed 185-source library, no holdout.",
            advance="For 40-source development require spontaneous paid decisions and genuine timing differences in both seeds, positive donor gain in each, at least .10 equal-seed gain over donor with lower fixed-library interval >0, plus positive gain in each over own 6M parent. No alternative turn window will be selected from these results. Formal quality thresholds remain separate."))
        if register:
            return
        study.donor.torch.set_num_threads(1)
        study.donor.torch.cuda.set_per_process_memory_fraction(.18)
        records={}
        for label,s in [("parent",s) for s in parents]+[("donor",19001)]+[("candidate",s) for s in parents]:
            weight,sha=parents[s] if label=="parent" else (Path(h["path"]),h["sha256"])
            study.train.old.expect_sha(Path(weight),sha)
            net=c.load_policy(weight,"cuda")
            expert=study.expert(catalog,s) if label!="parent" else None
            name=f"{label}-{s}"
            records[name]=blocks=[]
            for key in KEYS:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                dest=OUT/name/f"{key}.json.gz"
                if not dest.exists():
                    policy=Timing(expert,32,label=="candidate") if expert else None
                    _,_,rows=mix.games.rollout(engine,field[0],net,key,32,policy,trace=True,source_order=field[1])
                    if policy:
                        for r,e in zip(rows,policy.decisions,strict=True):
                            r["midgame_paid_decisions"]=e
                    c.gzip_write(dest,rows)
                blocks.append(c.read_gz(dest))
            print(name,"complete normal openings",sum(map(len,blocks)),flush=True)
        absolute={k:mix.dev.score(sum(v,[])) for k,v in records.items()}
        results={};changed={};diffs=[]
        for s in parents:
            a=records[f"candidate-{s}"]
            changed[s]=verify_tapes(sum(a,[]),sum(records["donor-19001"],[]))
            results[s]={k:paired.interval(paired.compare(a,records[k],False))
                        for k in ("donor-19001",*[f"parent-{j}" for j in parents])}
            diffs.append(paired.compare(a,records["donor-19001"],False))
        equal=paired.interval(np.mean(diffs,axis=0))
        passed=all(results[s]["donor-19001"]["estimate"][0]>0 and results[s][f"parent-{s}"]["estimate"][0]>0
                   and changed[s]["identical"]<384 and absolute[f"candidate-{s}"]["paid_games"]>0 for s in parents)
        study.store.freeze(OUT/"results.json",dict(absolute=absolute,paired=results,equal_seed_vs_donor=equal,
            whole_game_tapes=changed,columns=["rank_gain","first","top4","eighth"],
            eligible_for_40=bool(passed and equal["estimate"][0]>=.10 and equal["interval"][0][0]>0)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
