"""Check the stand-alone three-recorded-rival course on fresh native training tables."""
import argparse
from pathlib import Path
import check_recorded_rank_contrast37 as contrast

c,r,mix=contrast.c,contrast.r,contrast.mix
tables=contrast.source.tables
OUT=mix.research.OUT/"three-rival-course-v1"
KEYS={19001:674_601_000,29003:676_601_000}


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        r.store.freeze(OUT/"qualification-protocol.json",dict(driver=r.train.sha(Path(__file__)),
            collector=r.train.sha(Path(tables.__file__)),native=engine.build_info()["source_hash"],
            bank=ref["replay_banks"]["warmstart"],support_discovery=r.train.sha(contrast.OUT/"contrast.json"),
            earlier_closed=r.train.sha(contrast.source.OUT/"coverage.json"),actor=r.train.sha(r.OUT/"protocol.json"),keys=KEYS,
            hypothesis="The previous combined one/three-recorded curriculum failed: one recorded gave only 5 informative halls for seed 19001. In a separate descriptive read, the three-recorded roster yielded 33/28 informative halls out of 48. Test this narrower source of native training feedback on new tables before learning. The target is the fraction of real recorded rivals each learner outranks, not first places over weak autonomous peers.",
            design="Six new blocks of eight independent full source-linked tables per seed. Exactly three unscaled recorded rivals and five copies of that seed's economic policy acting from their own public observation at its ordinary training temperature. Raw full native order of all eight seats. Never use the old one-rival mix. Require >=12/48 lobbies with differing recorded-rival scores between the five controlled seats and >=12/48 with at least one naturally paid, tier>=3 learner outranking a recorded seat in each seed; verify both recorded wins and losses. Training and final confirmation have separate native streams.",
            conditional_training="If coverage replicates, train two matched curricula with half effective PPO decisions from ordinary seven-recorded openings, half from three-recorded mixed tables. Both start at their actual economic Gen24. RANK keeps original placement utility throughout. RIVAL at three-recorded tables alone mixes the normalized original terminal reward equally with 2*fraction_of_recorded_outranked-1. Same observation, original rank and full normal evaluation. At least two training seeds, regularization, optimizer, sampling temperature and true 100k decision budget matched for both objectives. Do not extend a formula simply for improving its own training payoff."))
        if register:
            return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.19)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        results={};seen=set()
        for s in KEYS:
            net=r.build(catalog,raw,s,fixed).eval()
            groups=[]
            for i in range(6):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                path=OUT/str(s)/f"coverage-{i:02d}.json.gz"
                if not path.exists():
                    key=KEYS[s]+100*i
                    r.train.old.stage1.set_seed(key)
                    _,rec=tables.collect(net,r.base.config(s),field,key,3)
                    c.gzip_write(path,rec)
                groups.append(c.read_gz(path))
            count=paid=wins=duels=0
            for g in groups:
                fixed_seats=g["recorded_positions"]
                if len(fixed_seats)!=3:
                    raise ValueError("Changed cohort opponent composition")
                for lane,h in enumerate(g["halls"]):
                    native=h["native"]
                    if native in seen:
                        raise ValueError("Duplicated qualification opening")
                    seen.add(native)
                    q=contrast.score_order(h["finish_order"],fixed_seats)
                    players={x["seat"]:x for x in g["learners"] if x["lane"]==lane}
                    if len(q)!=5 or set(q)!=set(players):
                        raise ValueError("Missing measured learner")
                    count+=len(set(q.values()))>1
                    paid+=any(v>0 and players[k]["paid"] and players[k]["high"] for k,v in q.items())
                    wins+=round(sum(q.values())*3);duels+=len(q)*3
            results[s]=dict(distinguishable=count,paid_high_and_outranked=paid,learner_over_recorded=wins,comparisons=duels)
        ok=all(x["distinguishable"]>=12 and x["paid_high_and_outranked"]>=12 and 0<x["learner_over_recorded"]<x["comparisons"] for x in results.values())
        r.store.freeze(OUT/"qualification.json",dict(by_seed=results,halls=len(seen),eligible=bool(ok)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
