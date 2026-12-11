"""Qualify winning-trajectory exposure against real recorded rivals sharing an on-policy table."""
import argparse
from pathlib import Path

import mixed_table_cohort37 as tables

r,mix,c=tables.residual,tables.mix,tables.c
OUT=mix.research.OUT/"mixed-table-v1"
KEYS={19001:692_010_000,29003:696_010_000}


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        prior=mix.read(r.OUT/"protocol.json")
        r.store.freeze(OUT/"coverage-protocol.json",dict(keys=KEYS,halls_per_seed_per_count=48,recorded_counts=[1,3,7],
            native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],head=head,
            economic=prior["economic"],initial_policy=r.train.sha(r.OUT/"protocol.json"),
            code={p.name:r.train.sha(p) for p in (Path(tables.__file__),Path(__file__),Path(tables.concurrent.__file__),
                Path(tables.concurrent.peers.__file__),Path(mix.__file__),Path(r.__file__))},
            hypothesis="Pure self-play produced firsts but transferred poorly. With seven recorded rivals, reachable top-two training starts yielded winners on only two and one distinct proposed starts. Mix unscaled recorded rival seats with stochastic copies of the current paid-upgrading policy WITHIN each native table. Test whether the sampled actions include repeated genuine wins, including games where an unscaled recorded seat ranked second. Count by table; a recorded runner-up is an outcome, not a reconstruction of the final combat pairing.",
            design="Three training-only rosters from the same full-strength 185-source bank. Different native openings across conditions. Six fixed cohorts of eight independent lobbies per seed per roster. Full native rules, fresh hero and shop, no forced moves. Learners use only native public observations and original legal filters, sampling the frozen economic Gen24 initial policy at training temperature. Record every native rank; exclude all recorded-seat actions from training data. No PPO or model selection in qualification.",
            gate="Each seed needs a learning seat winning in at least eight different 1-or-3-recorded lobbies, and at least two different such wins whose actual runner-up is a recorded seat. Each seed also needs at least one learner win with three recorded seats and a paid choice in a winning trajectory. Require 288 completed eight-seat orders, zero lost trajectories or unhandled rejections. Seven-recorded field is reported separately. Passing supports a new training curriculum only. Real capability remains normal 7-recorded cold performance."))
        if register:
            return
        r.torch.set_num_threads(1)
        r.torch.cuda.set_per_process_memory_fraction(.18)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        totals={};identities=set()
        for s,start in KEYS.items():
            net=r.build(catalog,raw,s,fixed).eval()
            config=r.base.config(s)
            totals[s]={}
            for rec in (1,3,7):
                folders=[]
                for i in range(6):
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    key=start+rec*10000+i*64
                    path=OUT/str(s)/f"recorded-{rec}-{i:02d}.json.gz"
                    if not path.exists():
                        r.train.old.stage1.set_seed(key)
                        _,data=tables.collect(net,config,field,key,rec)
                        c.gzip_write(path,data)
                    folders.append(c.read_gz(path))
                halls=[h for b in folders for h in b["halls"]]
                wins=[a for b in folders for a in b["learners"] if a["rank"]==1]
                ids={g["native"] for g in halls}
                if len(ids)!=48 or identities&ids:
                    raise ValueError("Duplicated native opening")
                identities.update(ids)
                totals[s][rec]=dict(halls=len(halls),learner_wins=len(wins),
                    recorded_second_to_learner=sum(g["learner_won"] and g["recorded_second"] for g in halls),
                    winning_paid=sum(a["paid"]>0 for a in wins),winning_decisions=sum(a["steps"] for a in wins),
                    decisions=sum(a["steps"] for b in folders for a in b["learners"]),all_eight_orders=True)
                print(s,rec,totals[s][rec],flush=True)
        go=all(v[1]["learner_wins"]+v[3]["learner_wins"]>=8 and
               v[1]["recorded_second_to_learner"]+v[3]["recorded_second_to_learner"]>=2 and
               v[3]["learner_wins"]>=1 and v[1]["winning_paid"]+v[3]["winning_paid"]>0 for v in totals.values())
        r.store.freeze(OUT/"coverage.json",dict(eligible_for_training=bool(go),normal_evaluation=False,
            native_lobbies=len(identities),native_ranks=8*len(identities),by_seed=totals))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
