"""Cross the investment and other-action components of frozen policies on the ordinary validation field."""
from pathlib import Path

import evaluate_operating_validation37 as val

dev,c,np,torch,store,games = val.dev,val.c,val.np,val.torch,val.store,val.games
OUT=val.OUT/"grouped-50000-components"
BASE=val.OUT/"grouped-50000"


class ExistingSupport:
    def apply(self,features,mask,slots):
        return mask


def hybrid(other):
    def choose(f,cards,gate,lanes):
        mask=np.isfinite(gate)
        obs=dict(features=f,cards=cards,action_mask=mask)
        _,scores=c.policy_scores(other,obs,np.arange(len(gate)),ExistingSupport())
        upgrade=games.L.A_UPGRADE
        select=gate.argmax(1)==upgrade
        # Preserve the native/effective support. Switch only the binary upgrade decision.
        has=mask[:,upgrade]
        scores[select,upgrade]=scores.max(axis=1)[select]+1.
        low=np.where(mask,scores,np.inf).min(axis=1)
        scores[has & ~select,upgrade]=low[has & ~select]-1.
        if not np.array_equal(scores.argmax(1)==upgrade,select):
            raise ValueError("Investment gate changed")
        return scores
    return choose


def summarize(all_rows):
    result={}
    paired=[]
    for s,arms in all_rows.items():
        order=["parent","gate_only","ops_only","candidate"]
        ranks={k:np.array([r["placement"] for r in arms[k]],float) for k in order}
        p,g,e,b=[ranks[k] for k in order]
        units=np.stack([p-g,e-b,p-e,g-b,(e-b)-(p-g),p-b],axis=1)
        paired.append(units)
        rng=np.random.default_rng(1492800000)
        draws=units[rng.integers(0,len(units),(10000,len(units)))].mean(axis=1)
        result[s]=dict(absolute={k:dev.score(arms[k]) for k in order},estimate=units.mean(axis=0).tolist(),
                       fixed_bank_paired_95=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    units=np.mean(paired,axis=0)
    draws=units[np.random.default_rng(1492800000).integers(0,len(units),(10000,len(units)))].mean(axis=1)
    result["equal_seeds"]=dict(estimate=units.mean(axis=0).tolist(),
                             fixed_bank_paired_95=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    return result


def main():
    if not (BASE/"results.json").exists():
        raise ValueError("Reference validation assessment incomplete")
    OUT.mkdir(parents=True,exist_ok=True)
    with dev.research.run_lock(OUT):
        engine,_,_,parents,ref=dev.research.train.field.inputs()
        bank,source_rows,_=val.validation_field(engine,ref)
        sources={t:[r["game"] for _,r in rows] for t,rows in source_rows.items()}
        weights={s:val.candidate("grouped",50000,s)[2] for s in val.SEEDS}
        store.freeze(OUT/"protocol.json",dict(original=dev.research.train.sha(BASE/"protocol.json"),script=dev.research.train.sha(Path(__file__)),
            rollout=dev.research.train.sha(Path(games.__file__)),parents={s:h for s,(_,h) in parents.items()},candidates=weights,
            source="same ordinary 40-source validation field, same 256 already-exposed starts; development attribution only",
            decision="gate's greedy choice determines upgrade (whether free or paid); otherwise other policy's highest effective legal non-upgrade action at every decision",
            arms=["parent","candidate","gate_only=new gate, parent other actions","ops_only=parent gate, new other actions"],
            columns=["gate_gain_with_old_ops","gate_gain_with_new_ops","ops_gain_with_old_gate","ops_gain_with_new_gate",
                     "interaction","total_candidate_gain"],interval="fixed field, paired lobby percentile; never a new independent screening test"))
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.25)
        all_rows={}
        for s in val.SEEDS:
            p=parents[s][0]
            w=weights[s]
            dev.research.train.old.expect_sha(Path(w["path"]),w["sha256"])
            parent,new=c.load_policy(p,"cuda"),c.load_policy(w["path"],"cuda")
            policy={"gate_only":(new,parent),"ops_only":(parent,new)}
            records={arm:[] for arm in ("parent","candidate",*policy)}
            for i in range(8):
                start=val.START+i*64
                filename=f"block-{i:02d}.json.gz"
                anchors={"parent":c.read_gz(val.OUT/"controls"/f"parent-{s}"/filename),
                         "candidate":c.read_gz(BASE/f"candidate-{s}"/filename)}
                for k,rows in anchors.items():
                    records[k].extend(rows)
                if i==0 and not (OUT/str(s)/"parity.json").exists():
                    _,_,repro=games.rollout(engine,bank,new,start,32,hybrid(new),trace=True,source_order=sources)
                    if any(r!=b for r,b in zip(repro,anchors["candidate"],strict=True)):
                        raise ValueError("Self-composed candidate changed an action, public trace or opponent draw")
                    store.freeze(OUT/str(s)/"parity.json",dict(matched_games=len(repro),block=start))
                for k,(gate,ops) in policy.items():
                    if val.es.PAUSE.exists():
                        return
                    path=OUT/str(s)/k/filename
                    if not path.exists():
                        _,_,rows=games.rollout(engine,bank,gate,start,32,hybrid(ops),trace=True,source_order=sources)
                        c.gzip_write(path,rows)
                    rows=c.read_gz(path)
                    if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in anchors["parent"]]:
                        raise ValueError("Different diagnostic roots")
                    records[k].extend(rows)
            all_rows[s]=records
            print(s,"completed crossed comparisons",flush=True)
            del parent,new
        store.save_json(OUT/"results.json",summarize(all_rows))


if __name__=="__main__":
    main()
