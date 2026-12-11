"""Evaluate locked hindsight-conditioned actors on new, ordinary training-library starts."""
import argparse
from pathlib import Path

import train_goal_recruit37 as fit

data,r,c,np,torch,mix=fit.data,fit.r,fit.c,fit.np,fit.torch,fit.mix
OUT=data.OUT/"normal"
KEYS=tuple(333_739_000+64*i for i in range(8))


class Policy:
    def __init__(self,expert,condition,network,n):
        self.expert=expert;self.condition=condition;self.net=network
        self.eligible=np.zeros(n,int);self.changed=np.zeros(n,int)

    @torch.inference_mode()
    def __call__(self,f,ids,logits,lanes):
        base=self.expert(f,ids,logits,lanes)/.5
        t=np.rint(f[:,0]*20).astype(int)
        use=np.flatnonzero((t>=data.TURNS.start)&(t<data.TURNS.stop)&(np.isfinite(base).sum(1)>1))
        if len(use):
            ff,ii=data.public(f[use],ids[use])
            goal=torch.tensor(self.condition,device="cuda",dtype=torch.float32).expand(len(use),-1)
            before=base[use].argmax(1)
            base[use]=self.net(torch.from_numpy(ff).cuda(),torch.from_numpy(ii).cuda(),
                               torch.from_numpy(base[use]).cuda(),goal).cpu().numpy()
            self.eligible[lanes[use]]+=1;self.changed[lanes[use]]+=base[use].argmax(1)!=before
        return base


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD);experts=data.controls.experts(catalog,raw)
        r.store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),train=r.train.sha(data.OUT/"training-protocol.json"),
            keys=KEYS,native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],parents={s:h for s,(_,h) in parents.items()},
            analysis="All eight endpoints, 256 paired ordinary new simulated halls per role, seven recorded rivals. For active real and shuffled heads request (+1,+1) on the learned supported turns 4–14 and every eligible legal choice, use economic argmax elsewhere. Neutral commands exactly reproduce original economic policy by construction, validate again on full game action paths. Fixed-library intervals resample independent paired native halls. New native openings do not imply new source players."))
        if register:return
        if not (data.OUT/"trained.json").exists():raise ValueError("Final weights not ready")
        locked=mix.read(data.OUT/"trained.json");r.store.freeze(OUT/"locked.json",locked)
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda");runs={}
        for role in ("economic","parent","shuffled","real"):
            for s in parents:
                name=f"{role}-{s}";runs[name]=[];model=fixed;sub=None
                if role=="parent":
                    p,h=parents[s];r.train.old.expect_sha(Path(p),h);model=c.load_policy(p,"cuda")
                if role in fit.ROLES:
                    rec=locked[f"{s}-{role}"];path=Path(rec["path"]);r.train.old.expect_sha(path,rec["sha256"])
                    sub=fit.GoalActor(catalog).cuda().eval()
                    sub.load_state_dict(torch.load(path,map_location="cuda",weights_only=True)["actor"])
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    file=OUT/name/f"{key}.json.gz"
                    if not file.exists():
                        scoring=None if role=="parent" else experts[s] if role=="economic" else Policy(experts[s],(1,1),sub,32)
                        *_,rows=mix.games.rollout(engine,field[0],model,key,32,scoring,trace=True,source_order=field[1])
                        if isinstance(scoring,Policy):
                            for i,row in enumerate(rows):row.update(exposures=int(scoring.eligible[i]),rewrites=int(scoring.changed[i]))
                        c.gzip_write(file,rows)
                    runs[name].append(c.read_gz(file))
                if role=="real":
                    parity=OUT/name/"neutral-parity.json"
                    if not parity.exists():
                        *_,rows=mix.games.rollout(engine,field[0],fixed,KEYS[0],32,Policy(experts[s],(0,0),sub,32),trace=True,source_order=field[1])
                        if any(a!=b for a,b in zip(rows,runs[f"economic-{s}"][0],strict=True)):raise ValueError("Neutral execution changed a real native action, source or result")
                        r.store.freeze(parity,dict(complete_halls=32))
                print(name,"256 full normal halls",flush=True)
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
        paired={};rewrites={};passed=[]
        for s in parents:
            real=f"real-{s}";paired[s]={other:r.compare.interval(r.compare.compare(runs[real],runs[other],False))
                for other in ("parent-19001","parent-29003",f"economic-{s}",f"shuffled-{s}")}
            rows=sum(runs[real],[])
            rewrites[s]=dict(qualifying=sum(x["exposures"] for x in rows),different=sum(x["rewrites"] for x in rows),
                lobbies=sum(x["rewrites"]>0 for x in rows))
            passed.append(rewrites[s]["lobbies"]>0 and absolute[real]["paid_then_buy_and_play_or_magnetize"]>0 and
                all(paired[s][f"{k}-{s}"]["estimate"][0]>0 for k in ("parent","economic","shuffled")))
        own=[paired[s][f"parent-{s}"]["estimate"][0] for s in parents]
        r.store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,rewrites=rewrites,
            eligible_for_40=bool(all(passed) and np.mean(own)>=.10),
            columns=["rank_gain","first_delta","top4_delta","eighth_delta"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
