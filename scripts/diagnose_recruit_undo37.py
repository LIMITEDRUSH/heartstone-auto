"""Test whether avoiding immediate recruit reversals buys any real normal-start placement."""
from pathlib import Path
import numpy as np

import train_recruit_field_mix37 as mix

dev,c,L,store=mix.dev,mix.c,mix.games.L,mix.store
OUT=mix.research.OUT/"undo-diagnostic-v1"


class UndoCost:
    def __init__(self,n=32):
        self.turn=np.full(n,-1)
        self.previous=np.full(n,-1)
        self.attempts=np.zeros(n,int)
        self.changed=np.zeros(n,int)
        self.used=np.zeros(n,int)
        self.end_at=np.zeros(n,int)

    def __call__(self,f,cards,scores,lanes):
        turns=np.rint(20*f[:,0]).astype(int)
        last=np.where(self.turn[lanes]==turns,self.previous[lanes],-1)
        reverse=np.full(len(f),-1)
        freeze=last==L.A_FREEZE
        reverse[freeze]=L.A_FREEZE
        move=last>L.A_MOVE
        src,dst=np.divmod(last[move]-L.A_MOVE,L.N_BOARD)
        reverse[move]=L.A_MOVE+dst*L.N_BOARD+src
        idx=np.flatnonzero(reverse>=0)
        out=scores.copy()
        out[idx,reverse[idx]]-=4.
        a=out.argmax(1)
        before=scores.argmax(1)
        self.attempts[lanes]+=before==reverse
        self.changed[lanes]+=a!=before
        self.used[lanes]+=a==reverse
        self.end_at[lanes]+=(a!=before)&(a==L.A_END)
        self.previous[lanes]=a
        self.turn[lanes]=turns
        return out


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,_,_,ref=mix.train.field.inputs()
        heads={s:mix.read(dev.OUT.parent/f"weight-{s}-50000.json") for s in mix.SEEDS}
        store.freeze(OUT/"protocol.json",dict(weights=heads,code=mix.train.sha(Path(__file__)),rollout=mix.train.sha(Path(mix.games.__file__)),
              native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],seeds=mix.DEV_BLOCKS,
              decision="fixed paired development test; the same 50k greedy backbones with a -4 score on undoing the immediately preceding move or repeating the freeze button in the same turn. No other action or mask changes.",
              comparisons="192 same cold starts each, against existing unmodified 50k controls and both original parents; if both improve against 50k and mean >= .10 consider learning this history; never a promotion/confirmation",
              exposure="previously used development lobbies from 185 training sources; source sampling and native rules fixed"))
        mix.torch.set_num_threads(1)
        mix.torch.cuda.set_per_process_memory_fraction(.18)
        for s,head in heads.items():
            folder=OUT/str(s)
            if (folder/"metrics.json").exists():
                continue
            mix.train.old.expect_sha(Path(head["path"]),head["sha256"])
            model=c.load_policy(head["path"],"cuda")
            rows=[]
            for key in mix.DEV_BLOCKS:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                dest=folder/f"{key}.json.gz"
                if not dest.exists():
                    rule=UndoCost()
                    _,_,games=mix.games.rollout(engine,bank,model,key,32,rule,trace=True)
                    for i,r in enumerate(games):
                        r["undo"]=dict(greedy_attempt=int(rule.attempts[i]),changed=int(rule.changed[i]),
                                       executed=int(rule.used[i]),to_end=int(rule.end_at[i]))
                    c.gzip_write(dest,games)
                rows.extend(c.read_gz(dest))
            stats=dev.score(rows)
            stats["interventions"]={k:sum(r["undo"][k] for r in rows) for k in rows[0]["undo"]}
            stats["comparisons"]={}
            for tag in [f"initial-{s}",*[f"parent-{j}" for j in mix.SEEDS]]:
                controls=sum((c.read_gz(mix.OUT/"dev"/tag/f"{k}.json.gz") for k in mix.DEV_BLOCKS),[])
                if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in controls]:
                    raise ValueError("Wrong cold start pairing")
                diff=np.array([b["placement"]-a["placement"] for a,b in zip(rows,controls,strict=True)])
                same=np.array([a["actions"]==b["actions"] for a,b in zip(rows,controls,strict=True)])
                if tag.startswith("initial"):
                    if any(same[i]!=(r["undo"]["changed"]==0) for i,r in enumerate(rows)) or np.any(diff[same]!=0):
                        raise ValueError("Recorded intervention differs from actual action prefix")
                ci=np.quantile(np.random.default_rng(12610001).choice(diff,(10000,len(rows))).mean(1),[.025,.975])
                stats["comparisons"][tag]=dict(mean_gain=diff.mean(),fixed_bank_95=ci.tolist(),identical=int(same.sum()))
            store.freeze(folder/"metrics.json",stats)
            print(s,stats["rank"],stats["comparisons"],flush=True)
        store.freeze(OUT/"completed.json",dict(seeds=list(heads),terminals=2*32*len(mix.DEV_BLOCKS)))


if __name__=="__main__":
    run()
