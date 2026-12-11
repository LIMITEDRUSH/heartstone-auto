"""Measure whether a second independent recruit trajectory can absorb normal-lobby return variance."""
import argparse
from pathlib import Path

import collect_goal_recruit37 as d

r,np,c,mix,store=d.r,d.np,d.c,d.mix,d.store
OUT=mix.research.OUT/"matched-return-ppo-v1"
BLOCKS=[i for i in range(d.BLOCKS) if i%4!=3][:16]


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=OUT/"variance-protocol.json"
    store.freeze(protocol,dict(code=r.train.sha(Path(__file__)),parent=d.r.train.sha(d.OUT/"data-protocol.json"),
        blocks=BLOCKS,criterion="Only proceed to matched-return on-policy optimization if using the independently sampled sibling from the same ordinary lobby in place of a sibling from a different lobby reduces terminal residual mean square by at least 5% for both training seeds, and no seed has fewer than 25% non-tied paired outcomes. This is a signal-to-noise engineering screen, not a policy performance test.",
        analysis="First 16 eligible fitting blocks per training seed, 32 independent ordinary halls and two independent actions streams per hall. Use normalized first-premium terminal utility and compare mean squared differences across siblings to all cross-lobby pairs within same block, thereby holding field constant. Compute a block-clustered interval for descriptive uncertainty. No held action-prediction blocks, dev, or sealed sources."))
    if register:return
    if not all((d.OUT/str(s)/f"block-{i:03d}.json").exists() for s in d.SEEDS for i in BLOCKS):return
    out={}
    for s in d.SEEDS:
        samples=[]
        for i in BLOCKS:
            path=d.OUT/str(s)/f"block-{i:03d}.json.gz";receipt=mix.read(path.with_suffix(""))
            r.train.old.expect_sha(path,receipt["tapes_sha256"])
            a,b=c.read_gz(path)["games"]
            if len(a)!=d.N or [x["native_seed"] for x in a]!=[x["native_seed"] for x in b]:
                raise ValueError("Mismatched conditioning openings")
            x,y=[np.array([r.base.REWARD[z["placement"]-1]/1.60 for z in col]) for col in (a,b)]
            err=(x[:,None]-y[None,:])**2
            samples.append([np.diag(err).mean(),err[~np.eye(len(x),dtype=bool)].mean(),(x!=y).mean()])
        k=np.array(samples);match,other,non=k.mean(0)
        boot=k[np.random.default_rng(s).integers(len(k),size=(10000,len(k)))].mean(1)
        out[s]=dict(roots=len(k)*d.N,matched_mse=match,other_hall_mse=other,reduction=1-match/other,
            block_interval=np.quantile(1-boot[:,0]/boot[:,1],[.025,.975]).tolist(),nontie=non,samples=samples)
    eligible=all(v["reduction"]>=.05 and v["nontie"]>=.25 for v in out.values())
    store.freeze(OUT/"qualification.json",dict(by_seed=out,eligible=eligible))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
