"""Generate independent native action trajectories from matched normal openings for goal-conditioned learning."""
import argparse
from collections import Counter
from pathlib import Path

import train_economic_residual37 as r
import train_hand_cycle37 as controls

np,c,mix,store=r.np,r.c,r.mix,r.store
L=r.base.donor.war.L
OUT=mix.research.OUT/"goal-conditioned-recruit-v1"
RUN=mix.research.RUN.parent/OUT.name
SEEDS={19001:321_739_000,29003:327_739_000}
BLOCKS,N=48,32
TURNS=range(4,15)


def public(f,ids):
    # Preserve the ordinary observation; the learned head uses own visible zones.
    # Reference scores also see the original policy's full legal observation.
    return f[:,:L.F["choice"][1]].copy(),ids[:,L.C["board"][0]:L.C["choice"][1]].astype(np.int32)


class Sample:
    def __init__(self,expert,key,n,side):
        self.expert=expert
        self.rng=[np.random.default_rng(np.random.SeedSequence([key,i,side,193])) for i in range(n)]
        self.first_board=[{} for _ in range(n)]
        self.cursor=np.zeros(n,int)
        self.buffer={k:[] for k in ("f","ids","reference","tag","act")}

    def __call__(self,f,ids,logits,lanes):
        economic=self.expert(f,ids,logits,lanes)
        # Equal behavior distribution in both siblings; only the policy draws differ.
        noisy=economic.astype(float)/.5+np.stack([self.rng[i].gumbel(size=L.N_ACTIONS) for i in lanes])
        actions=noisy.argmax(1)
        turns=np.rint(f[:,0]*20).astype(int)
        board=f[:,slice(*L.F["board"])].reshape(len(f),L.N_BOARD,L.MINION_F)
        body=np.maximum(0,np.rint(10*board[:,:,1:3].sum((1,2)))).astype(int)
        for j,lane in enumerate(lanes):
            self.first_board[lane].setdefault(int(turns[j]),int(body[j]))
        keep=np.flatnonzero((turns>=TURNS.start)&(turns<TURNS.stop)&(np.isfinite(economic).sum(1)>1))
        if len(keep):
            ff,ii=public(f[keep],ids[keep])
            ref=economic[keep].astype(np.float32)/.5
            if not np.isfinite(ref[np.arange(len(keep)),actions[keep]]).all():
                raise ValueError("Behavior selected an unavailable target")
            self.buffer["f"].append(ff)
            self.buffer["ids"].append(ii)
            self.buffer["reference"].append(ref)
            self.buffer["tag"].append(np.column_stack((lanes[keep],turns[keep],self.cursor[lanes[keep]])).astype(np.int32))
            self.buffer["act"].append(actions[keep].astype(np.int16))
        self.cursor[lanes]+=1
        return noisy


def collect(engine,field,fixed,expert,key,n,dest,receipt):
    arrays=[];games=[];powers=[]
    for side in (0,1):
        sampler=Sample(expert,key,n,side)
        *_,rows=mix.games.rollout(engine,field[0],fixed,key,n,sampler,trace=True,source_order=field[1])
        part={k:np.concatenate(v) for k,v in sampler.buffer.items()}
        if not all(len(x["actions"])==sampler.cursor[i] and x["sources"] for i,x in enumerate(rows)):
            raise ValueError("Incomplete native episode or missing source draws")
        for (lane,turn,step),action in zip(part["tag"],part["act"],strict=True):
            if rows[lane]["actions"][step]!=action or turn not in TURNS:
                raise ValueError("Public observation and accepted action are shifted")
        arrays.append(part);games.append(rows);powers.append(sampler.first_board)
    if any(a["native_seed"]!=b["native_seed"] for a,b in zip(*games,strict=True)):
        raise ValueError("Changed initial native lobby between action-sampling siblings")
    labels=[];weights=[]
    for side,arr in enumerate(arrays):
        values=[];counts=Counter((int(i),int(t)) for i,t,_ in arr["tag"])
        for lane,t,_ in arr["tag"]:
            # Both deaths without reaching T+2 tie for the local goal. A completed
            # first can end before T+2 and ranks above a still-live board.
            def achieved(s):
                board=powers[s][lane]
                if t+2 in board:
                    return 1,board[t+2]
                return (2,0) if games[s][lane]["placement"]==1 else (0,0)
            x,y=achieved(side),achieved(1-side)
            rank=int(np.sign(games[1-side][lane]["placement"]-games[side][lane]["placement"]))
            values.append([rank,int(x>y)-int(x<y)])
            weights.append(1./counts[int(lane),int(t)])
        labels.append(values)
    out={k:np.concatenate([p[k] for p in arrays]) for k in arrays[0]}
    out.update(goal=np.asarray(np.concatenate(labels),np.int8),weight=np.asarray(weights,np.float32),
               side=np.repeat(np.arange(2,dtype=np.int8),[len(p["act"]) for p in arrays]))
    store.durable(dest,lambda f:np.savez_compressed(f,**out))
    c.gzip_write(receipt.with_suffix(".json.gz"),dict(games=games,power_at_first_owned_action=powers))
    h=r.train.sha(receipt.with_suffix(".json.gz"))
    store.freeze(receipt,dict(key=key,lobbies=n,terminals=2*n,examples=len(weights),arrays=str(dest),
        sha256=r.train.sha(dest),tapes_sha256=h,rank_comparison_non_ties=int(np.sum(out["goal"][:,0]!=0)),
        board_comparison_non_ties=int(np.sum(out["goal"][:,1]!=0))))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD)
        protocol=OUT/"data-protocol.json"
        store.freeze(protocol,dict(code=r.train.sha(Path(__file__)),native=engine.build_info()["source_hash"],
            head=head,economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in SEEDS},
            reference_rollout=r.train.sha(Path(mix.games.__file__)),bank=ref["replay_banks"]["warmstart"],
            seed_keys=SEEDS,blocks=BLOCKS,halls_per_block=N,groups=groups,
            question="Can a deployable policy learn choices associated with two different outcomes from *all* recurring meaningful decisions in fully sampled natural games? Previously hindsight-selected warbands improved later mean rank by .80 over greedy but produced only three/two distinct paid winning roots, so do not use that winning-start curriculum. Former trajectory DPO used a single noisy final outcome on up to eight states of one early intervention. Here local two-round development and terminal rank are distinct commands; both siblings have the same behavior distribution, without forcing payment.",
            design="Two independent policy random streams per same freshly sampled normal lobby and indexed opponent library streams. Fixed full Gen24 economic policy at temperature .5, seven recorded opponents, source mixture full on even index and cyclic among six fitting groups otherwise. Record all multi-legal decisions on turns 4 through 14 inclusive, their sampled action and pre-action policy logits, separate lanes, native full ranks and paid prices. Every fourth whole block held. Each original hall and both siblings assigned only once per seed. Total 3,072 complete games per training seed.",
            hindsight="Rank command = sign of rank of other sibling minus own rank. Growth command = sign of own vs sibling visible total attack plus health at the first owned decision T+2. Both already eliminated tie locally, reached turn outranks elimination, an already completed first outranks survival. These commands describe realized outcomes including luck, with no individual optimality claim. Goal commands act only as labels at training. At deployment both request better outcomes (+1,+1), constant before any game. Compare with rootwise joint sign shuffle and the same trained head with neutral commands. No real future or hidden state at deployment.",
            weighting="Each reached qualifying turn on each sibling has total action weight one. Preserve roots with identical terminal ranks, early death, no upgrade and neutral local targets. Separate unseen-block conditional action likelihood from normal raw terminal performance."))
        if mode=="register":
            return
        r.torch.set_num_threads(2);r.torch.cuda.set_per_process_memory_fraction(.35)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda")
        experts=controls.experts(catalog,raw)
        if mode=="smoke":
            file=OUT/"engineering.json"
            if not file.exists():
                collect(engine,fields[0],net,experts[19001],SEEDS[19001]-640,4,RUN/"engineering.npz",file)
            return
        for i in range(BLOCKS):
            for s in SEEDS:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                dest=RUN/str(s)/f"block-{i:03d}.npz";receipt=OUT/str(s)/f"block-{i:03d}.json"
                if not receipt.exists():
                    field=fields[0 if i%2==0 else 1+(i//2)%6]
                    collect(engine,field,net,experts[s],SEEDS[s]+i*64,N,dest,receipt)
                    print(s,i,mix.read(receipt)["examples"],"recorded legal decisions",flush=True)
        store.freeze(OUT/"data-complete.json",dict(protocol=r.train.sha(protocol),blocks_per_seed=BLOCKS))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["register","smoke","collect"])
    main(parser.parse_args().mode)
