"""Recover paired public recruitment fragments and original native returns for offline actor learning."""
from pathlib import Path
import argparse
from itertools import combinations

import train_economic_stages37 as study

c,mix,np=study.c,study.mix,study.np
OUT=mix.research.OUT/"trajectory-preferences-v1"
RUN=mix.research.RUN.parent/"trajectory-preferences-v1"
COUNT=40
POINTS=8
ARMS=list(combinations(range(4),2))


def reconstruct(engine,field,net,b,seed):
    key,stage=b["key"],b["stage"]
    cases=b["cases"];n=len(cases)
    choices=np.array([ARMS[np.random.default_rng(np.random.SeedSequence([seed,key,i,219])).integers(len(ARMS))]
                      for i in range(n)])
    difference=[]
    for row,arms in zip(cases,choices,strict=True):
        a,b2=[row["games"][j] for j in arms]
        d=next((i for i,(x,y) in enumerate(zip(a["actions"],b2["actions"])) if x!=y),None)
        if d is None and (a["actions"]!=b2["actions"] or a["placement"]!=b2["placement"] or a["sources"]!=b2["sources"]):
            raise ValueError("Identical interventions did not reproduce the same complete game")
        difference.append(d)
    data=[[] for _ in cases];sources=[[] for _ in cases]
    for arm in (0,1):
        env=mix.dev.exam.fnd.env_at(engine,n,key)
        seats=mix.games.SourceSeats(env,field[0],key,field[1])
        filt=c.action_filter(net,env.n_slots);live=np.ones(n,bool);cursor=np.zeros(n,int)
        picked=[[] for _ in cases];tapes=[row["games"][choice[arm]] for row,choice in zip(cases,choices,strict=True)]
        for _ in range(4000):
            obs,own,actions=c.observation(env,seats,live)
            if len(own):
                masks=filt.apply(obs["features"][own],obs["action_mask"][own],own)
                for j,slot in enumerate(own):
                    lane=slot//8; idx=int(cursor[lane]);cursor[lane]+=1
                    move=tapes[lane]["actions"][idx]
                    if not masks[j,move]:
                        raise ValueError("Original tape violates native or trainer legality")
                    actions[slot]=move
                    start=study.stage.STARTS[stage]
                    turn=round(20*float(obs["features"][slot,0]))
                    if difference[lane] is not None and idx>=difference[lane] and start<=turn<=start+2:
                        picked[lane].append((obs["features"][slot].copy(),obs["cards"][slot].astype(np.int16),
                            np.packbits(masks[j]),move,idx,turn))
                filt.record(own,actions[own])
            done,info=c.step(env,live,actions,obs)
            for lane in done:
                row=tapes[lane]
                if (len(row["actions"])!=cursor[lane] or info["placement"][8*lane]!=row["placement"]
                    or seats.exposures[lane]!=row["sources"]):
                    raise ValueError("Changed native rank, action tape, or recorded sources")
            if not live.any():
                break
        if live.any():
            raise ValueError("Incomplete archival reconstruction")
        for lane,seq in enumerate(picked):
            chosen=np.linspace(0,len(seq)-1,min(len(seq),POINTS),dtype=int) if seq else []
            data[lane].append([seq[k] for k in chosen])
            sources[lane].append(tapes[lane]["sources"])
    records=[];packed=[];tags=[]
    for lane,(a,b2) in enumerate(data):
        row=cases[lane];arms=choices[lane].tolist();ranks=[row["games"][j]["placement"] for j in arms]
        if bool(a)!=bool(b2):
            raise ValueError("Only one sibling reached the within-stage divergence")
        rec=dict(native=row["native"],lane=lane,arms=arms,ranks=ranks,first_disagreement=difference[lane],
            stage=stage,represented=bool(a),source_hashes=[c.hashlib.sha256(c.orjson.dumps(x)).hexdigest() for x in sources[lane]])
        if a:
            if a[0][4]!=difference[lane] or b2[0][4]!=difference[lane] or a[0][3]==b2[0][3] or any(
                not np.array_equal(a[0][j],b2[0][j]) for j in (0,1,2)):
                raise ValueError("Different sibling start observations or wrong divergence")
            rec["counts"]=[len(a),len(b2)]
            for k,seq in enumerate((a,b2)):
                for sample in seq:
                    packed.append(sample)
                    tags.append((lane,k))
        records.append(rec)
    arrays=dict(tags=np.array(tags,dtype=np.int16).reshape(-1,2))
    if packed:
        for j,k in enumerate(("features","cards","mask","action","index","turn")):
            arrays[k]=np.stack([v[j] for v in packed])
    return records,arrays


def main(register):
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);head=mix.read(study.donor.HEAD)
        parents_archives={s:[study.OUT/str(s)/f"block-{i:03d}.json.gz" for i in range(1,COUNT+1)] for s in parents}
        study.store.freeze(OUT/"data-protocol.json",dict(driver=study.train.sha(Path(__file__)),scope="training source only",
            datasets={s:{f.name:study.train.sha(f) for f in files} for s,files in parents_archives.items()},
            native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],fields=groups,head=head,
            method="Use first 40 existing stage blocks per seed. Preassign one unordered arm pair uniformly among six by seed, block and lane before considering placements. First actual action difference must have identical public features, cards and effective legal mask. Keep up to 8 equally spaced decisions from the first difference through the end of the registered 3-turn intervention window on each arm. Retain rank ties and all denominators, including identical arms. Recheck each complete original action tape, terminal rank and all sampled opponent sources. No surrogate human actions or lookahead at deployment.",
            split="Every fifth original block held. Each root in a single partition and one pair only. Rank ordering from the original paired full games is a noisy trajectory-level outcome. No individual action is assigned a causal investment label.",
            learning="Initialize seed-specific full economic Gen24 policies. Fit only their factored action and targeting heads to the difference in mean legal-action log probability ratios of those two sampled fragments versus the fixed reference, using the complete native ranks for preference and 0.5 for ties. Treat root as training unit. Also train identical matched sham controls with deterministic random within-pair label flips. Fixed 3 epochs, AdamW 0.00012, batch 12 pairs, reference KL .15, gradient cap 1. No optimization of the native reward, no scripted route at deployment.",
            screen="Compare locked endpoints on held archive roots, then new normal training-library openings versus both old parents, actual economic initialization and matched sham endpoint. No paid-rate promotion. Require true-over-sham positive in both seeds on normal starts, both paid and improve versus actual economic start and own original parent, mean own-parent gain at least .10 before 40-source evaluation. Held loss alone does not establish reward or operating ability."))
        if register:
            return
        study.donor.torch.set_num_threads(1)
        study.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cpu")
        for i in range(1,COUNT+1):
            for s,files in parents_archives.items():
                if (mix.research.RUN/"pause.requested").exists():
                    return
                out=OUT/str(s)/f"block-{i:03d}.json"
                path=RUN/str(s)/f"fragment-{i:03d}.npz"
                if out.exists():
                    study.train.old.expect_sha(path,mix.read(out)["arrays_sha"])
                    continue
                b=c.read_gz(files[i-1])
                if b["partition"]!=("held" if i%5==0 else "fit"):
                    raise ValueError("Changed training partition")
                rows,arr=reconstruct(engine,fields[b["field"]],net,b,s)
                study.store.durable(path,lambda f:np.savez_compressed(f,**arr))
                study.store.freeze(out,dict(rows=rows,key=b["key"],field=b["field"],partition=b["partition"],
                    arrays=str(path),arrays_sha=study.train.sha(path),sampled_states=len(arr["tags"])))
                print(s,i,len(arr["tags"]),"checked public states",flush=True)
        study.store.freeze(OUT/"data-complete.json",dict(blocks_per_seed=COUNT,scheduled_pairs_per_seed=COUNT*32))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
