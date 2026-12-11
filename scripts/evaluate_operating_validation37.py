"""Fresh normal-start development games, on the pre-existing 40-source validation field."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import operating_rollout37 as games
import train_episodic_recruit_adapter37 as es

dev, np, c, torch, store = es.dev, es.np, es.c, es.torch, es.store
OUT = dev.research.OUT / "validation-development"
START = 1_492_000_000
SEEDS = tuple(dev.research.SEEDS)
read = dev.research.train.base.read


def validation_field(engine, ref):
    path=c.direct.pilot.DATA/"banks/validation.json"
    meta=ref["replay_banks"]["exam"]
    dev.research.train.old.expect_sha(path,meta["bank_sha256"])
    data=read(path)
    sources=set(data["source_games"])
    training=set(read(c.direct.pilot.DATA/"banks/train.json")["source_games"])
    if (data["role"]!="validation" or data["build"]!=258741 or sources & training or
            len(sources)!=meta["source_games"] or len(data["rows"])!=meta["boards"]):
        raise ValueError("Validation provenance failed")
    bank,info=c.direct.exam.diag.load_exam(path,c.orjson.loads(engine.catalog_json()))
    if info["rejected"] or info["unique_boards"]!=meta["boards"]:
        raise ValueError("Unexpected validation import coverage")
    rows=defaultdict(list)
    for i,r in enumerate(data["rows"]):
        if r["game"] not in sources or r["split"]!="validation":
            raise ValueError("Foreign validation source")
        rows[r["turn"]].append((i,r))
    if set(rows)!=set(bank):
        raise ValueError("Validation turn mapping changed")
    for turn, members in rows.items():
        for (_,r),native in zip(members,bank[turn],strict=True):
            if (r["hero"],r["tier"],len(r["minions"]))!=(native["source_hero"],native["tier"],len(native["board"])):
                raise ValueError("Validation source-to-native order mismatch")
    return bank,rows,sources


def candidate(kind, n, seed):
    if kind == "grouped":
        import train_grouped_recruit37 as group
        m=read(group.OUT/"dev"/f"{n}-{seed}"/"metrics.json")
        ref=read(group.OUT/f"weight-{seed}-{n}.json")
        return m,m["vs_parent"][f"parent-{seed}"]["gain"],ref,None,None
    if kind == "buy-head":
        m = read(dev.OUT / "results.json")[f"{n}-{seed}"]
        ref = read(dev.OUT.parent / f"weight-{seed}-{n}.json")
        return m, m["vs_parent"][str(seed)]["gain"], ref, None, None
    if kind == "warband":
        import train_warband_value37 as warband
        m=read(warband.OUT/str(seed)/f"evaluation-{n:03d}.json")
        wpath=warband.OUT/str(seed)/f"gen-{n:03d}.json"
        ref=read(dev.OUT.parent/f"weight-{seed}-50000.json")
        return m,m["vs_parent"][f"parent-{seed}"]["gain"],ref,np.array(read(wpath)["weights"]),dev.research.train.sha(wpath)
    if kind == "episodic":
        m = read(es.OUT / str(seed) / f"evaluation-{n:03d}.json")
        wpath = es.OUT / str(seed) / f"gen-{n:03d}.json"
        weights = np.asarray(read(wpath)["weights"])
        def score(f, cards, logits, lanes):
            return es.project(f, cards, logits, np.broadcast_to(weights, (len(lanes), len(weights))))
        ref = read(dev.OUT.parent / f"weight-{seed}-50000.json")
        return m, m["vs_parent"][f"parent-{seed}"]["gain"], ref, score, dev.research.train.sha(wpath)
    raise ValueError(kind)


def delta_metrics(a, b):
    return np.stack([b-a, (a==1).astype(float)-(b==1), (a<=4).astype(float)-(b<=4),
                     (a==8).astype(float)-(b==8)], axis=-1)


def summarize(records, labels):
    out = {}
    for field, blocks in (("full_bank", list(range(8))), ("source_disjoint", list(range(8,16)))):
        metrics, comparisons = {}, {}
        for label in labels:
            flat = sum((records[label,i] for i in blocks), [])
            metrics[label] = dev.score(flat)
        equal_seed_parts=[]
        for label in labels[2:]:
            for ref in labels[:2]:
                parts = []
                for i in blocks:
                    a, b = records[label,i], records[ref,i]
                    if [r["native_seed"] for r in a] != [r["native_seed"] for r in b]:
                        raise ValueError("Validation lobby pairing changed")
                    parts.append(delta_metrics(np.array([r["placement"] for r in a]), np.array([r["placement"] for r in b])))
                parts = np.stack(parts)
                if field == "source_disjoint":
                    units = parts.mean(axis=1)
                else:
                    units = parts.reshape(-1,4)
                rng = np.random.default_rng(1492050000)
                means = units[rng.integers(0,len(units),size=(10000,len(units)))].mean(axis=1)
                comparisons[label+"/"+ref] = dict(estimate=units.mean(axis=0).tolist(),
                                                   interval=np.quantile(means,[.025,.975],axis=0).T.tolist())
                if label.split("-")[-1] == ref.split("-")[-1]:
                    equal_seed_parts.append(units)
        units=np.mean(equal_seed_parts,axis=0)
        rng=np.random.default_rng(1492050000)
        means=units[rng.integers(0,len(units),size=(10000,len(units)))].mean(axis=1)
        comparisons["two_seeds_vs_own_parents"]=dict(estimate=units.mean(axis=0).tolist(),
                                    interval=np.quantile(means,[.025,.975],axis=0).T.tolist())
        out[field] = dict(absolute=metrics, paired=comparisons)
    return out


def main(kind, n):
    checked = {seed:candidate(kind,n,seed) for seed in SEEDS}
    if not all(m["paid_games"] and gain>0 for m,gain,*_ in checked.values()):
        raise ValueError("Two-seed discovery gate has not cleared")
    path = OUT / f"{kind}-{n}"
    path.mkdir(parents=True,exist_ok=True)
    with dev.research.run_lock(path):
        engine,_,catalog,parents,ref = dev.research.train.field.inputs()
        bank, rows, sources = validation_field(engine,ref)
        if len(sources)!=40:
            raise ValueError("Expected exactly the 40 validation sources")
        ordered = sorted(sources,key=lambda s:hashlib.sha256(("operating-field-v1/"+s).encode()).digest())
        groups = [ordered[i:i+5] for i in range(0,40,5)]
        policies = {f"parent-{s}":(str(parents[s][0]),parents[s][1],None,None) for s in SEEDS}
        modules=[Path(__file__),Path(games.__file__),Path(es.__file__)]
        if kind == "warband":
            import train_warband_value37 as warband
            modules.append(Path(warband.__file__))
            prior=warband.Composition(catalog,read(c.direct.pilot.DATA/"banks/train.json"))
        for s,(_,_,meta,score,extra_sha) in checked.items():
            if kind=="warband":
                weights=score
                def score(f,cards,logits,lanes,w=weights):
                    return prior.project(f,cards,logits,np.broadcast_to(w,(len(lanes),len(w))))
            policies[f"candidate-{s}"]=(meta["path"],meta["sha256"],score,extra_sha)
        labels = list(policies)
        store.freeze(path/"protocol.json",dict(kind=kind,level=n,train_screen={s:x[1] for s,x in checked.items()},
            programs={p.name:dev.research.train.sha(p) for p in modules},
            validation_bank=ref["replay_banks"]["exam"], groups=groups,start=START,block_size=32,
            field_layout="8 x 32 all-source ordinary games; 8 x 32 source-group games with 5 sources per field; nearest turn by original sampler",
            comparisons=["parent_rank_minus_candidate_rank","first_candidate_minus_parent","top4_candidate_minus_parent","eighth_candidate_minus_parent"],
            ci="ordinary: matched lobbies conditional on 40; source-disjoint: bootstrap eight groups of five, conditional on fixed partition, distinct changed fields",
            exposure="development only, reused across candidates; no final confirmation; no sealed sources",
            policies={k:dict(backbone=v[1],scorer=v[3]) for k,v in policies.items()}))
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.25)
        records={}
        for label,(weight,sha,score,_) in policies.items():
            dev.research.train.old.expect_sha(Path(weight),sha)
            model=c.load_policy(weight,"cuda")
            for i in range(16):
                if es.PAUSE.exists():
                    return
                use = sources if i<8 else set(groups[i-8])
                sub, order = {}, {}
                for turn, members in rows.items():
                    indices=[j for j,(_,entry) in enumerate(members) if entry["game"] in use]
                    if indices:
                        sub[turn]=[bank[turn][j] for j in indices]
                        order[turn]=[members[j][1]["game"] for j in indices]
                dest = (OUT/"controls"/label if label.startswith("parent") else path/label) / f"block-{i:02d}.json.gz"
                # Cache parent data only under the exact environment and evaluator fingerprint.
                if label.startswith("parent"):
                    store.freeze(dest.parent/"identity.json",dict(parent=sha,validation=ref["replay_banks"]["exam"],groups=groups,
                        start=START,rollout_sha=dev.research.train.sha(Path(games.__file__)),evaluator_sha=dev.research.train.sha(Path(__file__))))
                if not dest.exists():
                    _,_,runs=games.rollout(engine,sub,model,START+i*64,32,score,trace=True,source_order=order)
                    c.gzip_write(dest,runs)
                runs=c.read_gz(dest)
                if len(runs)!=32 or any(not r["sources"] or any(e[2] not in use for e in r["sources"]) for r in runs):
                    raise ValueError("Unexpected validation source exposure")
                records[label,i]=runs
            print(f"{label}: completed both validation fields",flush=True)
            del model
        store.save_json(path/"results.json",summarize(records,labels))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("buy-head","episodic","warband","grouped"))
    parser.add_argument("milestone",type=int)
    args=parser.parse_args()
    main(args.kind,args.milestone)
