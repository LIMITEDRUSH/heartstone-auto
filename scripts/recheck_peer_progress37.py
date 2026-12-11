"""Allocate further peer PPO using a locked checkpoint on fresh development lobbies."""
import hashlib
from pathlib import Path

import evaluate_field_mix_validation37 as anchored
import evaluate_peer_recruit37 as peer

val,ref,mix=anchored.val,peer.comparison,anchored.mix
OUT=val.OUT/"peer-recruit-400000-fresh"
START=774_100_000
LEVEL=400000


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,_,catalog,parents,receipts=mix.train.field.inputs()
        bank,rows,sources=val.validation_field(engine,receipts)
        order=sorted(sources,key=lambda s:hashlib.sha256(("peer-fresh-400000-v1/"+s).encode()).digest())
        groups=[order[i:i+5] for i in range(0,len(order),5)]
        if len(groups)!=8 or set(sum(groups,[]))!=sources:
            raise ValueError("Expected eight disjoint groups of five original development sources")
        deployments={f"parent-{s}":(str(path),sha,None,None) for s,(path,sha) in parents.items()}
        base=peer.peer.base
        head=mix.read(base.donor.HEAD)
        prior=base.donor.war.Composition(catalog,mix.read(mix.c.direct.pilot.DATA/"banks/train.json"))
        weights=mix.np.array(mix.read(base.donor.ANCHOR)["weights"])
        def donor_score(f,ids,z,lanes):
            return prior.project(f,ids,z,mix.np.broadcast_to(weights,(len(f),len(weights))))
        deployments["donor"]=(head["path"],head["sha256"],donor_score,mix.train.sha(base.donor.ANCHOR))
        for seed in peer.peer.NAMESPACES:
            for family,fn in (("peer",peer.candidate),("anchor",anchored.candidate)):
                kind="peer-recruit" if family=="peer" else "anchored-recruit"
                _,_,meta,score,digest=fn(kind,LEVEL,seed)
                deployments[f"{family}-{seed}"]=(meta["path"],meta["sha256"],score,digest)
        val.store.freeze(OUT/"design.json",dict(code=mix.train.sha(Path(__file__)),draws=mix.train.sha(Path(mix.games.__file__)),
            trigger=mix.train.sha(val.OUT/"peer-recruit-400000/paired-controls.json"),
            models={k:dict(weights=v[1],score=v[3]) for k,v in deployments.items()},
            start=START,native=engine.build_info()["source_hash"],validation=receipts["replay_banks"]["exam"],
            blocks=16,halls_per_block=16,groups=groups,
            role="Additional development on the previously exposed 40 sources only. Checkpoint and all seven policies locked before any new outcome. Fresh simulator and opponent streams. Original full bank and an independently assigned new partition of the same sources into groups of five.",
            inference="Paired raw rank, first, top4, eighth; conditional on fixed bank in mixed field and eight source groups in grouped field. This small replication allocates training, never qualifies a policy or authorizes opening final sources.",
            continue_rule="Continue the peer recipe to its original 1.2M endpoint if its seed-equal incremental raw rank gain over the common starting donor is positive on BOTH new fields, or BOTH individual trained seeds beat their equal-budget anchored PPO controls on BOTH new fields. Otherwise reallocate full-network training to the verified autonomous suffix curriculum."))
        if (OUT/"results.json").exists():
            return
        mix.torch.set_num_threads(1);mix.torch.cuda.set_per_process_memory_fraction(.22)
        records={}
        for label,(path,sha,rule,_) in deployments.items():
            mix.train.old.expect_sha(Path(path),sha)
            model=mix.c.load_policy(path,"cuda")
            for i in range(16):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                unit=sources if i<8 else set(groups[i-8])
                dest=OUT/label/f"block-{i:02d}.json.gz"
                if not dest.exists():
                    sub={};origins={}
                    for t,items in rows.items():
                        indices=[j for j,(_,r) in enumerate(items) if r["game"] in unit]
                        if indices:
                            sub[t]=[bank[t][j] for j in indices]
                            origins[t]=[items[j][1]["game"] for j in indices]
                    *_,rr=mix.games.rollout(engine,sub,model,START+i*64,16,rule,trace=True,source_order=origins)
                    mix.c.gzip_write(dest,rr)
                rr=mix.c.read_gz(dest)
                if len(rr)!=16 or any(not r["sources"] or any(v[2] not in unit for v in r["sources"]) for r in rr):
                    raise ValueError("Wrong source exposure or incomplete block")
                records[label,i]=rr
            print(label,"completed both fresh development fields",flush=True)
        fields={}
        for name,i0 in (("full_bank",0),("source_disjoint",8)):
            def blocks(label):
                return [records[label,i] for i in range(i0,i0+8)]
            data={k:val.dev.score(sum(blocks(k),[])) for k in deployments}
            by_seed={};by_kind={}
            for s in peer.peer.NAMESPACES:
                for target,baseline in [("donor","donor"),("own_parent",f"parent-{s}"),
                    ("other_parent",f"parent-{29003 if s==19001 else 19001}"),("matched_anchor",f"anchor-{s}")]:
                    units=ref.compare(blocks(f"peer-{s}"),blocks(baseline),i0==8)
                    by_seed[f"{s}_vs_{target}"]=ref.interval(units)
                    by_kind.setdefault(target,[]).append(units)
            both={k:ref.interval(mix.np.mean(u,axis=0)) for k,u in by_kind.items()}
            fields[name]=dict(absolute=data,by_seed=by_seed,equal_seeds=both)
        positive_donor=all(v["equal_seeds"]["donor"]["estimate"][0]>0 for v in fields.values())
        positive_control=all(v["by_seed"][f"{s}_vs_matched_anchor"]["estimate"][0]>0
                             for v in fields.values() for s in peer.peer.NAMESPACES)
        val.store.freeze(OUT/"results.json",dict(fields=fields,equal_positive_vs_donor=positive_donor,
            both_individual_positive_vs_control=positive_control,continue_peer=positive_donor or positive_control,
            columns=["raw_rank_gain","first_delta","top4_delta","eighth_delta"],terminal_games=16*16*len(deployments)))


if __name__=="__main__":
    main()
