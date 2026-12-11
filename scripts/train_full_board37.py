"""Native whole-policy optimization of full-board recruitment from a fixed paid-upgrade backbone."""
from collections import Counter
from pathlib import Path
import time

import full_board_policy37 as policy
import train_recruit_field_mix37 as mix

np,torch,c,dev,store,train=mix.np,mix.torch,mix.c,mix.dev,mix.store,mix.train
war=policy.war
OUT=mix.research.OUT/"full-board-v1"
ANCHOR=war.OUT/"29003/gen-048.json"
HEAD=dev.OUT.parent/"weight-29003-50000.json"
INITIAL=mix.research.OUT/"turn-credit-v1/dev/initial-29003"
BASE={19001:1_221_000_000,29003:1_231_000_000}
TRAINING_SEEDS={19001:62171,29003:62219}
CHECK=(8,24,64)


def play(engine,bank,model,prior,anchor,params,key,n,trace=False):
    controller=policy.TransactionPolicy(prior,anchor,params,n)
    ranks,paid,rows=mix.games.rollout(engine,bank,model,key,n,controller,trace=trace)
    counters=Counter()
    for i,x in enumerate(controller.counts):
        counters.update(x)
        if trace:
            rows[i]["transactions"]=dict(x)
    return ranks,paid,dict(counters),rows


def block(engine,field,model,prior,anchor,params,keys,n):
    ranks,paid,coverage=[],[],Counter()
    for key in keys:
        a,b,counts,_=play(engine,field,model,prior,anchor,params,key,n)
        ranks.extend(a.tolist())
        paid.extend(b.tolist())
        coverage.update(counts)
    return dict(ranks=ranks,paid=paid,coverage=dict(coverage))


def generation(engine,pools,model,prior,anchor,s,g,old):
    key=BASE[s]+g*10000
    params=old["params"]
    center=policy.CENTER if params is None else np.array(params)
    rng=np.random.default_rng(np.random.SeedSequence([TRAINING_SEEDS[s],g]))
    scale=policy.SCALE/max(1.,np.sqrt(1+old["accepted"]/12))
    perturb=rng.normal(size=(2,len(center)))*scale
    proposals=[(center+sgn*vec).tolist() for vec in perturb for sgn in (-1,1)]
    field=0 if g%2 else 1+(g//2-1)%6
    preliminary=[block(engine,pools[field][0],model,prior,anchor,w,[key],16) for w in [params,*proposals]]
    gains=[np.mean(np.subtract(preliminary[0]["ranks"],r["ranks"])) for r in preliminary[1:]]
    which=int(np.argmax(gains))
    verify=None
    accept=False
    if gains[which]>0:
        keys=[key+1000,key+1064]
        current,new=[block(engine,pools[0][0],model,prior,anchor,w,keys,32) for w in (params,proposals[which])]
        diff=np.subtract(current["ranks"],new["ranks"])
        verify=dict(keys=keys,incumbent=current,proposal=new,mean=float(diff.mean()))
        accept=bool(diff.mean()>.05)
    return dict(generation=g,key=key,training_seed=TRAINING_SEEDS[s],preliminary_field=field,proposals=proposals,
                preliminary=preliminary,preliminary_gain=[float(v) for v in gains],selected=which,
                independent_training_check=verify,updated=accept,accepted=old["accepted"]+int(accept),
                params=proposals[which] if accept else params,training_terminals=80+(128 if verify else 0))


def evaluate(engine,bank,model,prior,anchor,s,g,state):
    dest=OUT/"dev"/f"{g}-{s}"
    if (dest/"metrics.json").exists():
        return True
    rows=[]
    for key in mix.DEV_BLOCKS:
        if (mix.research.RUN/"pause.requested").exists():
            return False
        f=dest/f"{key}.json.gz"
        if not f.exists():
            if state["params"] is None:
                game_rows=[{**r,"transactions":{}} for r in c.read_gz(INITIAL/f"{key}.json.gz")]
            else:
                *_,game_rows=play(engine,bank,model,prior,anchor,state["params"],key,32,True)
            c.gzip_write(f,game_rows)
        rows.extend(c.read_gz(f))
    stats=dev.score(rows)
    stats.update(learned_candidate=bool(state["accepted"]),accepted=state["accepted"],vs_parent={},
                 primary_training_seed=TRAINING_SEEDS[s],reused_initial_traces=state["params"] is None)
    counts=Counter()
    for row in rows:
        counts.update(row["transactions"])
    stats["transactions"]=dict(counts)
    controls=[(f"parent-{j}",mix.OUT/"dev"/f"parent-{j}") for j in BASE]+[("donor",INITIAL)]
    for label,d in controls:
        rr=sum((c.read_gz(d/f"{k}.json.gz") for k in mix.DEV_BLOCKS),[])
        if [r["native_seed"] for r in rr]!=[r["native_seed"] for r in rows]:
            raise ValueError("Comparison does not use the same cold starts")
        diff=np.array([a["placement"]-b["placement"] for a,b in zip(rr,rows,strict=True)])
        boot=np.random.default_rng(12210111).choice(diff,(10000,len(diff))).mean(1)
        stats["vs_parent"][label]=dict(gain=float(diff.mean()),fixed_bank_95=np.quantile(boot,[.025,.975]).tolist())
    store.freeze(dest/"metrics.json",stats)
    print(s,g,"normal starts",stats["rank"],"paid",stats["paid_games"],"change vs donor",stats["vs_parent"]["donor"]["gain"],flush=True)
    return True


def main(smoke=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.22)
        engine,bank,catalog,parents,ref=train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=mix.fields(bank,raw)
        prior=war.Composition(catalog,raw)
        head=mix.read(HEAD)
        train.old.expect_sha(Path(head["path"]),head["sha256"])
        model=c.load_policy(head["path"],"cuda")
        anchor=mix.read(ANCHOR)["weights"]
        store.freeze(OUT/"protocol.json",dict(training_seeds=TRAINING_SEEDS,native_namespaces=BASE,checkpoints=CHECK,
              head=head,composition=train.sha(ANCHOR),controls={s:h for s,(_,h) in parents.items()},
              train_bank=ref["replay_banks"]["warmstart"],groups=groups,native=engine.build_info()["source_hash"],
              modules={p.name:train.sha(p) for p in [Path(__file__),Path(policy.__file__),Path(war.__file__),Path(mix.games.__file__)]},
              initial="both independent posttraining jobs start from the same 29003 50k neural backbone with its generation-48 card scorer. 19001/29003 designate comparator slots. No claim of independent donor pretrainings.",
              parameters=policy.NAMES,search_center=policy.CENTER.tolist(),search_scale=policy.SCALE.tolist(),
              operations="public ordinary full board once per turn: sell a minion then play a unique currently held minion, or buy an affordable unique visible offer, then sell and play. Ordered card IDs, slot, hand availability and legality checked at each step. Any pending prompt, ambiguity or invalid action falls back to base.",
              investment="free learned additive score for legal upgrades from ordinary gold reserve and board fullness. No mandatory upgrade or change to masks.",
              fit="four antithetic proposals and current policy on same 16 fresh ordinary halls. Best strict preliminary improvement only tested vs incumbent on 64 other paired normal halls. Accept if mean raw rank gain >.05. If all fail, keep incumbent. Training checks never used as independent evidence.",
              evaluation="full 185 training sources for standard dev 192 matched starts. Compare donor and both original parents, count only genuinely updated seeds. Screen both updated with natural paid, both positive vs own parent, mean >=.10; frozen formal gates unchanged."))
        if smoke:
            key=mix.DEV_BLOCKS[0]
            *_,rows=play(engine,bank,model,prior,anchor,None,key,32,True)
            control=c.read_gz(INITIAL/f"{key}.json.gz")
            if any((a["native_seed"],a["actions"],a["placement"])!=(b["native_seed"],b["actions"],b["placement"]) for a,b in zip(rows,control,strict=True)):
                raise ValueError("Disabled transaction diverged from identical donor")
            force=policy.CENTER.copy()
            force[7]=-4.
            ranks,paid,coverage,_=play(engine,bank,model,prior,anchor,force,1_242_101_000,12)
            if not coverage.get("deploy_seen_same_turn") or not coverage.get("sale_after_purchase"):
                raise ValueError("Native full-board purchase/sale/deployment fixture not covered")
            store.freeze(OUT/"native-smoke.json",dict(zero_parity_games=len(rows),new_fixture_games=len(ranks),
                         source="scripted engineering fixture; no training or return evidence",coverage=coverage))
            print("Donor parity and visible whole transactions verified",coverage,flush=True)
            return
        for g in range(1,CHECK[-1]+1):
            for s in BASE:
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                d=OUT/str(s)
                f=d/f"gen-{g:03d}.json"
                if not f.exists():
                    state=mix.read(d/f"gen-{g-1:03d}.json") if g>1 else dict(params=None,accepted=0)
                    tic=time.monotonic()
                    state=generation(engine,pools,model,prior,anchor,s,g,state)
                    state["seconds"]=time.monotonic()-tic
                    store.freeze(f,state)
                    print(s,g,"committed whole-policy training",state["accepted"],state["training_terminals"],flush=True)
                if g in CHECK and not evaluate(engine,bank,model,prior,anchor,s,g,mix.read(f)):
                    return
        store.freeze(OUT/"completed.json",dict(generations=CHECK[-1],training_seeds=TRAINING_SEEDS))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args().smoke)
