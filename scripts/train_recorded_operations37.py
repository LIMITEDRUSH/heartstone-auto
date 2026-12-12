"""Warm up post-upgrade operations on recorded action families, then train only on native outcomes."""
import argparse
import time
from pathlib import Path

import continue_compact_native37 as long_run
import fit_recorded_operation_prior37 as human
import native_operation_history37 as history


base, c, r, mix, store, torch, np = (long_run.base,long_run.c,long_run.r,long_run.mix,long_run.store,
                                    long_run.torch,long_run.np)
OUT = base.OUT.parent / "recorded-operation-training-v1"
RUN = base.RUN.parent / OUT.name
START, LAST_GUIDED, END = 384, 512, 640
ROLES = ("marginal","conditional")


def receipt(s,role,i):
    return OUT / str(s) / role / f"update-{i:04}.json"


def model_at(cat,s,role,i):
    actor, opt = base.restore(cat,s,START)
    model = history.HistoryPolicy(actor)
    opt.add_param_group(dict(params=model.previous_scores.parameters()))
    aux = torch.optim.AdamW(model.parameters(),lr=.00009,weight_decay=.0002)
    if i>START:
        record = mix.read(receipt(s,role,i))["checkpoint"]
        path = Path(record["path"])
        r.train.old.expect_sha(path,record["sha256"])
        state = torch.load(path,map_location="cpu",weights_only=True)
        if (state["role"],state["s"],state["i"],state["next_key"])!=(role,s,i,base.KEYS[s]+128*(i+1)):
            raise ValueError("Different model, sampling key or training position")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        aux.load_state_dict(state["guidance_optimizer"])
    return model,opt,aux


def register():
    prior = mix.read(human.OUT / "source-evidence.json")
    if not prior["qualifies"]:
        raise ValueError("No source-held operation signal")
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),history=r.train.sha(Path(history.__file__)),
        evidence=r.train.sha(human.OUT/"source-evidence.json"),prior=r.train.sha(human.OUT/"priors.json"),
        baseline=r.train.sha(base.OUT/"online/closed.json"),ordinary=r.train.sha(long_run.OUT/"protocol.json"),
        horizon=[START,LAST_GUIDED,END],roles=ROLES,keys=base.KEYS,fresh_keys=[531_735_037+64*i for i in range(8)],
        rationale="At update 384 only 26/46 of 192 normal games in each seed showed an acquired minion above the "
        "previous paid tier actually deployed by the following round. The earlier timing-based economic initialization "
        "used human upgrade timing, and the offline predictor had no native return guarantee. Here exclude every "
        "upgrade example and teach the complete native actor how to sequence other operations after reaching tier 2. "
        "Two source-held fits on the original 129 training recordings qualified the order signal.",
        inputs="Both arms get the same zero-initialized six-by-six previous-operation bias added only to the six mapped "
        "families at regular tier>=2, T1..10, with a recognized immediately preceding accepted action in the same turn. "
        "All other cases produce zero history bias. Genuine own action and actual visible source type only. Each "
        "concrete play or buy still selected by the native actor. Native magnetize and pending responses are unmapped. "
        "All native filters, the two original independent compact 384 endpoints, and inherited PPO optimizers as before.",
        learning="At 385..512 run the exact normal full-rules PPO collector/update (32 cold halls, same native keys, "
        "2-pass KL rule), then one auxiliary AdamW step, lr .00009, wd .0002, grad clip 1 on up to 512 uniformly "
        "selected eligible decision records. Restrict the prior to feasible buy-minion, buy-spell, play-minion, "
        "cast-spell, sell and refresh families; require at least two feasible families. Normalize the native family "
        "mass within the same subset. Both priors use real human training data and turn/tier; only the conditional "
        "arm uses previous operation when selecting target probabilities. Model structure and eligibility identical. "
        "No auxiliary loss on upgrades, end, unsupported actions, entities or placement slots. Updates 513..640 "
        "have no human loss. Native rewards always unchanged. Deployment uses only the trained actor and owner history.",
        selection="Single endpoint 640, 192 shared ordinary development openings. Require conditional seeds gain raw mean "
        "rank vs both original parents, own Gen24, own 384, same-budget marginal role, and fixed no-human long-run "
        "640. Positive mean own-parent gain >=.10 across seeds, at least one first and 16 paid then buying and "
        "playing/magnetizing per seed. The no-human arm has identical origins and native PPO, no added history or "
        "auxiliary steps; report realized decisions and auxiliary draws. Evaluate that fixed comparison once for "
        "this study only, without selecting or modifying the long study's allowed milestones. Only joint success "
        "licenses a new 256-normal-opening matched replication, entity and causal checks before any formal promotion."))


def fixture(eng,field,cat,priors):
    checks = {}
    for s in base.KEYS:
        key = base.KEYS[s]+128*(START+1)
        model,_,aux = model_at(cat,s,ROLES[0],START)
        old,_ = base.restore(cat,s,START)
        original,cost,x = base.play(eng,field,old,key,8,True,s)
        rows,cost2,y = history.play(eng,field,model,key,8,True,s)
        if original!=rows or cost!=cost2 or not torch.equal(x["f"],y["f"][:,:-1]):
            raise ValueError("Expanded history changed initial ordinary sources, actions or public state")
        if any(not torch.equal(x[k],y[k]) for k in ("mask","ids","hero","turn","action","lane","rank")):
            raise ValueError("Different actor input or real sampled action")
        f = y["f"]
        active = f[:,-1]>0
        if torch.any(active & ((f[:,10]*6).round()<2)) or torch.any(active & ((f[:,0]*20).round()>10)):
            raise ValueError("Out-of-scope operation history")
        observed = {}
        for role in ROLES:
            model,_,aux = model_at(cat,s,role,START)
            m = history.guide(model,aux,y,priors,role=="conditional",key,True)
            if m["draws"]<16 or m["prior_gradient"]<=0:
                raise ValueError("Insufficient real mapped operations or disconnected history head")
            observed[role] = m
        checks[s] = dict(roots=len(rows),cost=cost,previous_recognized=int(active.sum()),arms=observed,
                         max_initial_logprob_error=float((x["lp"]-y["lp"]).abs().max()))
    store.freeze(OUT/"engineering.json",checks)


def train(eng,field,cat,priors):
    models = {}
    for i in range(START+1,END+1):
        for s in base.KEYS:
            key = base.KEYS[s]+128*i
            for role in ROLES:
                if base.paused():
                    return
                dest = receipt(s,role,i)
                if dest.exists():
                    continue
                if (s,role) not in models:
                    models[s,role] = model_at(cat,s,role,i-1)
                model,opt,aux = models[s,role]
                start = time.monotonic()
                rows,cost,data = history.play(eng,field,model,key,32,True,s)
                if i==START+1 and rows!=c.read_gz(long_run.receipt(s,i).with_suffix(".json.gz")):
                    raise ValueError("First 32 normal terminal paths differ from original control")
                ppo = base.update(model,opt,data,key,32)
                guide = history.guide(model,aux,data,priors,role=="conditional",key,i<=LAST_GUIDED)
                del data
                path = RUN / str(s) / role / f"update-{i:04}.pt"
                store.durable(path, lambda fd:torch.save(dict(s=s,i=i,role=role,next_key=key+128,
                    model=model.state_dict(),optimizer=opt.state_dict(),guidance_optimizer=aux.state_dict()),fd))
                tape = c.gzip_write(dest.with_suffix(".json.gz"),rows)
                store.freeze(dest,dict(s=s,i=i,role=role,key=key,seconds=time.monotonic()-start,
                    cost=cost,tape=tape,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),
                    absolute=mix.dev.score(rows),guidance=guide,**ppo))
                print(i,s,role,ppo["decisions"],guide["eligible"],guide["draws"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(receipt(s,role,END))["checkpoint"]
                                    for s in base.KEYS for role in ROLES})


def screen(eng,field,cat):
    runs = {}
    controls = mix.research.OUT/"recorded-close-v1/matched-field/original"
    for s in base.KEYS:
        for role,folder in (("parent",controls/f"parent-{s}"),("economic",controls/f"economic-{s}"),
                            ("start384",base.OUT/"dev-384"/str(s))):
            runs[f"{s}-{role}"] = [c.read_gz(folder/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
        for role in ("normal",*ROLES):
            name = f"{s}-{role}"
            blocks = runs[name] = []
            model = long_run.restore(cat,s,END)[0] if role=="normal" else model_at(cat,s,role,END)[0]
            for key in mix.DEV_BLOCKS:
                if base.paused():
                    return
                path = OUT/"dev"/name/f"{key}.json.gz"
                if not path.exists():
                    fn = base.play if role=="normal" else history.play
                    c.gzip_write(path,fn(eng,field,model,key,32,False,s)[0])
                blocks.append(c.read_gz(path))
    base.source_parity(runs)
    absolute={k:mix.dev.score(sum(blocks,[])) for k,blocks in runs.items()}
    pairs, own, ok = {}, [], []
    for s in base.KEYS:
        label=f"{s}-conditional"
        refs=[f"{t}-parent" for t in base.KEYS]+[f"{s}-{role}" for role in ("economic","start384","normal","marginal")]
        comp={ref:r.compare.compare(runs[label],runs[ref],False) for ref in refs}
        pairs[label]={ref:r.compare.interval(value) for ref,value in comp.items()}
        own.append(comp[f"{s}-parent"])
        score=absolute[label]
        ok.append(all(v[:,0].mean()>0 for v in comp.values()) and score["first"]>=1
                  and score["paid_then_buy_and_play_or_magnetize"]>=16)
    equal=r.compare.interval(np.mean(own,axis=0))
    store.freeze(OUT/"dev/results.json",dict(absolute=absolute,paired=pairs,equal_seed_own_parent=equal,
                 qualifies=bool(all(ok) and equal["estimate"][0]>=.10)))


def main(mode):
    register()
    if mode=="register":
        return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover():
        eng,bank,cat,_,ref=r.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        priorspec=mix.read(human.OUT/"priors.json")
        if tuple(priorspec["operation_order"])!=history.OPS:
            raise ValueError("Family indices differ")
        priors=tuple(torch.tensor(priorspec[k],dtype=torch.float32) for k in ("simple","conditional"))
        store.freeze(OUT/"inputs.json",dict(engine=eng.build_info()["source_hash"],filter=base.p.FILTER,
            bank=ref["replay_banks"]["warmstart"],starts={s:long_run.state_at(s,START) for s in base.KEYS},
            source_partition=human.digest(human.SOURCE/"prepared/train-rows.json")))
        if not (OUT/"engineering.json").exists():
            fixture(eng,field,cat,priors)
        if mode=="train":
            if not (OUT/"locked.json").exists():
                train(eng,field,cat,priors)
            if (OUT/"locked.json").exists() and all(long_run.receipt(s,END).exists() for s in base.KEYS):
                if not (OUT/"dev/results.json").exists():
                    screen(eng,field,cat)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","fixture","train"))
    main(cli.parse_args().mode)
