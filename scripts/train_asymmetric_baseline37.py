"""Train two public-only recruit policies with matched public or centralized return baselines."""
import argparse
from pathlib import Path

import qualify_private_critic37 as qualification
import train_survival_credit37 as common

p, c, r, mix, store = common.p, common.c, common.r, common.mix, common.store
np, torch, L = p.np, p.torch, p.L
OUT = mix.research.OUT / "asymmetric-baseline-ppo-v1"
RUN = mix.research.RUN.parent / OUT.name
KEYS = {19001:168_921_000, 29003:171_921_000}
FRESH = tuple(176_921_000 + 64*i for i in range(8))
ROLES = ("public", "central")
UPDATES, DRAWS, BATCH = 128, 8192, 512


def predictor(weights, role, turn, common_features, privileged):
    z = np.array(common_features + (privileged if role == "central" else [0.]*len(privileged)))
    x = np.r_[1., z, z*z]
    matrix = weights[role].reshape(len(qualification.TURNS), len(x))
    u = np.clip(x @ matrix[qualification.TURNS.index(turn)], -8., 1.1)
    return float((u + 4.5) / 4)


def collect(engine, field, net, expert, model, key, n, role, weights):
    env = common.tree.F.env_at(engine, n, key)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    filt = c.action_filter(net, env.n_slots)
    rng = [np.random.default_rng(np.random.SeedSequence([key,i,0,193])) for i in range(n)]
    actor = p.Scores(expert, model, n, capture=True)
    games = [dict(native_seed=c.orjson.loads(env.save(i))["game"]["seed"], actions=[], anchors=[],
                  placements_known=False, paid=[], free=[]) for i in range(n)]
    columns = {k:[] for k in ("f","ids","ref","action","lp","value","lane","anchored")}
    live = np.ones(n, bool)
    for step in range(1,4001):
        obs, own, moves = c.observation(env, seats, live)
        if len(own):
            mask, base = c.policy_scores(net, obs, own, filt)
            f, ids, lanes = obs["features"][own], obs["cards"][own], own//8
            z = actor(f, ids, base, lanes)
            for j,lane in enumerate(lanes):
                i = int(lane)
                g = games[i]
                turn = int(round(20*f[j,0]))
                record = actor.buffer[i].pop()
                if record is not None and turn in qualification.TURNS and f[j,L.F["pending"][0]]>0:
                    if not g["anchors"] or g["anchors"][-1]["turn"]!=turn:
                        public, private = qualification.fields(obs, int(own[j]))
                        # Both scalar control variates are logged pre-action for paired diagnostics.
                        # Only the declared role's scalar enters its advantage. Neither enters logits.
                        values = {k:predictor(weights,k,turn,public,private) for k in ROLES}
                        g["anchors"].append(dict(turn=turn, index=len(g["actions"]), **values))
                score = z[j].astype(float)/.5
                a = int((score+rng[i].gumbel(size=L.N_ACTIONS)).argmax())
                moves[own[j]] = a
                if not mask[j,a]:raise ValueError("Unreachable sampled choice")
                if a==L.A_UPGRADE:
                    fee = int(round(f[j,11]*10))
                    g["paid" if fee>0 else "free"].append([len(g["actions"]),turn,fee])
                g["actions"].append(a)
                if record is None:continue
                visible,cards,ref,_,v = record
                anchor = g["anchors"][-1] if g["anchors"] else None
                use = anchor is not None and 0<=turn-anchor["turn"]<=1
                score -= score.max()
                lp = np.float32(score[a] - np.log(np.exp(score).sum()))
                for name,value in zip(columns,(visible,cards,ref,np.int64(a),lp,
                        np.float32(anchor[role] if use else v),i,use),strict=True):
                    columns[name].append(value)
            filt.record(own,moves[own])
        done,info = c.step(env,live,moves,obs)
        for lane in done:
            i = int(lane)
            games[i].update(placement=int(info["placement"][8*i]), placements_known=True, sources=seats.exposures[i])
        if not live.any():break
    if live.any() or any(not g["placements_known"] or not g["sources"] for g in games):
        raise ValueError("Unfinished training episode or missing source exposure")
    data = {k:np.asarray(v) for k,v in columns.items()}
    rank = np.array([g["placement"] for g in games])
    data["target"] = np.eye(8,dtype=np.float32)[rank[data.pop("lane")]-1]
    flags = data.pop("anchored")
    coverage = dict(origins=n, eligible=len(flags), anchored=int(flags.sum()), physical_steps=n*step,
                    batch_calls=step, anchors=sum(len(g["anchors"]) for g in games))
    return data,games,coverage


def load(cat,s,role,i):
    torch.manual_seed(s)
    model = p.Actor(cat).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.0005)
    if i:
        row = mix.read(OUT/str(s)/role/f"update-{i:03d}.json")
        src = Path(row["checkpoint"]["path"])
        r.train.old.expect_sha(src,row["checkpoint"]["sha256"])
        blob = torch.load(src,map_location="cuda",weights_only=True)
        if (blob["i"],blob["s"],blob["role"],blob["next_key"])!=(i,s,role,KEYS[s]+256*(i+1)):
            raise ValueError("Inconsistent checkpoint")
        model.load_state_dict(blob["weights"])
        opt.load_state_dict(blob["optimizer"])
    return model,opt


def engineering(engine,field,net,cat,experts,weights):
    proof = {}
    for s in KEYS:
        key = KEYS[s]-512
        model,opt = load(cat,s,"public",0)
        model.eval()
        data,rows,cost = collect(engine,field,net,experts[s],model,key,16,"public",weights[s])
        central,check,_ = collect(engine,field,net,experts[s],model,key,16,"central",weights[s])
        if rows!=check or any(not np.array_equal(a,central[k]) for k,a in data.items() if k!="value"):
            raise ValueError("Changing value access changed initial actor, targets, native plays or draws")
        delta = np.abs(central["value"]-data["value"])
        if not np.any(delta>1.e-5) or not np.any(delta==0):
            raise ValueError("Missing differentiated or unanchored training examples")
        reference = common.tree.data.Sample(experts[s],key,16,0)
        _,_,ordinary = mix.games.rollout(engine,field[0],net,key,16,reference,trace=True,source_order=field[1])
        if any(any(a[k]!=b[k] for k in ("actions","placement","sources","native_seed")) for a,b in zip(rows,ordinary,strict=True)):
            raise ValueError("Original Gen24 stochastic path changed")
        ix = np.random.default_rng(key).permutation(len(delta))[:BATCH]
        before = model.global_head.weight.detach().clone()
        err,_ = p.solve(model,opt,central,ix,1.)
        moved = float((model.global_head.weight.detach()-before).abs().sum())
        if err>.0005 or moved<=0:raise ValueError("Log probability mismatch or actor received no gradient")
        proof[s] = dict(**cost,identical_native_trajectories=len(rows), changed_baselines=int((delta>1.e-5).sum()),
                        preupdate_max=err,actor_weight_movement=moved)
    store.freeze(OUT/"engineering.json",proof)


def update(engine,field,net,expert,model,opt,key,role,weights):
    model.eval()
    samples=[];panels=[];coverage=[]
    for j in range(2):
        values,rows,receipt = collect(engine,field,net,expert,model,key+64*j,32,role,weights)
        samples.append(values); panels.extend(rows); coverage.append(receipt)
    if len({g["native_seed"] for g in panels})!=64:raise ValueError("Repeated native lobby")
    data = {k:np.concatenate([part[k] for part in samples]) for k in samples[0]}
    del values,samples
    mass = np.ones(len(data["action"]))
    indices = p.systematic(mass,DRAWS,np.random.default_rng(key)).reshape(-1,BATCH)
    scale = len(mass)/(len(panels)*150)
    error = max(p.solve(model,None,data,ix,scale)[0] for ix in indices)
    if error>.0005:raise ValueError(f"Stored policy probability mismatch {error}")
    model.train()
    loss = [p.solve(model,opt,data,ix,scale)[1] for ix in indices]
    return panels,dict(coverage=coverage,eligible=len(mass),draws=DRAWS,unique_draws=len(np.unique(indices)),
            paid_games=sum(bool(g["paid"]) for g in panels),first=sum(g["placement"]==1 for g in panels),
            losses=np.mean(loss,axis=0).tolist(),preupdate_max=error)


def evaluate(engine,field,net,cat,parents,experts):
    runs = {}
    for s,(path,sha) in parents.items():
        r.train.old.expect_sha(path,sha)
        parent = c.load_policy(path,"cuda")
        for role in ("parent","economic",*ROLES):
            if role in ROLES:
                model,_ = load(cat,s,role,UPDATES)
                model.eval()
            blocks=[]
            for key in FRESH:
                if common.paused():return
                dest = OUT/"normal"/f"{s}-{role}"/f"{key}.json.gz"
                if not dest.exists():
                    actor = p.Scores(experts[s],model,32) if role in ROLES else experts[s] if role=="economic" else None
                    _,_,rows = mix.games.rollout(engine,field[0],parent if role=="parent" else net,
                        key,32,actor,trace=True,source_order=field[1])
                    c.gzip_write(dest,rows)
                blocks.append(c.read_gz(dest))
            runs[f"{s}-{role}"]=blocks
    absolute = {k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={};gate=[];gains=[]
    for s in parents:
        for role in ROLES:
            label=f"{s}-{role}";refs=[f"{t}-parent" for t in parents]+[f"{s}-economic"]
            if role=="central":refs.append(f"{s}-public")
            paired[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
            if role=="central":
                v=absolute[label];gains.append(paired[label][f"{s}-parent"]["estimate"][0])
                gate.append(all(x["estimate"][0]>0 for x in paired[label].values()) and v["first"]>=1
                    and v["first"]>=absolute[f"{s}-public"]["first"] and v["paid_then_buy_and_play_or_magnetize"]>=16)
    store.freeze(OUT/"normal/results.json",dict(absolute=absolute,paired=paired,qualifies=bool(all(gate) and np.mean(gains)>=.10)))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if not mix.read(qualification.OUT/"results.json")["qualifies"]:raise ValueError("Missing predictor qualification")
        engine,bank,cat,parents,ref = r.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        field = mix.fields(bank,raw)[0][0]
        head = mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(files={x.name:r.train.sha(x) for x in (Path(__file__),Path(p.__file__),
                    Path(qualification.__file__),Path(p.base.__file__),Path(mix.games.__file__))},
            qualified=r.train.sha(qualification.OUT/"results.json"),ridge=r.train.sha(qualification.OUT/"locked.json"),
            engine=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],head=head,
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},
            original={s:v[1] for s,v in parents.items()},keys=KEYS,fresh=FRESH,roles=ROLES,updates=UPDATES,
            design="Each seed starts at its own Gen24. Ordinary complete 185-source training-library games, matched openings and counter-derived sampling streams in both roles. A zero residual public entity actor and separate public rank head. No extra state ever passed to the actor. Each seed/role 128 updates, 64 normal roots/update, 8192 randomized draws in sixteen batches of 512. Rank-only outcome plus 2.1 first bonus. Log all placements. No tier or mechanic action reward.",
            advantage="At first regular sampled nonsingleton at turns 6,8,10,12, score using the locked seed-specific ridge fit. Public sees public board history; central additionally sees pre-action live rival warband summaries. Both scalar predictions are computed before sampling the action. Transform raw utility with (4.5+u)/4. Carry that baseline through the anchor turn and the next, including prompts. Before a fresh anchor or after expiry use the pre-update public rank head. Carrying to other decisions is an untested generalization of the anchor noise result. MC actor return always uses this episode's actual terminal utility. Regression weights fixed across all updates. Same trainable public rank loss for both arms throughout.",
            optimizer="Full legal filtered sampling T=.5, deployed greedy. Per-root normalization in units of 150 decisions, PPO clip .15, auxiliary rank cross-entropy .20, KL to economic anchor .025, AdamW .00025, weight decay .0005, grad norm 1. Public actor data, logits, rewards and optimizer identical at initialization. No nuisance model or privileged data needed by the deployment scorer.",
            gate="Fixed endpoints on 256 identical fresh ordinary greedy starts, eight roles including both parent and economic models. Per seed central must beat both parents, own economic and matched public on mean rank; at least one first, at least as many firsts as public and >=16 paid-then-buy-and-deploy games. Mean paired own-parent gain >=.10 to open exposed 40-source development. Formal promotion, multiplicity and sealed gate remain separately frozen."))
        if mode=="register":return
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.30)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda")
        experts=common.tree.data.controls.experts(cat,raw)
        fitted=mix.read(qualification.OUT/"locked.json")
        weights={s:{k:np.asarray(fitted[str(s)][k])[:,0] for k in ROLES} for s in parents}
        with qualification.recover.deferred_opponent_discover():
            if not (OUT/"engineering.json").exists():engineering(engine,field,net,cat,experts,weights)
            if mode=="engineering":return
            for i in range(1,UPDATES+1):
                for s in parents:
                    for role in ROLES:
                        if common.paused():return
                        dest=OUT/str(s)/role/f"update-{i:03d}.json"
                        if dest.exists():continue
                        model,opt=load(cat,s,role,i-1)
                        key=KEYS[s]+256*i
                        rows,receipt=update(engine,field,net,experts[s],model,opt,key,role,weights[s])
                        ckpt=RUN/str(s)/role/dest.with_suffix(".pt").name
                        store.durable(ckpt,lambda fd:torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),
                                i=i,s=s,role=role,next_key=key+256),fd))
                        tape=c.gzip_write(dest.with_suffix(".json.gz"),rows)
                        store.freeze(dest,dict(i=i,s=s,role=role,key=key,checkpoint=dict(path=str(ckpt),
                            sha256=r.train.sha(ckpt)),tapes_sha=tape,**receipt))
                        print(i,s,role,receipt["eligible"],receipt["first"],flush=True)
            store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{UPDATES:03d}.json")["checkpoint"]
                         for s in parents for role in ROLES})
            if not (OUT/"normal/results.json").exists():evaluate(engine,field,net,cat,parents,experts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","train"))
    main(parser.parse_args().mode)
