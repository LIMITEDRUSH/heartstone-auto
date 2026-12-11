"""Train a stochastic recruit turn against its matched greedy continuation to true placement."""
from pathlib import Path
import time

import train_investment_gate37 as inv
import turn_credit_actor37 as actor

np, torch, c, dev, store, train = inv.np, inv.torch, inv.c, inv.dev, inv.store, inv.train
L, research, war, read = inv.L, dev.research, actor.war, inv.read
OUT = research.OUT / "turn-credit-v1"
RUN = research.RUN.parent / "turn-credit-v1"
SEEDS = {19001: 1_261_000_000, 29003: 1_271_000_000}
TURNS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1) * 2
COPIES, TEMP = 4, .65
CHECK = (16, 48, 128)
ANCHOR = war.OUT / "29003/gen-048.json"


def capture(engine, bank, model, rule, key, targets):
    n = len(targets)
    env = inv.fnd.env_at(engine, n, key)
    seats = c.MappedSeats(env, bank, list(range(n)), [key]*n)
    filt = c.action_filter(model, env.n_slots)
    live, roots = np.ones(n, bool), []
    while live.any():
        obs, own, actions = c.observation(env, seats, live)
        if len(own):
            lanes = own // 8
            f = obs["features"][own]
            turns = np.rint(f[:, 0]*20).astype(int)
            enroll = (turns == targets[lanes]) & (f[:, L.F["pending"][0]] > 0)
            skip = enroll | (turns > targets[lanes])
            for j in np.flatnonzero(enroll):
                lane = int(lanes[j])
                seal = c.seal_lane(env, lane, filt, seats)
                roots.append((lane, int(turns[j]), seal))
            live[lanes[skip]] = False
            idx = own[~skip]
            if len(idx):
                _, logits = c.policy_scores(model, obs, idx, filt)
                actions[idx] = rule(obs["features"][idx], obs["cards"][idx], logits, idx//8).argmax(1)
                filt.record(idx, actions[idx])
        if live.any():
            c.step(env, live, actions, obs)
    if not roots or len({s["native"]["game"]["seed"] for _, _, s in roots}) != len(roots):
        raise ValueError("No independent native turn roots")
    return roots


def collect(engine, bank, model, rule, key, roots):
    n = COPIES * len(roots)
    env = inv.fnd.env_at(engine, n, key+1000)
    keys = [inv.fnd.keyed("credit-future", key, lane) for lane, _, _ in roots]
    slots = [r for r in range(len(roots)) for _ in range(COPIES)]
    seats = c.MappedSeats(env, bank, [roots[r][2]["logical_hall"] for r in slots], [keys[r] for r in slots])
    filt = c.action_filter(model, env.n_slots)
    rows, traces = [], [[] for _ in slots]
    turns = np.array([roots[r][1] for r in slots])
    streams = [np.random.default_rng(np.random.SeedSequence([key, i])) for i in range(n)]
    for r, (lane, turn, seal) in enumerate(roots):
        future = keys[r]
        game = {**seal["native"]["game"], "rng":{"s":[inv.fnd.keyed("credit-native", future, j) for j in range(4)]}}
        fork = {**seal, "native":{**seal["native"], "game":game}, "sampler_seed":future}
        hashes = {inv.fnd.fork.install(env, r*COPIES+j, fork, seats, filt) for j in range(COPIES)}
        if len(hashes) != 1:
            raise ValueError("Grouped native rng or root differs")
        rows.append(dict(lane=lane,turn=turn,root=c.lane_hash(seal),native=game["seed"],future=future,
                         restored=hashes.pop()))
    live, ranks = np.ones(n, bool), np.zeros(n, int)
    steps = []
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        if len(own):
            lanes, f, ids = own//8, obs["features"][own], obs["cards"][own]
            _, logits = c.policy_scores(model, obs, own, filt)
            scores, (base, ix, legal_ids, x) = rule.score(f, ids, logits)
            a = scores.argmax(1)
            inside = np.rint(f[:, 0]*20).astype(int) == turns[lanes]
            for j in np.flatnonzero(inside):
                lane = int(lanes[j])
                if lane % COPIES:
                    support = ix == j
                    choices = legal_ids[support]
                    if len(choices) > 1:
                        z = scores[j, choices].astype(np.float64) / TEMP
                        z -= z.max()
                        prob = np.exp(z)
                        prob /= prob.sum()
                        picked = int(streams[lane].choice(len(prob), p=prob))
                        a[j] = choices[picked]
                        steps.append((lane, x[support], base[j, choices].copy(), np.log(prob[picked]), picked))
                traces[lane].append(int(a[j]))
            if not np.isfinite(logits[np.arange(len(a)), a]).all():
                raise ValueError("Sample selected an illegal recruit action")
            actions[own] = a
            filt.record(own, a)
        done, info = c.step(env, live, actions, obs)
        ranks[done] = info["placement"][done*8]
        if not live.any():
            break
    if not np.all((ranks>=1)&(ranks<=8)) or not all(traces) or not steps:
        raise ValueError("Incomplete operating round comparison")
    for i,row in enumerate(rows):
        a = i*COPIES
        row.update(rank=ranks[a:a+COPIES].tolist(), prefix=traces[a:a+COPIES])
        for j in range(COPIES):
            for k in range(j):
                if row["prefix"][j]==row["prefix"][k] and row["rank"][j]!=row["rank"][k]:
                    raise ValueError("Equal recruit turns gave different matched greedy continuations")
    return steps, rows


def learn(network, optimizer, steps, rows):
    matrix = np.array([r["rank"] for r in rows])
    lanes, x, base, old, chosen = zip(*steps, strict=True)
    lane = np.asarray(lanes)
    other = (matrix.sum(1, keepdims=True)-matrix)/(COPIES-1)
    adv = torch.tensor(((other-matrix)/3.5).reshape(-1)[lane], dtype=torch.float32)
    pad = torch.nn.utils.rnn.pad_sequence
    xs = pad([torch.from_numpy(v) for v in x],batch_first=True)
    baseline = pad([torch.from_numpy(v) for v in base],batch_first=True,padding_value=-torch.inf)
    old = torch.tensor(old,dtype=torch.float32)
    chosen = torch.tensor(chosen)
    logs = []
    for epoch in range(2):
        lp = torch.log_softmax((baseline+network(xs))/TEMP, dim=1)[torch.arange(len(chosen)), chosen]
        diff = lp-old
        if epoch==0 and diff.detach().abs().max().item() > 3.e-4:
            raise ValueError("Sampled and recomputed policy probabilities disagree")
        ratio = diff.exp()
        utility = torch.minimum(ratio*adv,torch.clamp(ratio,.85,1.15)*adv)
        # Each root is equally weighted. Longer sequences contribute their log-probability sum.
        loss = -utility.sum() / (len(rows)*(COPIES-1))
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(),1.).item()
        if not np.isfinite([norm,loss.item()]).all():
            raise ValueError("Nonfinite turn policy gradient")
        optimizer.step()
        logs.append(dict(loss=loss.item(),grad_norm=norm,max_log_ratio=diff.detach().abs().max().item()))
    return dict(sampled_decisions=len(steps),sampled_turns=len(rows)*(COPIES-1),terminal_games=matrix.size,
                mean_greedy=float(matrix[:,0].mean()),mean_sampled=float(matrix[:,1:].mean()),optimizer=logs)


def evaluate(engine, bank, s, tag, model, rule):
    path=OUT/"dev"/f"{tag}-{s}"
    if (path/"metrics.json").exists():
        return True
    rows=[]
    for key in inv.fields.DEV_BLOCKS:
        if (research.RUN/"pause.requested").exists():
            return False
        file=path/f"{key}.json.gz"
        if not file.exists():
            _,_,data=inv.games.rollout(engine,bank,model,key,32,rule,trace=True)
            c.gzip_write(file,data)
        rows.extend(c.read_gz(file))
    stats=dev.score(rows)
    stats["vs_parent"]={}
    controls=[(f"parent-{k}",inv.fields.OUT/"dev"/f"parent-{k}") for k in SEEDS]
    if tag!="initial":
        controls.append((f"initial-{s}",OUT/"dev"/f"initial-{s}"))
    for label,d in controls:
        baseline=sum((c.read_gz(d/f"{key}.json.gz") for key in inv.fields.DEV_BLOCKS),[])
        if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in baseline]:
            raise ValueError("Unpaired cold start")
        delta=np.array([b["placement"]-a["placement"] for a,b in zip(rows,baseline,strict=True)])
        ci=np.quantile(np.random.default_rng(12618888).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
        stats["vs_parent"][label]=dict(gain=float(delta.mean()),fixed_bank_95=ci.tolist())
    store.freeze(path/"metrics.json",stats)
    print(s,tag,"normal starts",stats["rank"],"paid",stats["paid_games"],flush=True)
    return True


def main(smoke=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with research.run_lock(OUT):
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.24)
        engine,bank,catalog,parents,ref=train.field.inputs()
        raw=read(c.direct.pilot.DATA/"banks/train.json")
        prior=war.Composition(catalog,raw)
        pools,groups=inv.fields.fields(bank,raw)
        anchor=read(ANCHOR)["weights"]
        heads={s:read(dev.OUT.parent/f"weight-{s}-50000.json") for s in SEEDS}
        protocol=dict(seeds=SEEDS,anchor_sha=train.sha(ANCHOR),anchor_source="29003 composition generation 48, selected during development; one shared pretrained prior",
            heads=heads,parents={s:h for s,(_,h) in parents.items()},train_bank=ref["replay_banks"]["warmstart"],groups=groups,
            native=engine.build_info()["source_hash"],code={p.name:train.sha(p) for p in [Path(__file__),Path(actor.__file__),Path(war.__file__),Path(inv.games.__file__)]},
            objective="complete greedy normal prefix, sample all decisions of exactly one recruit turn and use same greedy continuation to terminal; raw-rank leave-one-out advantage vs greedy and other two sampled sibling turns",
            root_turns=TURNS,replicas=COPIES,temperature=TEMP,optimizer="Adam lr .003, two clipped .15 policy-gradient passes per complete root cohort, grad norm 1",
            checkpoints=CHECK,development=inv.fields.DEV_BLOCKS,screen="both paid, both positive versus matched original parents and mean >=.10 to enter 40-source development",
            scope="train only on training sources; natural cold full-field games for all development; unchanged support and rules; no manual demonstrations or first-place filtering")
        correction=OUT/"receipt-format-fix.json"
        if correction.exists():
            repair=read(correction)
            name=Path(__file__).name
            if protocol["code"][name]!=repair["fixed_code"] or train.sha(OUT/"protocol.json")!=repair["original_protocol"]:
                raise ValueError("Different code or protocol from the recorded receipt-format correction")
            protocol["code"][name]=repair["original_code"]
        store.freeze(OUT/"protocol.json",protocol)
        branches={}
        for s,head in heads.items():
            torch.manual_seed(s)
            train.old.expect_sha(Path(head["path"]),head["sha256"])
            model=c.load_policy(head["path"],"cuda")
            network=actor.Actor()
            opt=torch.optim.Adam(network.parameters(),lr=.003)
            rule=actor.RecruitPolicy(prior,anchor,network)
            branches[s]=model,rule,opt
            if smoke:
                key=1_282_100_000
                roots=capture(engine,bank,model,rule,key,np.asarray([2,5,8]))
                steps,rows=collect(engine,bank,model,rule,key,roots)
                old=[p.detach().clone() for p in network.parameters()]
                out=learn(network,opt,steps,rows)
                c.orjson.dumps(out)
                changed=any(not torch.equal(a,b) for a,b in zip(old,network.parameters(),strict=True))
                if not changed:
                    raise ValueError("No observed learning in native fixture")
                store.freeze(OUT/"native-smoke.json",dict(**out,changed=changed,seed=s,rows=rows))
                print("Native turn credit and optimizer verified",len(rows),flush=True)
                return
            if not evaluate(engine,bank,s,"initial",model,rule):
                return
        identity=train.sha(OUT/"protocol.json")
        for b in range(1,CHECK[-1]+1):
            for s,(model,rule,opt) in branches.items():
                if (research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder=OUT/str(s)
                record=folder/f"block-{b:03d}.json.gz"
                checkpoint=RUN/str(s)/f"block-{b:03d}.pt"
                if record.exists():
                    receipt=c.read_gz(record)
                    train.old.expect_sha(checkpoint,receipt["sha256"])
                    if receipt["protocol"]!=identity:
                        raise ValueError("Continuation contract changed")
                    blob=torch.load(checkpoint,weights_only=True,map_location="cpu")
                    rule.actor.load_state_dict(blob["actor"])
                    opt.load_state_dict(blob["optimizer"])
                else:
                    start=time.monotonic()
                    key=SEEDS[s]+10000*b
                    idx=0 if b%2 else 1+(b//2-1)%6
                    field=pools[idx][0]
                    targets=np.random.default_rng(key).permutation(TURNS)
                    roots=capture(engine,field,model,rule,key,targets)
                    steps,rows=collect(engine,field,model,rule,key,roots)
                    metrics=learn(rule.actor,opt,steps,rows)
                    store.durable(checkpoint,lambda f:torch.save(dict(actor=rule.actor.state_dict(),optimizer=opt.state_dict()),f))
                    c.gzip_write(record,dict(block=b,seed=s,start=key,field=idx,targets=targets.tolist(),rows=rows,metrics=metrics,
                                protocol=identity,sha256=train.sha(checkpoint),seconds=time.monotonic()-start))
                    print(s,b,"trained roots",len(rows),"decisions",metrics["sampled_decisions"],flush=True)
                if b in CHECK and not evaluate(engine,bank,s,b,model,rule):
                    return
        store.freeze(OUT/"completed.json",dict(seeds=list(SEEDS),blocks=CHECK[-1]))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args().smoke)
