"""Two rounds of fitted policy improvement with native counterfactual shop retention."""
import argparse
from pathlib import Path

import shop_carry_policy37 as shop
import measure_donor_investment37 as forks
import train_hero_operations37 as hero

d, L, np = shop.d, shop.L, shop.np
r, c, mix, store = d.r, d.c, d.mix, d.store
F = forks.gate.fnd
OUT = mix.research.OUT/"shop-carry-iteration-v1"
KEYS = {19001:163_419_000,29003:167_419_000}
N, BLOCKS, FUTURES = 24, 48, 2
FRESH = tuple(171_419_000+64*i for i in range(8))


def paused():
    return (mix.research.RUN/"pause.requested").exists()


def collect(engine,field,net,expert,market,prior,key,n):
    env = F.env_at(engine,n,key)
    seats = c.MappedSeats(env,field[0],list(range(n)),[key]*n)
    exposed = forks.track(seats,field[1])
    filt = c.action_filter(net,env.n_slots)
    actor = shop.Policy(expert,market,n,"shop",prior)
    live = np.ones(n,bool)
    target = (np.arange(n)+key//64) % 7 + 4
    ids = [c.orjson.loads(env.save(i))["game"]["seed"] for i in range(n)]
    if len(set(ids))!=n:
        raise ValueError("Nonindependent native starts")
    roster = [dict(native=k,assigned_turn=int(t),eligible=False,reason="not reached") for k,t in zip(ids,target)]
    roots = []
    for _ in range(4000):
        obs,own,moves = c.observation(env,seats,live)
        if len(own):
            lanes = own//8
            f, cards = obs["features"][own],obs["cards"][own]
            _,raw = c.policy_scores(net,obs,own,filt)
            base = expert(f,cards,raw,lanes)
            turn = np.rint(20*f[:,0]).astype(int)
            here = turn==target[lanes]
            eligible = shop.Policy.eligible(f,base) & here & (actor.last[lanes]!=turn)
            for j in np.flatnonzero(here):
                roster[lanes[j]]["reason"] = "no eligible discretionary END on assigned turn"
            for j in np.flatnonzero(eligible):
                lane = int(lanes[j])
                seal = c.seal_lane(env,lane,filt,seats)
                x,y = market.context(f[j],cards[j],actor.paid[lane])
                p = roster[lane]
                p.update(eligible=True,reason="eligible",paid_before=bool(actor.paid[lane]),simple=x.tolist(),
                         rich=y.tolist(),root_hash=c.lane_hash(seal),prefix_draws=sorted(exposed[lane]),
                         public=[c.array_sha(obs[k][own[j]]) for k in ("features","cards","action_mask")])
                roots.append((p,seal))
            skip = eligible | (turn>target[lanes])
            live[lanes[skip]] = False
            keep = np.flatnonzero(~skip)
            if len(keep):
                acts = actor.decide(f[keep],cards[keep],base[keep],lanes[keep]).argmax(1)
                moves[own[keep]]=acts
                filt.record(own[keep],acts)
        if not live.any():
            break
        c.step(env,live,moves,obs)
    if live.any():
        raise ValueError("Scheduled shop root watchdog")
    return roster,roots


def simulate(engine,field,net,expert,market,prior,key,roots):
    specs = [(p,seal,k,a) for p,seal in roots for k in range(FUTURES) for a in (0,1)]
    if not specs:
        return []
    n = len(specs)
    env = F.env_at(engine,n,key)
    futures = [F.keyed("shop-carry-future-v1",key,p["native"],k) for p,_,k,_ in specs]
    seats = c.MappedSeats(env,field[0],[seal["logical_hall"] for _,seal,_,_ in specs],futures)
    filt = c.action_filter(net,env.n_slots)
    actor = shop.Policy(expert,market,n,"shop",prior)
    records = []
    original_slots = []
    for lane,((p,seal,k,a),future) in enumerate(zip(specs,futures,strict=True)):
        game = dict(seal["native"]["game"],rng={"s":[F.keyed("shop-carry-rng-v1",future,j) for j in range(4)]})
        fork = dict(seal,native=dict(seal["native"],game=game),sampler_seed=future)
        digest = F.fork.install(env,lane,fork,seats,filt)
        original_slots.append({m["sid"] for m in game["players"][0]["shop"]})
        records.append(dict(native=p["native"],turn=p["assigned_turn"],future=future,rep=k,
                       keep=a,root=p["root_hash"],fork=digest,next_shop=None,kept_purchases=0,first_actions=[]))
        actor.paid[lane] = p["paid_before"]
        actor.last[lane] = p["assigned_turn"]
    for a,b in zip(records[::2],records[1::2],strict=True):
        if a["fork"]!=b["fork"] or a["future"]!=b["future"]:
            raise ValueError("Unpaired shop future")
    exposures = forks.track(seats,field[1])
    initial = env.observe()
    for lane,(p,_,_,_) in enumerate(specs):
        if [c.array_sha(initial[k][8*lane]) for k in ("features","cards","action_mask")]!=p["public"]:
            raise ValueError("Changed public root on fresh future")
    live = np.ones(n,bool)
    first = np.ones(n,bool)
    root_turn=np.asarray([v["turn"] for v in records])
    for _ in range(4000):
        obs,own,moves = c.observation(env,seats,live)
        if len(own):
            lanes = own//8
            f, cards = obs["features"][own],obs["cards"][own]
            mask,raw = c.policy_scores(net,obs,own,filt)
            base = expert(f,cards,raw,lanes)
            t=np.rint(20*f[:,0]).astype(int)
            acts=base.argmax(1)
            subsequent=np.flatnonzero(~first[lanes])
            if len(subsequent):
                acts[subsequent]=actor.decide(f[subsequent],cards[subsequent],base[subsequent],lanes[subsequent]).argmax(1)
            for j in np.flatnonzero(first[lanes]):
                lane=int(lanes[j])
                if not shop.Policy.eligible(f[j:j+1],base[j:j+1])[0]:
                    raise ValueError("Resumed actor lost elective boundary")
                a = L.A_FREEZE if records[lane]["keep"] else L.A_END
                acts[j] = a
                if a==L.A_FREEZE:
                    actor.pending_end[lane]=t[j]
                first[lane]=False
            for j in np.flatnonzero(t<=root_turn[lanes]+1):
                lane=int(lanes[j]); rec=records[lane]; a=int(acts[j])
                if len(rec["first_actions"])<16:
                    rec["first_actions"].append([int(t[j]),a])
                if t[j]==root_turn[lane]+1:
                    if rec["next_shop"] is None:
                        # IDs in this engineering outcome never enter the controlling policy.
                        actual=c.orjson.loads(env.save(lane))["game"]["players"][0]["shop"]
                        rec["next_shop"]=dict(size=len(actual),old_slots=sum(m["sid"] in original_slots[lane] for m in actual),
                                            marked_kept=sum(bool(m["kept"]) for m in actual))
                    if L.A_BUY<=a<L.A_SELL:
                        sh=f[j,slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
                        rec["kept_purchases"]+=int(sh[a-L.A_BUY,7]>0)
            if not mask[np.arange(len(acts)),acts].all():
                raise ValueError("Illegal intervention")
            moves[own]=acts
            filt.record(own,acts)
        done,info=c.step(env,live,moves,obs)
        for lane in done:
            records[lane].update(rank=int(info["placement"][8*lane]),future_draws=sorted(exposures[lane]))
        if not live.any():
            break
    if live.any() or first.any() or any(not 1<=v["rank"]<=8 for v in records):
        raise ValueError("Incomplete paired terminal")
    return records


def panel(engine,field,net,expert,market,prior,key,n):
    roster,roots=collect(engine,field,net,expert,market,prior,key,n)
    rows=simulate(engine,field,net,expert,market,prior,key,roots)
    if len(rows)!=len(roots)*FUTURES*2:
        raise ValueError("Unbalanced alternatives")
    return dict(key=key,roster=roster,rows=rows)


def samples(blocks):
    seen=set()
    for b in blocks:
        by={}
        for row in b["rows"]:
            by.setdefault(row["native"],[]).append(row)
        for p in b["roster"]:
            if p["native"] in seen:
                raise ValueError("Repeated origin")
            seen.add(p["native"])
            if p["eligible"]:
                a=sorted(by[p["native"]],key=lambda v:(v["rep"],v["keep"]))
                if [(v["rep"],v["keep"]) for v in a]!=[(k,j) for k in range(FUTURES) for j in (0,1)]:
                    raise ValueError("Missing or duplicated comparison")
                ranks=np.array([v["rank"] for v in a]).reshape(FUTURES,2)
                yield p,ranks


def fit(blocks,role):
    x,y=[],[]
    for p,ranks in samples(blocks):
        x.append(p["simple" if role=="summary" else "rich"])
        u=-ranks+2.1*(ranks==1)
        y.append(np.mean(u[:,1]-u[:,0]))
    x,y=np.asarray(x),np.asarray(y)
    if len(x)<50:
        raise ValueError("Insufficient paired markets")
    penalty=np.full(x.shape[1],12.)
    penalty[0]=2.
    w=np.linalg.solve(x.T@x+np.diag(penalty),x.T@y)
    return dict(weights=w.tolist(),roots=len(y),mean_utility_gain=float(y.mean()))


def held(blocks,weights):
    gains=[]
    for p,ranks in samples(blocks):
        base,keep=ranks.mean(0)
        rich=shop.margin(weights["shop"]["weights"],p["rich"])>.05
        simple=shop.margin(weights["summary"]["weights"],p["simple"])>.05
        gains.append([base-keep,(base-keep)*simple,(base-keep)*rich,rich,simple])
    vals=np.asarray(gains)
    return dict(assigned=sum(len(b["roster"]) for b in blocks),paired_roots=len(vals),
                columns=["always_freeze_rank_gain","summary_gain","shop_gain","shop_freeze_rate","summary_freeze_rate"],
                estimate=vals.mean(0).tolist(),scope="Conditional on reaching the assigned discretionary market; averaged over both presampled futures within origin.")


def evaluate(engine,field,net,parents,experts,market,weights):
    runs={}; usage={}
    for s,(p,h) in parents.items():
        r.train.old.expect_sha(p,h)
        parent=c.load_policy(p,"cuda")
        for role in ("parent","economic","summary","shop"):
            label=f"{s}-{role}"; blocks=[]
            for key in FRESH:
                if paused():return
                file=OUT/"normal"/label/f"{key}.json.gz"
                if not file.exists():
                    actor=None if role=="parent" else shop.Policy(experts[s],market,32,role,weights[s][role]["weights"] if role in weights[s] else None)
                    *_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else net,key,32,actor,trace=True,source_order=field[1])
                    if actor is not None:
                        for i,row in enumerate(rows):
                            row.update(carry_events=actor.events[i],carry_opportunities=int(actor.opportunities[i]),
                                       carry_freezes=int(actor.freezes[i]),kept_buys=int(actor.kept_buys[i]))
                    c.gzip_write(file,rows)
                blocks.append(c.read_gz(file))
            runs[label]=blocks
            if role!="parent":
                rows=sum(blocks,[])
                usage[label]=dict(eligible=sum(x["carry_opportunities"]>0 for x in rows),changed=sum(x["carry_freezes"]>0 for x in rows),
                                  freezes=sum(x["carry_freezes"] for x in rows),next_turn_bought_kept=sum(x["kept_buys"] for x in rows))
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={};allowed={}
    for role in ("summary","shop"):
        ok=[];gains=[]
        for s in parents:
            label=f"{s}-{role}"
            refs=[f"{j}-parent" for j in parents]+[f"{s}-economic",f"{s}-"+("summary" if role=="shop" else "shop")]
            paired[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
            v=paired[label];gain=v[f"{s}-parent"]["estimate"][0]
            gains.append(gain)
            ok.append(gain>0 and v[f"{s}-economic"]["estimate"][0]>0 and usage[label]["changed"]>=24 and
                      usage[label]["next_turn_bought_kept"]>=8 and absolute[label]["paid_games"]>0 and
                      (role=="summary" or v[f"{s}-summary"]["estimate"][0]>0))
        allowed[role]=bool(all(ok) and np.mean(gains)>=.10)
    store.freeze(OUT/"normal"/"results.json",dict(absolute=absolute,usage=usage,paired=paired,eligible_for_40=allowed))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(code={p.name:r.train.sha(p) for p in (Path(__file__),Path(shop.__file__),Path(forks.__file__),Path(mix.games.__file__))},
            seeds=KEYS,phases=2,blocks=BLOCKS,halls=N,futures=FUTURES,fresh=FRESH,groups=groups,
            bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],donor=head,
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},parents={s:h for s,(_,h) in parents.items()},
            hypothesis="After current resource decisions are completed, the free next-turn shop redraw may discard valuable visible offers. Compare retaining the current market versus ordinary END as a multi-turn inventory choice, with autonomous subsequent shopping and investment. Older freeze/undo and upgrade-route trials did not estimate this market-conditional value or iterate the learned continuation.",
            training="Each new normal start has exactly one assigned T4..10 in fixed round-robin order. At first voluntary economic END with native/effective FREEZE legal, currently unfrozen nonempty visible shop, full original action filter: capture. No outcome, rarity, payment or candidate-score filter, missed assigned turns retained. Fork END vs FREEZE followed by END at next ordinary decision of same turn (if still present), rekey game and future source draws; two common fresh futures per matched alternative, play to full learner terminal. Opponents already drawn before the boundary remain shared. No additional shop lookahead, training-born opponent or RNG information enters the actor.",
            iteration="Phase 1 uses original Gen24 before/after root. Phase 2 collects distinct roots under the previous fitted shop policy and uses exactly that same previous policy in both continuations. Stage-local equal-root ridge on mean (-rank +2.1 first) difference, penalty 12 and intercept 2, equal training data/budget for summary and market-aware heads. Both select freeze only above predicted +.05 and otherwise keep original operation. On deployment eligible every T4..10; buying from kept stock and positive-price upgrades are ordinary economic choices. The per-card kept flag checks actual buys; original native shop IDs are engineering-only.",
            assessment="36 training and 12 reserved blocks per phase and seed (every 4th reserved). Fit both weights before reading reserved returns. 2 stages always, held comparisons descriptive only. Always evaluate final phase on preassigned 256 fresh fixed-bank normal openings with both 6M parents and both economic starts. To enter 40-source development require rank gains vs own parent and actual economic start positive in both, seed mean over parent >=.10; >=24 changed halls and >=8 successful next-turn purchases of kept slots in each, both autonomously paying. Rich additionally beats summary in both. Matched normal rank, first, top4, eighth and root intervals. No sealed access; final formal standards unchanged."))
        if mode=="register":return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.22)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda")
        experts=d.controls.experts(cat,raw);market=shop.Market(cat)
        eng=OUT/"engineering.json"
        if not eng.exists():
            report={}
            for s in parents:
                b=panel(engine,fields[0],net,experts[s],market,None,KEYS[s]-128,8)
                captures=[v for v in b["roster"] if v["eligible"]]
                stay=[v for v in b["rows"] if v["keep"] and v["next_shop"]]
                if len(captures)<2 or not any(v["next_shop"]["old_slots"]>0 for v in stay):
                    raise ValueError("No actual same-slot next-turn retention in fixture")
                c.gzip_write(OUT/str(s)/"engineering.json.gz",b)
                report[s]=dict(attempted=len(b["roster"]),captured=len(captures),terminals=len(b["rows"]),
                               next_turn_with_retained_slots=sum(v["next_shop"]["old_slots"]>0 for v in stay),
                               purchases_of_kept_slot=sum(v["kept_purchases"] for v in stay))
            store.freeze(eng,report)
        if mode=="engineering":return
        previous={s:None for s in parents}
        for phase in (1,2):
            folder=OUT/f"phase-{phase}"
            for i in range(BLOCKS):
                for s in parents:
                    if paused():return
                    dest=folder/str(s)/f"block-{i:03d}.json.gz"
                    if not dest.exists():
                        selected=hero.field_for(i)
                        key=KEYS[s]+(phase-1)*500000+i*64
                        b=panel(engine,fields[selected],net,experts[s],market,previous[s],key,N)
                        c.gzip_write(dest,dict(field=selected,**b))
                        print("phase",phase,s,i,"origins",len(b["roster"]),"paired terminals",len(b["rows"]),flush=True)
            weights={}
            for s in parents:
                train=[c.read_gz(folder/str(s)/f"block-{i:03d}.json.gz") for i in range(BLOCKS) if i%4!=3]
                weights[s]={role:fit(train,role) for role in ("shop","summary")}
            store.freeze(folder/"locked.json",weights)
            summary={}
            for s in parents:
                reserved=[c.read_gz(folder/str(s)/f"block-{i:03d}.json.gz") for i in range(BLOCKS) if i%4==3]
                summary[s]=held(reserved,weights[s])
            store.freeze(folder/"held.json",summary)
            previous={s:weights[s]["shop"]["weights"] for s in parents}
        evaluate(engine,fields[0],net,parents,experts,market,weights)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","train"))
    main(parser.parse_args().mode)
