"""Expand reachable native recruit trajectories and independently qualify the resulting training starts."""
import argparse
import json
from pathlib import Path

import qualify_winning_starts37 as old
import train_hand_cycle37 as donors
from bgagent.library import inject

c,mix,np,study=old.c,old.mix,old.np,old.study
L,F=study.stage.L,old.suffix.fnd
OUT=mix.research.OUT/"reachable-warband-archive-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:610_431_000,29003:614_431_000}
BOUNDARIES=(7,9,11)
PATHS=("selected","uniform","greedy")
BLOCKS,ROOTS,FUTURES=8,8,4
FAMILY=np.digitize(np.arange(245),[1,2,3,4,5,6,7,L.A_BUY,L.A_SELL,L.A_ACTIVATE,L.A_CHOOSE,L.A_PLAY,L.A_MAGNETIZE,L.A_MOVE])


def key(*items):
    return F.keyed("reachable-warband-archive-v1",*items)


def packed(env,lane,filt,seats,obs):
    seal=c.seal_lane(env,lane,filt,seats)
    identity=c.lane_hash(seal)
    seal["sampler_rng_json"]=json.dumps(seal.pop("sampler_rng"),sort_keys=True)
    return dict(hash=identity,seal=seal,owned_hashes=[c.array_sha(obs[k][8*lane]) for k in ("features","cards","action_mask")])


def play(engine,field,net,expert,start,n,stop,specs=None):
    env=F.env_at(engine,n,start)
    if specs is None:
        native_ids=[c.orjson.loads(env.save(i))["game"]["seed"] for i in range(n)]
        seats=c.MappedSeats(env,field[0],list(range(n)),[start]*n)
        routes=[0]*n;seeds=[start]*n
    else:
        native_ids=[v["native"] for v,_,_,_ in specs]
        seats=c.MappedSeats(env,field[0],[v["seal"]["logical_hall"] for v,_,_,_ in specs],[future for _,_,future,_ in specs])
        routes=[m for _,m,_,_ in specs];seeds=[p for _,_,_,p in specs]
    filt=c.action_filter(net,env.n_slots)
    if specs is not None:
        for lane,(parent,_,future,_) in enumerate(specs):
            seal=old.unpack(parent)
            g=dict(seal["native"]["game"],rng={"s":[key("env",future,j) for j in range(4)]})
            fresh=dict(seal,native=dict(seal["native"],game=g),sampler_seed=future)
            F.fork.install(env,lane,fresh,seats,filt)
        state=env.observe()
        for lane,(parent,_,_,_) in enumerate(specs):
            if [c.array_sha(state[k][lane*8]) for k in ("features","cards","action_mask")]!=parent["owned_hashes"]:
                raise ValueError("New future changed an already visible recruitment decision")
    exposures=old.fork.track(seats,field[1])
    rng=[np.random.default_rng(s) for s in seeds]
    live=np.ones(n,bool);nodes=[{} for _ in range(n)]
    tapes=[[] for _ in range(n)];paid=np.zeros(n,int)
    for _ in range(4000):
        if stop:
            state=env.observe()
            turn=np.rint(20*state["features"][::8,0]).astype(int)
            for i in np.flatnonzero(live&state["ready"][::8]&(turn>=stop)):
                node=packed(env,int(i),filt,seats,state)
                if turn[i]!=stop or any(v is not None and v[1]>=stop for v in node["seal"]["sampler_done"]):
                    raise ValueError("A stage boundary was captured after its opponent draw")
                nodes[i]=node;live[i]=False
        if not live.any():
            break
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            mask,raw=c.policy_scores(net,obs,own,filt)
            lanes=own//8;f=obs["features"][own]
            score=expert(f,obs["cards"][own],raw,lanes)
            choices=score.argmax(1)
            for j,lane in enumerate(lanes):
                mode=routes[lane];greedy=int(choices[j])
                if mode:
                    q=score[j].astype(float)/(.5 if mode==1 else 1.)
                    if mode==3:
                        q[FAMILY!=FAMILY[greedy]]=-np.inf
                    p=np.exp(q-q.max());p/=p.sum()
                    choices[j]=rng[lane].choice(len(p),p=p)
                a=int(choices[j])
                if not mask[j,a]:
                    raise ValueError("An archive trajectory chose an illegal action")
                paid[lane]+=int(a==L.A_UPGRADE and f[j,11]>0)
                tapes[lane].append([round(20*float(f[j,0])),a,greedy])
            moves[own]=choices;filt.record(own,choices)
        done,info=c.step(env,live,moves,obs)
        for i in done:
            nodes[i]=dict(rank=int(info["placement"][8*i]))
    if live.any() or not all(nodes):
        raise ValueError("Incomplete course expansion")
    for i,node in enumerate(nodes):
        parent=specs[i][0] if specs else {}
        node.update(native=native_ids[i],paid=int(paid[i])+parent.get("paid",0),
            tape=parent.get("tape",[])+tapes[i],sources=parent.get("sources",[])+[list(x) for x in sorted(exposures[i])],
            route=routes[i],policy_key=seeds[i])
    return nodes


class ReferenceBattles:
    def __init__(self,engine,field):
        self.engine=engine
        self.neutral=c.orjson.dumps(c.orjson.loads(F.env_at(engine,1,610431997).save(0))["game"]["players"])
        self.pool={}
        for turn in BOUNDARIES:
            group={}
            for row,src in zip(field[0][turn-1],field[1][turn-1],strict=True):
                group.setdefault(src,[]).append(row)
            if len(group)<4:
                raise ValueError("Too few independent source lineups")
            self.pool[turn]=group

    def score(self,row,turn):
        if "rank" in row:
            return dict(priority=1.01 if row["rank"]==1 else -row["rank"]/10,terminal=row["rank"],trials=[])
        g=dict(row["seal"]["native"]["game"])
        own=g["players"][0];neutral=c.orjson.loads(self.neutral)
        for blank,actual in zip(neutral,g["players"],strict=True):
            blank.update(alive=actual["alive"],pending=[])
        neutral[0]=own
        g.update(players=neutral,last_combats=[])
        rng=np.random.default_rng(key("reference-battles",row["native"],turn))
        pool=self.pool[turn];receipts=[]
        for src in rng.choice(list(pool),4,replace=False).tolist():
            idx=int(rng.integers(len(pool[src])));g["seed"]=int(rng.integers(1,2**62))
            g["players"][1]=c.orjson.loads(self.neutral)[1]
            g["players"][1].update(alive=True,pending=[])
            inject(g,1,pool[src][idx],scale=1.)
            game=self.engine.Game.from_json(c.orjson.dumps(g).decode())
            trials=c.orjson.loads(game.debug('{"cmd":"combat_preview","a":0,"b":1,"n":3,"details":true}'))["trials"]
            if len(trials)!=3 or any(v["truncated"] for v in trials):
                raise ValueError("Incomplete state-priority battles")
            receipts.append(dict(source=src,row=idx,seed=g["seed"],wins=[v["winner"] for v in trials]))
        wins=[v for rec in receipts for v in rec["wins"]]
        eq=(wins.count(0)+.5*wins.count(2))/len(wins)
        vitality=np.clip((own["health"]+own["armor"])/40,0,1)
        return dict(priority=float(.70*eq+.30*vitality),projected_equity=eq,vitality=float(vitality),trials=receipts)


def compact(v):
    return {k:x for k,x in v.items() if k not in ("seal","sources","tape")}


def lineage(node):
    events=c.orjson.dumps([node["paid"],node["tape"],node["sources"]])
    return node["hash"],c.hashlib.sha256(events).hexdigest()


def generate(engine,field,net,expert,s,number,nroots=ROOTS):
    start=KEYS[s]+64*number
    roots=play(engine,field,net,expert,start,nroots,5)
    groups={kind:list(roots) for kind in PATHS}
    reference=ReferenceBattles(engine,field)
    ledger=[]
    for end in BOUNDARIES:
        specs=[];positions={}
        for kind in PATHS:
            for lane,node in enumerate(groups[kind]):
                if "rank" in node:
                    continue
                identity=lineage(node)
                if identity not in positions:
                    positions[identity]=len(specs)
                    for mode in range(4):
                        future=key("expand-env",node["native"],end)
                        choice=key("expand-act",node["native"],end,mode)
                        specs.append((node,mode,future,choice))
        if not specs:
            break
        children=play(engine,field,net,expert,key("batch",start,end),len(specs),end,specs)
        priorities=[reference.score(v,end) for v in children]
        for kind in PATHS:
            for lane,node in enumerate(groups[kind]):
                if "rank" in node:
                    continue
                j=positions[lineage(node)]
                options=priorities[j:j+4]
                choice=(int(np.argmax([x["priority"] for x in options])) if kind=="selected" else
                    int(np.random.default_rng(key("uniform",node["native"],end)).integers(4)) if kind=="uniform" else 0)
                ledger.append(dict(kind=kind,lane=lane,turn=end,parent=node["hash"],choice=choice,priorities=options,
                    children=[dict(**compact(v),actions=v["tape"][len(node["tape"]):],source_draws=v["sources"][len(node["sources"]):])
                              for v in children[j:j+4]],shared_environment_key=specs[j][2]))
                groups[kind][lane]=children[j+choice]
    archive=RUN/str(s)/f"block-{number:02d}.json.gz"
    c.gzip_write(archive,dict(groups=groups,root_ids=[x["native"] for x in roots],key=start))
    return dict(archive=str(archive),sha256=study.train.sha(archive),key=start,stage_log=ledger)


def independent(engine,field,net,expert,record):
    path=Path(record["archive"]);study.train.old.expect_sha(path,record["sha256"])
    archive=c.read_gz(path);specs=[];refs=[];rows=[]
    for kind in PATHS:
        for lane,node in enumerate(archive["groups"][kind]):
            for rep in range(FUTURES):
                future=key("qualification-env",node["native"],rep)
                act=key("qualification-policy",node["native"],rep)
                row=dict(kind=kind,root=node["native"],lane=lane,rep=rep,already_terminal="rank" in node,
                    paid_before=node["paid"],start_hash=node.get("hash"),future=future,policy_key=act)
                rows.append(row)
                if "rank" in node:
                    row["rank"]=node["rank"]
                else:
                    specs.append((node,1,future,act));refs.append(row)
    if specs:
        finals=play(engine,field,net,expert,key("qualification-batch",record["key"]),len(specs),None,specs)
        for row,node,spec in zip(refs,finals,specs,strict=True):
            row.update(rank=node["rank"],suffix_paid=node["paid"]-row["paid_before"],
                       suffix_actions=len(node["tape"])-len(spec[0]["tape"]),
                       suffix_sources=node["sources"][len(spec[0]["sources"]):])
    if len(rows)!=len(archive["root_ids"])*len(PATHS)*FUTURES or not all(1<=x["rank"]<=8 for x in rows):
        raise ValueError("Incomplete independent archive continuation")
    same={}
    for row in rows:
        if row["start_hash"] is not None:
            k=(row["start_hash"],row["future"],row["policy_key"])
            trace=(row["rank"],row["suffix_paid"],row["suffix_actions"],row["suffix_sources"])
            if same.setdefault(k,trace)!=trace:
                raise ValueError("The same archived state and future had inconsistent outcomes")
    return rows


def summarize(rows):
    by={};deltas={}
    for s,records in rows.items():
        roots=sorted({v["root"] for v in records})
        if len(roots)!=ROOTS*BLOCKS:
            raise ValueError("Root independence violated")
        by[s]={};scores={}
        for name in PATHS:
            keyed={(v["root"],v["rep"]):v for v in records if v["kind"]==name}
            arr=np.array([[keyed[k,i]["rank"] for i in range(FUTURES)] for k in roots])
            wins={v["root"] for v in keyed.values() if not v["already_terminal"] and v["paid_before"] and v["rank"]==1}
            firsts=sum(not v["already_terminal"] and v["paid_before"] and v["rank"]==1 for v in keyed.values())
            scores[name]=arr.mean(1)
            by[s][name]=dict(rank=float(arr.mean()),first=int((arr==1).sum()),top4=int((arr<=4).sum()),eighth=int((arr==8).sum()),
                qualifying_firsts=firsts,distinct_paid_first_roots=len(wins),live_paid_starts=len({v["root"] for v in keyed.values() if not v["already_terminal"] and v["paid_before"]}),
                already_terminal_roots=len({v["root"] for v in keyed.values() if v["already_terminal"]}))
        deltas[s]={k:scores[k]-scores["selected"] for k in ("uniform","greedy")}
    rand=np.random.default_rng(61206451);summary={}
    for k in ("uniform","greedy"):
        draws=np.stack([rand.choice(v[k],(10000,len(v[k]))).mean(1) for v in deltas.values()]).mean(0)
        summary[k]=dict(by_seed={s:float(v[k].mean()) for s,v in deltas.items()},
            mean=float(np.mean([v[k].mean() for v in deltas.values()])),interval=np.quantile(draws,[.025,.975]).tolist())
    enough=all(by[s]["selected"]["distinct_paid_first_roots"]>=5 and
               by[s]["selected"]["qualifying_firsts"]/(ROOTS*BLOCKS*FUTURES)>=.04 for s in by)
    enough=enough and all(min(x["by_seed"].values())>0 and x["mean"]>=.20 and x["interval"][0]>0 for x in summary.values())
    return dict(absolute=by,root_equal_contrasts=summary,eligible_for_winning_course=bool(enough))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        head=mix.read(study.donor.HEAD)
        study.store.freeze(OUT/"protocol.json",dict(driver=study.train.sha(Path(__file__)),native=engine.build_info()["source_hash"],
            bank=ref["replay_banks"]["warmstart"],initial={s:study.train.sha(study.opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            frozen_head=head,seeds=KEYS,blocks=BLOCKS,roots=ROOTS,stages=BOUNDARIES,futures=FUTURES,
            rationale="Historical naturally reached top-two starts had only 2.6% firsts on independent suffixes. Actively grow instead of retrospectively looking for already-winning records. At each of three two-turn stages expand four legal multi-step policies on the same environment and recorded draw streams. Greedy economic, stochastic economic at .5, stochastic at 1, or greedy family with entity and position exploration at 1. Rank reached states by .70 projected actual native combat equity on four other turn-matched training lineups (3 native trials each) plus .30 remaining life/armor capped at 40. No reward for tavern tier. Nonwinning pre-boundary terminals rank below live starts; already completed firsts rank above. Select ties by original route order, compare simultaneously to a route drawn uniformly in advance and always using the original greedy route. Reuse identical parent expansions within a root.",
            independence="Current native player state and training-only reference battles are used for archive selection. Paths include favorable realized earlier shops and battles. This is a way of constructing reachable curriculum starts, not a deployable search policy or an action-value label. Refresh actual future/recorded draws per stage and again for four independent economic-policy suffixes from turn 11. Current public shop stays fixed. Same source IDs can recur throughout this fixed 185-source library. All original roots and premature deaths remain. Compare root-averaged ranks, bootstrap independently within each of two training seeds. Log selected native archives privately, public action/source traces and hashes for recovery.",
            gate="Per seed at least five distinct live, paid, T11 selected starts yield first in a new future; such firsts at least 4% of ALL scheduled suffix slots. Selected state arm must also have positive rank gain over both uniform and greedy in both seeds, equally weighted combined point >=.20 and lower fixed-bank root 95% bound >0 vs each. Only qualifies training from the archive. No inference-time hidden state, no completion of stage 5/6 from these data."))
        if mode=="register":
            return
        study.donor.torch.set_num_threads(1);study.donor.torch.cuda.set_per_process_memory_fraction(.22)
        study.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda")
        experts=donors.experts(catalog,raw);all_rows={s:[] for s in KEYS}
        if mode=="smoke":
            record=generate(engine,field,net,experts[19001],19001,501,2)
            outcomes=independent(engine,field,net,experts[19001],record)
            if set(v["turn"] for v in record["stage_log"])!=set(BOUNDARIES):
                raise ValueError("Engineering roots did not exercise each stage")
            c.gzip_write(OUT/"engineering-trajectories.json.gz",dict(record=record,followup=outcomes))
            study.store.freeze(OUT/"engineering.json",dict(roots=2,terminal_slots=len(outcomes),
                stages=sorted({v["turn"] for v in record["stage_log"]}),protocol=study.train.sha(OUT/"protocol.json")))
            return
        if mix.read(OUT/"engineering.json")["protocol"]!=study.train.sha(OUT/"protocol.json"):
            raise ValueError("Archive smoke did not use current protocol")
        for i in range(BLOCKS):
            for s in KEYS:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                file=OUT/str(s)/f"expansion-{i:02d}.json.gz"
                if not file.exists():
                    c.gzip_write(file,generate(engine,field,net,experts[s],s,i))
                check=OUT/str(s)/f"continuations-{i:02d}.json.gz"
                if not check.exists():
                    c.gzip_write(check,independent(engine,field,net,experts[s],c.read_gz(file)))
                all_rows[s].extend(c.read_gz(check))
                print(s,i,"completed root expansion and independent follow-up",flush=True)
        study.store.freeze(OUT/"results.json",summarize(all_rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["register","smoke","train"])
    main(parser.parse_args().mode)
