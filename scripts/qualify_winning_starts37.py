"""Test whether legitimately reached post-investment starts still yield winning outcomes under new futures."""
from collections import defaultdict
from pathlib import Path
import argparse
import json

import check_recorded_close37 as data
import high_tier_suffix_cohort37 as suffix
import measure_donor_investment37 as fork

study,mix,c,np=data.study,data.mix,data.c,data.np
OUT=mix.research.OUT/"winning-starts-v1"
RUN=mix.research.RUN.parent/"winning-starts-v1"
KEY=suffix.fnd.keyed
SCHEDULE={"economic-stages-v1":60,"hand-cycle-v1":36}
TARGETS=(9,11)
REPS=3


def select(seed):
    archives=[]
    for name,stop in SCHEDULE.items():
        for i in range(1,stop+1):
            if not i%5:
                continue
            path=mix.research.OUT/name/str(seed)/f"block-{i:03d}.json.gz"
            block=c.read_gz(path)
            if block["partition"]!="fit":
                raise ValueError("Held-out block in training register")
            if block["field"]==0:
                archives.append((path,block))
    archives.sort(key=lambda p:KEY("curriculum-start-block",seed,p[1]["key"]))
    counts={t:0 for t in TARGETS};used=set();pairs=[];stats=[]
    for path,b in archives:
        cases=b["cases"]
        for t in TARGETS:
            if counts[t]>=16:
                continue
            order=sorted(range(len(cases)),key=lambda k:KEY("curriculum-start-lane",seed,b["key"],t,k))
            choices=[]
            for lane in order:
                row=cases[lane]
                if row["native"] in used:
                    continue
                good=[j for j,g in enumerate(row["games"]) if any(u["price"]>0 and u["turn"]<t for u in g["upgrades"])
                      and any(e["turn"]>=t for e in g["end_turn"])]
                if good:
                    good.sort(key=lambda j:KEY("curriculum-start-route",seed,b["key"],t,lane,j))
                    choices.append((lane,good))
            # Reserve one ordinary paid survivor without consulting its placement.
            if not choices:
                continue
            lc,arms=choices[0]
            wins=[(k,j) for k,opts in choices[1:] for j in opts if cases[k]["games"][j]["placement"]<=2]
            stats.append(dict(key=b["key"],turn=t,eligible_lanes=len(choices),eligible_positive_lanes=len({k for k,_ in wins})))
            if not wins:
                continue
            lp,jp=wins[0]
            rows=[]
            for role,lane,arm in (("ordinary",lc,arms[0]),("selected",lp,jp)):
                g=cases[lane]["games"][arm]
                used.add(g["native_seed"])
                rows.append(dict(role=role,lane=lane,arm=arm,native=g["native_seed"],old_rank=g["placement"]))
            pairs.append(dict(pair=len(pairs),turn=t,archive=str(path.relative_to(mix.research.OUT)),key=b["key"],rows=rows))
            counts[t]+=1
    return dict(pairs=pairs,counts=counts,available=stats,
                archive_hashes={str(p.relative_to(mix.research.OUT)):study.train.sha(p) for p,_ in archives})


def capture(engine,field,model,b,pairs):
    n=len(b["cases"]);key=b["key"]
    env=suffix.fnd.env_at(engine,n,key)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    filt=c.action_filter(model,env.n_slots)
    wanted={r["lane"]:(p,r) for p in pairs for r in p["rows"]}
    if len(wanted)!=2*len(pairs):
        raise ValueError("Repeated lane")
    live=np.array([i in wanted for i in range(n)]);cursor=np.zeros(n,int);captured={}
    for _ in range(4000):
        # Seal BEFORE this turn's replay boards are drawn, retaining the already visible own shop.
        initial=env.observe()
        for lane,(pair,record) in wanted.items():
            slot=lane*8
            if not live[lane] or not initial["ready"][slot] or lane in captured:
                continue
            if round(20*float(initial["features"][slot,0]))!=pair["turn"]:
                continue
            seal=c.seal_lane(env,lane,filt,seats)
            if any(v is not None and v[1]>=pair["turn"] for v in seal["sampler_done"]):
                raise ValueError("An opponent was already drawn for the target combat")
            if seal["native"]["game"]["seed"]!=record["native"]:
                raise ValueError("Wrong source opening")
            h=c.lane_hash(seal)
            seal["sampler_rng_json"]=json.dumps(seal.pop("sampler_rng"),sort_keys=True)
            captured[lane]=dict(pair=pair["pair"],turn=pair["turn"],role=record["role"],native=record["native"],
                seal=seal,hash=h,owned_hashes=[c.array_sha(initial[k][slot]) for k in ("features","cards","action_mask")],
                prior_decisions=int(cursor[lane]),original_rank=record["old_rank"],prefix_sources=list(seats.exposures[lane]))
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            masks=filt.apply(obs["features"][own],obs["action_mask"][own],own)
            for j,slot in enumerate(own):
                lane=int(slot)//8; rec=wanted[lane][1]
                a=b["cases"][lane]["games"][rec["arm"]]["actions"][cursor[lane]]
                if not masks[j,a]:
                    raise ValueError("Original action fails filtered legality")
                acts[slot]=a;cursor[lane]+=1
            filt.record(own,acts[own])
        done,info=c.step(env,live,acts,obs)
        for lane in done:
            rec=wanted[lane][1]
            tape=b["cases"][lane]["games"][rec["arm"]]
            if len(tape["actions"])!=cursor[lane] or tape["placement"]!=int(info["placement"][8*lane]) or tape["sources"]!=seats.exposures[lane]:
                raise ValueError("Native replay did not reproduce the selected full training tape")
        if not live.any():
            if set(captured)!=set(wanted):
                raise ValueError("A frozen start was missing")
            return list(captured.values())
    raise ValueError("Incomplete reproduction")


def unpack(row):
    seal=dict(row["seal"])
    seal["sampler_rng"]=json.loads(seal.pop("sampler_rng_json"))
    if c.lane_hash(seal)!=row["hash"]:
        raise ValueError("Corrupt native training start")
    return seal


def simulate(engine,field,model,expert,roots,seed):
    specs=[(r,i) for r in roots for i in range(REPS)]
    n=len(specs)
    env=suffix.fnd.env_at(engine,n,KEY("qualified-starts-batch",seed,roots[0]["native"]))
    futures=[KEY("qualified-starts-future-v1",seed,r["native"],i) for r,i in specs]
    seats=c.MappedSeats(env,field[0],[r["seal"]["logical_hall"] for r,i in specs],futures)
    exposures=fork.track(seats,field[1])
    filt=c.action_filter(model,env.n_slots)
    stream=[np.random.default_rng(KEY("qualified-starts-policy",s)) for s in futures]
    for lane,((r,_),future) in enumerate(zip(specs,futures,strict=True)):
        s=unpack(r)
        game=dict(s["native"]["game"],rng={"s":[KEY("qualified-starts-game",future,j) for j in range(4)]})
        new=dict(s,native=dict(s["native"],game=game),sampler_seed=future)
        suffix.fnd.fork.install(env,lane,new,seats,filt)
    obs=env.observe()
    for lane,(r,_) in enumerate(specs):
        if [c.array_sha(obs[k][8*lane]) for k in ("features","cards","action_mask")]!=r["owned_hashes"]:
            raise ValueError("New future changed visible start before any new opponents were drawn")
    live=np.ones(n,bool);ranks=np.zeros(n,int);steps=np.zeros(n,int);paid=np.zeros(n,int)
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            _,logits=c.policy_scores(model,obs,own,filt)
            lanes=own//8
            f=obs["features"][own]
            scores=expert(f,obs["cards"][own],logits,lanes)/suffix.base.TEMPERATURE
            # Draw from the frozen economic starting policy, using a private independent policy stream.
            prob=np.exp(scores.astype(float)-scores.max(1,keepdims=True))
            prob/=prob.sum(1,keepdims=True)
            takes=np.array([stream[k].choice(prob.shape[1],p=row) for k,row in zip(lanes,prob,strict=True)])
            acts[own]=takes;filt.record(own,takes);steps[lanes]+=1;paid[lanes]+=(takes==study.stage.L.A_UPGRADE)&(f[:,11]>0)
        done,info=c.step(env,live,acts,obs);ranks[done]=info["placement"][done*8]
        if not live.any():
            if not all(any(t==r["turn"] for t,_,_ in seen) for (r,_),seen in zip(specs,exposures,strict=True)):
                raise ValueError("Missing fresh opponent draw on first resumed round")
            return [dict(native=r["native"],pair=r["pair"],turn=r["turn"],role=r["role"],rep=i,future=futures[j],
                placement=int(ranks[j]),decisions=int(steps[j]),paid=int(paid[j]),sources=sorted(exposures[j]))
                for j,(r,i) in enumerate(specs)]
    raise ValueError("Unfinished continuation")


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        head=mix.read(study.donor.HEAD)
        registers={s:select(s) for s in parents}
        eligible=all(all(v==16 for v in q["counts"].values()) for q in registers.values())
        study.store.freeze(OUT/"protocol.json",dict(code=study.train.sha(Path(__file__)),bank=ref["replay_banks"]["warmstart"],
            engine=engine.build_info()["source_hash"],backbone=head,temperature=suffix.base.TEMPERATURE,
            models={s:study.train.sha(study.opening.OUT/str(s)/"gen-024.json") for s in parents},
            timing=study.train.sha(study.opening.OUT/"training-source-timing.json"),composition=study.train.sha(study.donor.ANCHOR),
            roles="Existing first 60 stage and 36 cycling blocks, full 185-source mixed fields only, original fitting blocks only. Each seed and T9/T11 targets 16 pairs of distinct previously paid survivors. First choose a control without its rank, then a distinct start on an archive route that eventually achieved top two. At most two pairs per archive. No actor sees archive rank, selection role, source IDs or future. Starts at the first owned decision before this turn's opponent board is drawn, replay original complete tape and sources for validation.",
            hypothesis="Peer self-play generated many first-place samples but little sustainable gain over its starting policy on the recorded field. Guided high-tier starts increased three-plus decision coverage without reliable incremental rank gain. Test whether older successes contain native, reachable post-investment states that still convert on independent futures against the actual unrestricted seven recorded opponents. Existing positive-endpoint paths are used only to propose training starts; never copy actions or original terminal labels.",
            qualification="Resample native game RNG, replay opponents from the very first target round, and independent learner action sampling. Three new futures per start using the pre-existing untrained economic-residual deployment prior at training temperature, not the original outcome-selected action tapes. Compare selected vs ordinary in 32 archive-matched pairs per seed. Use block-cluster bootstrap within seed with shared archive weighting; point estimates give each root equal weight. Report prior history, actual rank, first/top2 and effective post-cutoff steps.",
            gate="Require all 128 unique starts and 384 complete futures. In each seed selected top2 rate >=.15 and >=.05 above its matched control; combined 95% lower bound for top2 difference >0; pooled selected first-rate >=.03 and each seed achieves first place on at least 3 distinct selected starts. Passing qualifies the initial-state distribution for a new training protocol only. No normal-start benefit claimed. No relaxation if scarce.",
            eligible=eligible,source_archives={s:r["archive_hashes"] for s,r in registers.items()}))
        study.store.freeze(OUT/"register.json",dict(eligible=eligible,seeds={s:{k:v for k,v in r.items() if k!="archive_hashes"} for s,r in registers.items()}))
        if mode=="register" or not eligible:
            return
        study.train.old.expect_sha(Path(head["path"]),head["sha256"])
        study.donor.torch.set_num_threads(1)
        if mode=="evaluate":
            study.donor.torch.cuda.set_per_process_memory_fraction(.18)
        net=c.load_policy(head["path"],"cuda" if mode=="evaluate" else "cpu")
        summaries={}
        for s,q in registers.items():
            files=defaultdict(list)
            for pair in q["pairs"]:
                files[pair["archive"]].append(pair)
            captures=[]
            for source,pairs in files.items():
                if (mix.research.RUN/"pause.requested").exists():
                    return
                p=RUN/str(s)/f"starts-{pairs[0]['key']}.json.gz"
                if not p.exists():
                    if mode=="evaluate":
                        raise ValueError("Source recovery incomplete")
                    c.gzip_write(p,capture(engine,field,net,c.read_gz(mix.research.OUT/source),pairs))
                captures.extend(c.read_gz(p))
            if len({r["native"] for r in captures})!=64:
                raise ValueError("Repeated or missing native starts")
            study.store.freeze(OUT/f"roots-{s}.json",dict(roots=[{k:v for k,v in r.items() if k!="seal"} for r in captures],
                files={p.name:study.train.sha(p) for p in sorted((RUN/str(s)).glob("starts-*.json.gz"))}))
            if mode=="capture":
                continue
            prior=study.donor.war.Composition(catalog,raw)
            expert=study.opening.econ.Economy(prior,mix.read(study.donor.ANCHOR)["weights"],
                mix.read(study.opening.OUT/"training-source-timing.json")["median_first_observed_turn"],
                mix.read(study.opening.OUT/str(s)/"gen-024.json")["params"])
            result=[]
            for k in range(0,len(captures),8):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                dest=OUT/str(s)/f"independent-{k:03d}.json.gz"
                if not dest.exists():
                    c.gzip_write(dest,simulate(engine,field,net,expert,captures[k:k+8],s))
                result.extend(c.read_gz(dest))
            summaries[s]=summarize(result,q["pairs"])
        if mode=="evaluate":
            rng=np.random.default_rng(88659751)
            draws=[]
            for s,v in summaries.items():
                clusters=list(v["cluster_deltas"].values())
                n=np.array([len(x) for x in clusters]);sums=np.array([sum(x) for x in clusters])
                ix=rng.integers(0,len(n),(10000,len(n)))
                draws.append(sums[ix].sum(1)/n[ix].sum(1))
            ci=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist()
            go=all(v["selected"]["top2"]>=.15 and v["top2_gain"]>=.05 and v["selected"]["first_roots"]>=3 for v in summaries.values())
            go=go and ci[0]>0 and np.mean([v["selected"]["first"] for v in summaries.values()])>=.03
            study.store.freeze(OUT/"results.json",dict(by_seed=summaries,equal_seed_top2_gain_95=ci,
                eligible_for_training=bool(go),normal_performance_games=0,training_updates=0))
            print("future qualification",bool(go),ci,flush=True)


def summarize(rows,pairs):
    if len({(r["native"],r["rep"]) for r in rows})!=64*REPS:
        raise ValueError("Missing or duplicated independent futures")
    summary={};groups=defaultdict(list)
    for role in ("selected","ordinary"):
        v=[r for r in rows if r["role"]==role]
        p=np.array([r["placement"] for r in v])
        summary[role]=dict(n=len(p),rank=float(p.mean()),first=float((p==1).mean()),top2=float((p<=2).mean()),
            top4=float((p<=4).mean()),eighth=float((p==8).mean()),first_roots=len({r["native"] for r in v if r["placement"]==1}),
            first_game_steps=sum(r["decisions"] for r in v if r["placement"]==1),steps=sum(r["decisions"] for r in v))
    for pair in pairs:
        v=[r for r in rows if r["pair"]==pair["pair"]]
        values=[np.mean([r["placement"]<=2 for r in v if r["role"]==role]) for role in ("selected","ordinary")]
        groups[pair["key"]].append(float(values[0]-values[1]))
    return dict(**summary,top2_gain=summary["selected"]["top2"]-summary["ordinary"]["top2"],cluster_deltas=dict(groups))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","capture","evaluate"))
    main(parser.parse_args().mode)
