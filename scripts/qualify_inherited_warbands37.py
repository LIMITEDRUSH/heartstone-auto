"""Measure late-game operating and winning opportunities after a training-only recorded-board handoff."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import train_reachable_warbands37 as archive
from bgagent.library import inject

c,np,mix,study=archive.c,archive.np,archive.mix,archive.study
OUT=mix.research.OUT/"inherited-warband-course-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:371_739_000,29003:375_739_000}
BLOCKS,N,REPS=8,8,3
ARMS=("natural","inherited","passive")


def key(*parts):
    return archive.F.keyed("inherited-warband-course-v1",*parts)


def replace_board(game,entry,normals):
    # Return actual holdings and charge new ordinary holdings, without generating sell,
    # acquisition, battlecry or triple events. Generated special cards carry no pool debt.
    edited=c.orjson.loads(c.orjson.dumps(game))
    own=edited["players"][0];counts=edited["pool"]["counts"];universe=set(edited["universe"]);changes=Counter()
    for unit in own["board"]:
        if unit["pool_copies"]:
            for card,k in (unit.get("pool_parts") or [(normals[unit["card"]],unit["pool_copies"])]):
                counts[card]+=k;changes[card]+=k
    inject(edited,0,dict(board=entry["board"],tier=own["tier"],stats={},counters=own["counters"]),hand=False)
    for unit in own["board"]:
        card=normals[unit["card"]]
        copies=(3 if unit["golden"] else 1) if card in universe else 0
        if copies>counts[card]:return None
        counts[card]-=copies;changes[card]-=copies;unit["pool_copies"]=copies
        if unit.get("pool_parts"):raise ValueError("Unexpected archive pool provenance")
    if any(a-b!=changes[i] for i,(a,b) in enumerate(zip(counts,game["pool"]["counts"],strict=True))):
        raise ValueError("Synthetic board broke native pool accounting")
    if any(own[k]!=v for k,v in game["players"][0].items() if k!="board"):
        raise ValueError("Edited owner fields outside the board")
    return edited


def build(engine,field,net,parent,indexes,normals):
    if "rank" in parent:return parent,dict(reason="finished before handoff")
    seal=archive.old.unpack(parent);g=seal["native"]["game"];own=g["players"][0];t=g["turn"]
    if own["pending"] or own.get("revert_golden") or own.get("cube_sources"):
        return parent,dict(reason="pending choice or entity-bound owner effect")
    pool,order=field;group=defaultdict(list)
    for i,entry in enumerate(pool[t-1]):
        b=entry["board"]
        if not 4<=len(b)<=7 or any(m["races"] and not m["races"]&g["lobby_races"] for m in b):continue
        if any(m["card"] not in indexes or m["combat_only"] or m["destroyed"] for m in b):continue
        group[order[t-1][i]].append((i,entry["strength"]))
    if not group:return parent,dict(reason="no tribe-compatible recorded roster")
    sources=sorted(group);medians=np.array([np.median([v for _,v in group[src]]) for src in sources])
    eligible=[src for src,strength in zip(sources,medians,strict=True) if strength>=np.median(medians)]
    rng=np.random.default_rng(key("incoming",parent["native"],t))
    src=eligible[int(rng.integers(len(eligible)))];i=group[src][int(rng.integers(len(group[src])))][0]
    entry=pool[t-1][i];edited=replace_board(g,entry,normals)
    if edited is None:return parent,dict(reason="insufficient ordinary pool copies",source=src,row=i)
    fork=dict(seal,native=dict(seal["native"],game=edited))
    env=archive.F.env_at(engine,1,key("carrier",parent["native"]));filt=c.action_filter(net,env.n_slots)
    seats=c.MappedSeats(env,pool,[seal["logical_hall"]],[seal["sampler_seed"]])
    archive.F.fork.install(env,0,fork,seats,filt)
    node=dict(parent,**archive.packed(env,0,filt,seats,env.observe()))
    return node,dict(source=src,row=i,donor_turn=t-1,eligible_source_count=len(eligible),reason="installed",
        donor_body=entry["strength"],old_body=sum(m["atk"]+m["hp"] for m in own["board"]),
        native=parent["native"],natural_hash=parent["hash"],inherited_hash=node["hash"])


class Close:
    def __init__(self,expert):
        self.expert=expert

    def __call__(self,f,ids,logits,lanes):
        scores=self.expert(f,ids,logits,lanes)
        legal=np.isfinite(scores[:,archive.L.A_END])
        scores[legal,archive.L.A_END]=scores[legal].max(1)+1
        return scores


def block(engine,field,net,expert,s,i,n,ids,normal):
    t=10 if i%2==0 else 11
    start=KEYS[s]+64*i
    natural=archive.play(engine,field,net,expert,start,n,t)
    synthetic=[];register=[]
    for v in natural:
        node,rec=build(engine,field,net,v,ids,normal)
        synthetic.append(node);register.append(rec)
    recfile=RUN/str(s)/f"states-{i:03d}.json.gz"
    c.gzip_write(recfile,dict(natural=natural,inherited=synthetic))
    rows=[]
    for arm in ARMS:
        nodes=natural if arm=="natural" else synthetic
        play=expert if arm!="passive" else Close(expert)
        specs=[];live=[];fallback=[];others=[]
        for lane,node in enumerate(nodes):
            for rep in range(REPS):
                stream=key("future",node["native"],rep);act=key("action",node["native"],rep)
                row=dict(lane=lane,rep=rep,turn=t,native=node["native"],arm=arm,source=register[lane].get("source"),
                    installed=register[lane]["reason"]=="installed",prefix_paid=node["paid"],future=stream,action_key=act)
                rows.append(row)
                if "rank" in node:
                    row.update(rank=node["rank"],previously_finished=True);continue
                passive=arm=="passive" and row["installed"]
                item=(node,0 if passive else 1,stream,act)
                if arm=="passive" and not passive:
                    fallback.append(item);others.append(row)
                else:
                    specs.append(item);live.append(row)
        for subset,target,rule in ((specs,live,play),(fallback,others,expert)):
            if not subset:continue
            ends=archive.play(engine,field,net,rule,key("suffix-batch",s,i,arm),len(subset),None,subset)
            for row,end,(node,_,_,_) in zip(target,ends,subset,strict=True):
                row.update(rank=end["rank"],previously_finished=False,actions=end["tape"][len(node["tape"]):],
                    sources=end["sources"][len(node["sources"]):],suffix_paid=end["paid"]-node["paid"])
    if len(rows)!=n*3*REPS:raise ValueError("Missing curriculum qualification outcomes")
    return dict(key=start,register=register,rows=rows,archive=str(recfile),archive_sha=study.train.sha(recfile))


def summarize(items):
    by={};delta={a:[] for a in ("natural","passive")}
    for s,parts in items.items():
        rows=[x for p in parts for x in p["rows"]]
        by[s]={};ranks={}
        for arm in ARMS:
            rr=[x for x in rows if x["arm"]==arm];pairs={(x["native"],x["rep"]):x for x in rr}
            roots=sorted({x["native"] for x in rr})
            if len(roots)!=N*BLOCKS or len(pairs)!=len(roots)*REPS:raise ValueError("Duplicate or missing scheduled root")
            ranks[arm]=np.array([[pairs[h,j]["rank"] for j in range(REPS)] for h in roots])
            a=ranks[arm];wins=[x for x in rr if x["rank"]==1 and x["installed"] and x["prefix_paid"]]
            by[s][arm]=dict(rank=float(a.mean()),first=int((a==1).sum()),top4=int((a<=4).sum()),eighth=int((a==8).sum()),
                qualifying_first=len(wins),distinct_paid_first_roots=len({x["native"] for x in wins}),
                installed_roots=len({x["native"] for x in rr if x["installed"]}),
                distinct_donors=len({x["source"] for x in rr if x["installed"]}))
        for arm in delta:delta[arm].append((ranks[arm]-ranks["inherited"]).mean(1))
    pooled={};rng=np.random.default_rng(510143)
    for arm,values in delta.items():
        boots=np.stack([rng.choice(v,(8000,len(v))).mean(1) for v in values])
        pooled[arm]=dict(by_seed=[float(v.mean()) for v in values],gain=float(np.mean(values)),ci95=np.quantile(boots.mean(0),[.025,.975]).tolist())
    check=all(x["inherited"]["distinct_paid_first_roots"]>=5 and x["inherited"]["qualifying_first"]>=.04*N*BLOCKS*REPS
        and x["inherited"]["distinct_donors"]>=8 for x in by.values())
    p=pooled["passive"]
    return dict(absolute=by,paired=pooled,eligible=bool(check and min(p["by_seed"])>0 and p["gain"]>=.20 and p["ci95"][0]>0))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        head=mix.read(study.donor.HEAD)
        protocol=OUT/"qualification-protocol-v2.json"
        study.store.freeze(protocol,dict(code=study.train.sha(Path(__file__)),baseline=study.train.sha(archive.OUT/"protocol.json"),
            previous=study.train.sha(OUT/"qualification-protocol.json"),engineering_change="All four original T9 engineering arrivals had the mandatory timewarp prompt; transplantation rejects pending states. Before formal outcomes change the early boundary to ordinary T10 and preserve T11 and all qualification criteria. Original engineering states-200 retained.",
            engine=engine.build_info()["source_hash"],source_bank=ref["replay_banks"]["warmstart"],head=head,keys=KEYS,roots=N*BLOCKS,
            design="After reachable trajectory expansions provided few crowns, test a distinct explicitly synthetic late-start curriculum. Preschedule alternating T10/T11 normal cold arrivals including deaths. For a live root uniformly choose a source among the top half of compatible source-level median strength at the preceding turn, then a random recorded board in that source. Require 4–7 non-combat-only implemented minions compatible with native lobby tribes. Fresh entity IDs, repaid departing pool holdings; debit ordinary incoming copies, special generated cards have zero pool copies. Retain all native owned costs, hand, shop, effects, HP, tier, other seats and action filter. A board reconstructed from reported combat-start stats is a curriculum intervention, not a human continuation or proven normal reachable state.",
            rejection="Current pending/known entity-bound owner effects, source unsupported, or insufficient native pool stock produce a logged natural fallback in all arms, never replace roots or redraw donors. Register every attempted opening and paid history. Source reuse allowed within the original 185, in training only.",
            comparison="At every scheduled root and three previously unused RNG and opponent futures: original naturally reached board with ordinary stochastic economic actions, synthetic board with the same stochastic policy, synthetic board simply ends each recruit when legal and uses economic argmax for required choices. Preserve pre-boundary deaths; failed installations use identical ordinary actor in all arms. No donor statistics or archive selection at deployment.",
            gate="Per seed >=5 distinct actually-paid installed roots with a new first and >=4% such firsts of all 192 scheduled slots, >=8 distinct installed donors. Active inherited must beat passive in both seed estimates, pooled root-equal gain >=.20 and lower stratified root 95% >0; report natural arm separately. Qualification only establishes operating-sensitive training exposure. Failure stops this specific curriculum."))
        if mode=="register":return
        study.donor.torch.set_num_threads(1);study.donor.torch.cuda.set_per_process_memory_fraction(.18)
        study.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda")
        experts=archive.donors.experts(catalog,raw)
        normals={v["cid"]:catalog.by_id.get(v["normal_id"],v)["cid"] for v in catalog.cards.values()}
        ids={v["cid"] for v in catalog.cards.values() if v["implemented"]}
        if mode=="smoke":
            b=block(engine,field,net,experts[19001],19001,202,4,ids,normals)
            if not any(v["reason"]=="installed" for v in b["register"]):raise ValueError("No engineered board installed")
            c.gzip_write(OUT/"engineering.json.gz",b)
            study.store.freeze(OUT/"engineering.json",dict(protocol=study.train.sha(protocol),roots=4,slots=len(b["rows"]),
                installed=sum(v["reason"]=="installed" for v in b["register"])));return
        if mix.read(OUT/"engineering.json")["protocol"]!=study.train.sha(protocol):raise ValueError("Missing engineering fixture")
        items={s:[] for s in KEYS}
        for i in range(BLOCKS):
            for s in KEYS:
                if (mix.research.RUN/"pause.requested").exists():return
                path=OUT/str(s)/f"block-{i:02d}.json.gz"
                if not path.exists():c.gzip_write(path,block(engine,field,net,experts[s],s,i,N,ids,normals))
                items[s].append(c.read_gz(path));print(s,i,"completed",flush=True)
        study.store.freeze(OUT/"qualification.json",summarize(items))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["register","smoke","qualify"])
    main(parser.parse_args().mode)
