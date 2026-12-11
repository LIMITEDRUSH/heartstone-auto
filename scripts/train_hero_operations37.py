"""Learn hero selection and later investment/operating choices from complete paired native returns."""
import argparse
import hashlib
from pathlib import Path

import train_recruit_advantages37 as economics

d,np,r,mix,c,store,L=economics.data,economics.np,economics.r,economics.mix,economics.c,economics.store,economics.L
OUT=mix.research.OUT/"hero-operations-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:521_739_000,29003:524_739_000}
N,BLOCKS=32,48
FIELD_SCHEDULE=(0,1,0,2,0,3,0,4,0,5,0,6)
ARMS=((0,0),(0,1),(1,0),(1,1))


def field_for(i):
    index=i//4 if i%4==3 else i-i//4
    return FIELD_SCHEDULE[index%len(FIELD_SCHEDULE)]


def expert(catalog,raw,seed,n):
    models=d.controls.experts(catalog,raw)
    model=models[seed]
    params=np.stack([mix.read(r.opening.OUT/str(seed)/f"gen-{k:03d}.json")["params"] for k in (24,72)])
    model.params=np.repeat(params[:1],n,axis=0)
    return model,params


def value(u,hero):
    return u["heroes"].get(str(int(hero)),0.)


def choose_hero(u,menu,default):
    diff=value(u,menu[1])-value(u,menu[0])
    return int(diff>0) if abs(diff)>1e-10 else default


def choose_operation(u,hero,x):
    adv=float(np.array(x)@np.array(u["context"]))+u["interaction"].get(str(int(hero)),0.)
    return int(adv>0)


class Policy:
    def __init__(self,model,params,n,hero,operation,weights=None):
        self.model=model;self.params=params;self.hero_rule=hero;self.op_rule=operation;self.weights=weights
        self.model.params=np.repeat(params[:1],n,axis=0)
        self.opening=[None]*n;self.nodes=[None]*n;self.steps=np.zeros(n,int)

    def __call__(self,f,ids,logits,lanes):
        hero=f[:,1]>.5;turns=np.rint(20*f[:,0]).astype(int)
        for j in np.flatnonzero((turns>=5)&~hero):
            lane=int(lanes[j])
            if self.nodes[lane] is not None:continue
            if turns[j]!=5:raise ValueError("Missed first learner decision of turn five")
            opened=self.opening[lane]
            if opened is None:raise ValueError("Missing opening decision")
            hero_id=opened["menu"][opened["chosen"]]
            x=economics.context(f[j:j+1])[0].tolist()
            route=self.op_rule if isinstance(self.op_rule,int) else choose_operation(self.weights,hero_id,x)
            self.model.params[lane]=self.params[route]
            self.nodes[lane]=dict(x=x,hero=hero_id,route=route,decision=int(self.steps[lane]),
                visible=c.array_sha(f[j]),offered=c.array_sha(ids[j]),legal=c.array_sha(np.isfinite(logits[j])))
        out=self.model(f,ids,logits,lanes)
        for j in np.flatnonzero(hero):
            lane=int(lanes[j]);legal=np.flatnonzero(np.isfinite(out[j]))
            if self.opening[lane] is not None or self.steps[lane]!=0 or legal.tolist()!=[L.A_CHOOSE,L.A_CHOOSE+1]:
                raise ValueError("Unexpected native opening menu")
            menu=ids[j,slice(*L.C["choice"])][:2].astype(int).tolist()
            if not all(menu) or menu[0]==menu[1]:raise ValueError("Hero offers lack public identities")
            default=int(out[j].argmax()-L.A_CHOOSE)
            h=(self.hero_rule if isinstance(self.hero_rule,int) else default if self.hero_rule=="default"
               else choose_hero(self.weights,menu,default))
            self.opening[lane]=dict(menu=menu,default=default,chosen=h)
            if h!=default:out[j,L.A_CHOOSE+h]=float(np.max(out[j]))+1
        self.steps[lanes]+=1
        return out


def collect(engine,field,fixed,model,params,key,count):
    panel=[]
    for hero,op in ARMS:
        actor=Policy(model,params,count,hero,op)
        *_,rows=mix.games.rollout(engine,field[0],fixed,key,count,actor,trace=True,source_order=field[1])
        for i,row in enumerate(rows):
            row.update(hero=actor.opening[i],operation=actor.nodes[i])
            if row["actions"][0]!=L.A_CHOOSE+hero or len(row["actions"])!=actor.steps[i] or not row["sources"]:
                raise ValueError("Accepted hero/terminal tape mismatch")
        panel.append(rows)
    for group in zip(*panel,strict=True):
        roots={(v["native_seed"],*v["hero"]["menu"],v["hero"]["default"]) for v in group}
        if len(roots)!=1:raise ValueError("The four interventions had different native openings")
        for left,right in (group[:2],group[2:]):
            p,q=left["operation"],right["operation"]
            if p is None or q is None:
                if p!=q or left!=right:raise ValueError("An unreached operating opportunity changed a game")
            elif (dict(p,route=1)!=q or left["actions"][:p["decision"]]!=right["actions"][:q["decision"]]):
                raise ValueError("Operating alternatives diverged before their common public handoff")
    return panel


def ridge(X,y,pen):
    return np.linalg.solve(X.T@X+np.diag(pen),X.T@y)


def learn(blocks):
    groups=[g for panel in blocks for g in zip(*panel,strict=True)]
    ids=sorted({v for g in groups for v in g[0]["hero"]["menu"]});n=len(ids);index={v:i for i,v in enumerate(ids)}
    duels=[];hreturn=[];context=[];routes=[]
    for g in groups:
        menu=g[0]["hero"]["menu"];y=np.array([-v["placement"]+2.1*(v["placement"]==1) for v in g])
        difference=np.zeros(n);difference[index[menu[1]]]=1;difference[index[menu[0]]]=-1
        duels.append(difference);hreturn.append(y[2:].mean()-y[:2].mean())
        for h in (0,1):
            node=g[2*h]["operation"]
            if node is None:continue
            one=np.zeros(n);one[index[node["hero"]]]=1
            context.append(np.r_[node["x"],one]);routes.append(y[2*h+1]-y[2*h])
    dim=len(economics.FEATURES);w=ridge(np.array(duels),np.array(hreturn),np.full(n,8.))
    op=ridge(np.array(context),np.array(routes),np.r_[.1,np.full(dim-1,20.),np.full(n,12.)])
    return dict(heroes={str(k):float(w[i]) for i,k in enumerate(ids)},context=op[:dim].tolist(),
                interaction={str(k):float(op[dim+i]) for i,k in enumerate(ids)},
                fit_roots=len(groups),operating_pairs=len(context))


POLICIES={"base24":("default",0),"base72_suffix":("default",1),"hero_only":("learned",0),
          "hero_fixed72":("learned",1),"operations_only":("default","learned"),"joint":("learned","learned")}


def assess(blocks,weights):
    runs={k:[] for k in POLICIES};operating=changed=0;opened=0
    for panel in blocks:
        by={k:[] for k in runs}
        for group in zip(*panel,strict=True):
            opening=group[0]["hero"]
            learned=choose_hero(weights,opening["menu"],opening["default"])
            changed+=int(learned!=opening["default"]);opened+=1
            for label,(hr,op) in POLICIES.items():
                h=opening["default"] if hr=="default" else learned
                root=group[2*h]["operation"]
                route=op if isinstance(op,int) else choose_operation(weights,root["hero"],root["x"]) if root else 0
                if label=="joint":operating+=int(root is not None and route==1)
                by[label].append(group[2*h+route])
        for label in runs:runs[label].append(by[label])
    paired={label:{k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in runs if k!=label}
            for label in ("joint","hero_only","operations_only")}
    return dict(absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()},paired=paired,
                roots=opened,hero_changed=changed,joint_chooses_72=operating)


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");fields,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD)
        protocol=OUT/"protocol.json"
        store.freeze(protocol,dict(code=r.train.sha(Path(__file__)),context_hash=r.train.sha(Path(economics.__file__)),
            economic=r.train.sha(r.OUT/"protocol.json"),policies={s:{k:r.train.sha(r.opening.OUT/str(s)/f"gen-{k:03d}.json") for k in (24,72)} for s in KEYS},
            groups=groups,field_index=[field_for(i) for i in range(BLOCKS)],head=head,bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],
            keys=KEYS,blocks=BLOCKS,roots_per_block=N,fit=[i for i in range(BLOCKS) if i%4!=3],hold=[i for i in range(BLOCKS) if i%4==3],
            motivation="Gen24 and Gen72 on the existing 192 ordinary openings chose the same hero 192/192 times for each seed, but had different paid schedules on 190/182 and different natural ranks on 135/143. The earlier stage routers did not experimentally cross both publicly offered heroes with both complete operating policies. The archived fit-only independent-action siblings picked different heroes in just 166/1152 openings per seed.",
            training="Full 2x2 outcomes at each ordinary opening: both legally offered heroes, same Gen24 operating policy until the first owned action on turn five, then either continue Gen24 or switch to the same seed's Gen72 economics for all remaining legal decisions. Original strength, filters and seven recorded rivals throughout. Only hero selection interventions during data acquisition; no forced paid upgrade. Both operating routes share all actions and observations before the handoff. Capture every terminal and source. 1536 independent openings per seed, 6144 terminal outcomes per seed. Training and held each half full bank, remaining groups balanced. No human or validation demonstrations.",
            actor="Fit regularized differences in first-premium utility (-rank+2.1*first). Hero head estimates per-visible-hero additive contrasts under both operations averaged. Hero ridge 8, ties fall back to native economic pick. Operating head uses paired returns at T5, public context and selected hero ID; ridge .1 intercept,20 context,12 hero. Execute an entire frozen, fully autonomous economic policy, with no inference-time simulation, field membership or future. Counterfactual panel gives direct held returns with no importance sampling.",
            gate="Held 384 ordinary openings per seed, never used to fit either head. Compare JOINT, HERO_ONLY after which Gen24 operates, learned hero with always Gen72 after T5, OPERATIONS_ONLY, and the two default-hero baselines. Take a new ordinary field replication if both seeds have positive HERO_ONLY vs BASE24 and its seed-mean gain >=.10, or both JOINT gains exceed both default-hero baselines with mean vs BASE24 >=.10 and operating choice improves over at least one learned-hero fixed route per seed. Any gain confined to initial hero choice is reported as hero choice only, not proof of better investing or operations. Preserve all planned roots and assess original probabilities of first, top four and eighth."))
        if mode=="register":return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.24)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);fixed=c.load_policy(head["path"],"cuda").eval()
        agents={s:expert(catalog,raw,s,N) for s in KEYS}
        if mode=="smoke":
            model,params=agents[19001];key=KEYS[19001]-64
            groups=collect(engine,fields[0],fixed,model,params,key,4)
            base=Policy(model,params,4,"default",0)
            *_,actual=mix.games.rollout(engine,fields[0][0],fixed,key,4,base,trace=True,source_order=fields[0][1])
            for i,v in enumerate(actual):
                e=groups[2*base.opening[i]["default"]][i]
                if any(v[k]!=e[k] for k in v):raise ValueError("Native default hero plus Gen24 lost full trajectory parity")
            store.freeze(OUT/"engineering.json",dict(protocol=r.train.sha(protocol),roots=4,full_terminals=20,base_parity=True,
                fitted=learn([groups])["operating_pairs"],counterfactual_prefix_parity=True));return
        if mix.read(OUT/"engineering.json")["protocol"]!=r.train.sha(protocol):raise ValueError("Unverified protocol")
        for part in ("fit","held"):
            for i in range(BLOCKS):
                if (i%4==3)!=(part=="held"):continue
                for s in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    dest=OUT/str(s)/f"block-{i:03d}.json.gz"
                    if not dest.exists():
                        key=KEYS[s]+64*i;panel=collect(engine,fields[field_for(i)],fixed,*agents[s],key,N)
                        c.gzip_write(dest,panel);print(s,part,i,4*N,flush=True)
            def read(s,held):return [c.read_gz(OUT/str(s)/f"block-{i:03d}.json.gz") for i in range(BLOCKS) if (i%4==3)==held]
            if part=="fit":
                for s in KEYS:
                    path=OUT/str(s)/"weights.json"
                    if not path.exists():store.freeze(path,learn(read(s,False)))
                store.freeze(OUT/"locked.json",{s:r.train.sha(OUT/str(s)/"weights.json") for s in KEYS})
        results={s:assess(read(s,True),mix.read(OUT/str(s)/"weights.json")) for s in KEYS}
        gain=lambda s,k,j:results[s]["paired"][k][j]["estimate"][0]
        hero=[gain(s,"hero_only","base24") for s in KEYS]
        joint=[gain(s,"joint","base24") for s in KEYS]
        h=min(hero)>0 and np.mean(hero)>=.10
        op=min(joint)>0 and np.mean(joint)>=.10 and all(gain(s,"joint","base72_suffix")>0 and
            max(gain(s,"joint",k) for k in ("hero_only","hero_fixed72"))>0 for s in KEYS)
        store.freeze(OUT/"held.json",dict(seeds=results,hero_eligible=bool(h),joint_eligible=bool(op),
            eligible_for_normal=bool(h or op)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["register","smoke","train"])
    main(p.parse_args().mode)
