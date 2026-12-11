"""Learn when to acquire and operate actual repeat-effect engines over complete native games."""
import argparse
import re
from pathlib import Path

import collect_goal_recruit37 as d

r,mix,c,np,store,L=d.r,d.mix,d.c,d.np,d.store,d.L
OUT=mix.research.OUT/"recruit-trigger-cycles-v1"
KEYS={19001:417_739_000,29003:427_739_000}
ENGINES=(("BG_LOE_077","BG27_518"),("BG26_ICC_901","TB_BaconShop_HERO_11_Buddy"),("BG31_871","BG32_822","BG33_891"))
ROLES=("aligned","rotated")
NAMES=("acquire_engine","acquire_engine_with_supplies","acquire_supply","field_engine","field_supply",
       "retain_engine","cycle_battlecry_sale","space_for_payload","refresh_for_payload","discover_engine","discover_supply")
DIR,HALL,GEN=6,12,16


class Roles:
    def __init__(self,cat):
        n=max(cat.cards)+1
        self.engine=np.zeros((n,3),np.float32);self.payload=np.zeros_like(self.engine)
        self.demon=np.zeros(n,bool);self.dragon=np.zeros(n,bool);self.require=np.zeros(n,np.int8)
        for i,v in cat.cards.items():
            base=v["normal_id"] or v["id"]
            self.engine[i]=[base in group for group in ENGINES]
            text=" ".join(re.sub("<[^>]*>","",v["text"].lower()).split())
            self.payload[i]=[v["kind"]=="minion" and "battlecry:" in text,
                v["kind"]=="minion" and ("at the end of your turn" in text or "end of turn:" in text),
                v["kind"]=="tavern_spell" and (v["tier"] or 0)>0 and not v["id"].startswith("BG31_HERO_801pt")]
            self.demon[i]=bool(set(v["races"])&{"DEMON","ALL"})
            self.dragon[i]=bool(set(v["races"])&{"DRAGON","ALL"})
            self.require[i]=1 if base=="BG31_871" else 2 if base=="BG32_822" else 0

    def compute(self,f,ids,role):
        b,h,s,v=[ids[:,slice(*L.C[z])] for z in ("board","hand","shop","choice")]
        eng=[self.engine[z].copy() for z in (b,h,s,v)]
        pay=[self.payload[z] for z in (b,h,s,v)]
        shop=f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
        friendly=self.demon[b].sum(1);dragons=self.dragon[b].sum(1);shop_body=(shop[:,:,1]>0).any(1)
        # The existing Batty unit itself cannot be its own other-Demon target.
        for j,z in enumerate((b,h,s,v)):
            eligible=(self.require[z]!=1)|((friendly[:,None]>(1 if j==0 else 0))&shop_body[:,None])
            eligible&=(self.require[z]!=2)|(dragons[:,None]>0)
            eng[j][:,:,2]*=eligible
        supply=pay[1].sum(1)+pay[2].sum(1)
        supply[:,1]+=pay[0][:,:,1].sum(1)
        supply=np.minimum(2.,supply)
        active=np.minimum(2.,eng[0].sum(1))
        if role=="rotated":
            # Same engine/payload lists and all marginal card-priority channels.
            # In the control, a battlecry engine expects EOT fuel, etc.
            supply=supply[:,[1,2,0]];active=active[:,[2,0,1]]
        engine=[e.sum(-1) for e in eng]
        complement=[(e*supply[:,None,:]).sum(-1) for e in eng]
        fuel=[(p*active[:,None,:]).sum(-1) for p in pay]
        return (b,h,s,v),engine,complement,fuel,pay,active


class Policy:
    def __init__(self,expert,roles,params,role,n):
        self.expert,self.roles,self.params,self.role=expert,roles,np.atleast_2d(params),role
        self.support=np.zeros(n,int);self.changed=np.zeros(n,int);self.active=np.zeros(n,int)
        self.family=np.zeros((n,6),int)

    def __call__(self,f,ids,logits,lanes):
        base=self.expert(f,ids,logits,lanes)
        # Bypass the whole residual on low-tier/early states and when none of the seven
        # engines are visible; unsupported states have exact parity by construction.
        zone=ids[:,L.C["board"][0]:L.C["choice"][1]]
        eligible=np.flatnonzero((f[:,0]>=.249)&(f[:,10]>=.49)&self.roles.engine[zone].any((1,2)))
        if not len(eligible):return base
        lane=lanes[eligible];ff=f[eligible];ii=ids[eligible]
        (b,h,s,v),e,p,k,pay,active=self.roles.compute(ff,ii,self.role)
        w=np.broadcast_to(self.params,(len(ff),len(NAMES))) if len(self.params)==1 else self.params[lane]
        out=base[eligible].copy();before=out.argmax(1)
        full=(b!=0).sum(1)==L.N_BOARD
        out[:,L.A_BUY:L.A_SELL]+=w[:,0,None]*e[2]+w[:,1,None]*p[2]+w[:,2,None]*k[2]
        discover=ff[:,L.F["pending"][0]+2,None]
        out[:,L.A_CHOOSE:L.A_PLAY]+=discover*(w[:,9,None]*(e[3]+.5*p[3])+w[:,10,None]*k[3])
        deploy=w[:,3,None]*(e[1]+.5*p[1])+w[:,4,None]*k[1]
        out[:,L.A_PLAY:L.A_MAGNETIZE]+=np.repeat(deploy,L.N_POS,axis=1)
        body=ff[:,slice(*L.F["board"])].reshape(len(ff),L.N_BOARD,L.MINION_F)
        strength=np.log1p(np.maximum(0.,10*(body[:,:,1]+body[:,:,2])))
        weakest=(strength==np.where(b!=0,strength,np.inf).min(1,keepdims=True))&(b!=0)
        sell=-w[:,5,None]*e[0]+w[:,6,None]*pay[0][:,:,0]*active[:,0,None]
        sell+=w[:,7,None]*weakest*(full&(k[1].max(1)>0))[:,None]
        out[:,L.A_SELL:L.A_ACTIVATE]+=sell
        missing=~((k[2]>0)&np.isfinite(out[:,L.A_BUY:L.A_SELL])).any(1)
        out[:,L.A_REFRESH]+=w[:,8]*(active.max(1)>0)*missing*(ff[:,7]>=.399)
        after=out.argmax(1);different=after!=before
        # Distinguish a merely visible engine from a supported action-specific interaction.
        self.support[lane]+=1;self.active[lane]+=active.any(1);self.changed[lane]+=different
        for j,mask in enumerate(((after>=L.A_BUY)&(after<L.A_SELL),(after>=L.A_SELL)&(after<L.A_ACTIVATE),
            (after>=L.A_CHOOSE)&(after<L.A_PLAY),(after>=L.A_PLAY)&(after<L.A_MAGNETIZE),after==L.A_REFRESH,after==L.A_UPGRADE)):
            self.family[lane]+=np.eye(6,dtype=int)[j]*(different&mask)[:,None]
        base[eligible]=out
        return base


def generation(engine,field,net,expert,roles,s,role,i,old):
    key=KEYS[s]+10000*i;rng=np.random.default_rng(key);z=rng.normal(size=(DIR,len(NAMES)))
    center=np.array(old["params"]);outcomes=[];stats=[]
    for sign in (1,-1):
        w=np.repeat(center+sign*1.5*z,HALL,axis=0)
        pol=Policy(expert,roles,w,role,len(w))
        ranks,paid,_=mix.games.rollout(engine,field,net,key,len(w),pol);outcomes.append(ranks)
        stats.append(dict(paid=paid.tolist(),support=pol.support.tolist(),changed=pol.changed.tolist(),active=pol.active.tolist(),
            families=pol.family.sum(0).tolist()))
    diff=(r.opening.returns(outcomes[0])-r.opening.returns(outcomes[1])).reshape(DIR,HALL).mean(1)
    grad=(diff[:,None]*z).mean(0)/2;m=.9*np.asarray(old["m"])+.1*grad;v=.99*np.asarray(old["v"])+.01*grad**2
    center+=.22*(m/(1-.9**i))/(np.sqrt(v/(1-.99**i))+1e-8)
    return dict(key=key,params=center.tolist(),m=m.tolist(),v=v.tolist(),outcomes=[a.tolist() for a in outcomes],branches=stats)


def evaluation(engine,field,net,experts,roles):
    by={};absvals={};passed=[];own=[]
    for s in KEYS:
        runs={}
        for role in ROLES:
            params=mix.read(OUT/str(s)/role/f"gen-{GEN:03d}.json")["params"];blocks=[]
            for key in mix.DEV_BLOCKS:
                if (mix.research.RUN/"pause.requested").exists():return
                file=OUT/"normal"/f"{s}-{role}"/f"{key}.json.gz"
                if not file.exists():
                    pol=Policy(experts[s],roles,params,role,32)
                    *_,rows=mix.games.rollout(engine,field[0],net,key,32,pol,trace=True,source_order=field[1])
                    for lane,row in enumerate(rows):
                        row.update(visible_engine_decisions=int(pol.support[lane]),active_engine_decisions=int(pol.active[lane]),
                            altered=int(pol.changed[lane]),altered_operation_counts=pol.family[lane].tolist())
                    c.gzip_write(file,rows)
                blocks.append(c.read_gz(file))
            runs[role]=blocks;m=sum(blocks,[])
            absvals[f"{s}-{role}"]=dict(**mix.dev.score(m),altered=sum(v["altered"] for v in m),altered_halls=sum(v["altered"]>0 for v in m))
        for label,folder in {**{f"parent-{k}":mix.OUT/"dev"/f"parent-{k}" for k in KEYS},"initial":r.opening.OUT/"dev"/f"24-{s}"}.items():
            runs[label]=[c.read_gz(folder/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
        by[s]={k:r.compare.interval(r.compare.compare(runs["aligned"],v,False)) for k,v in runs.items() if k!="aligned"}
        obs=absvals[f"{s}-aligned"]
        passed.append(obs["altered_halls"]>=4 and obs["paid_then_buy_and_play_or_magnetize"]>0 and
            min(by[s][k]["estimate"][0] for k in ("rotated","initial",f"parent-{s}"))>0)
        own.append(by[s][f"parent-{s}"]["estimate"][0])
    store.freeze(OUT/"screen.json",dict(absolute=absvals,paired=by,eligible_for_fresh=bool(all(passed) and np.mean(own)>=.10)))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,cat,parents,ref=r.train.field.inputs();raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);roles=Roles(cat);head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"execution-protocol.json",dict(code=r.train.sha(Path(__file__)),first_protocol=r.train.sha(OUT/"protocol.json"),engine=engine.build_info()["source_hash"],engines=ENGINES,
            coverage="The first 32 ordinary greedy fixture halls per seed had exact zero-weight parity and 0 active board engines. This formulation only advances past engineering if the six canonical exposure blocks have at least eight roots per seed with a legal shop/Discover acquisition or an existing fielded mechanic, and at least three roots per seed show a changed actual decision with all operation weights set to +2. Inspect eligibility and action support without using rank differences. No threshold or experiment size chosen from subsequent scores.",
            starting_policy=r.train.sha(r.OUT/"protocol.json"),head=head,bank=ref["replay_banks"]["warmstart"],groups=groups,seed_keys=KEYS,
            params=NAMES,epochs=GEN,directions=DIR,halls=HALL,
            evidence="Prior hand cycling intervened only at a natural END with a full board and at least three cards. Human purchase affinity and roster pattern models do not distinguish an effect's required event from a related tribe. In four fitting blocks (128 independent openings/seed) 16/13 openings actually had at least one specified engine on board in one of their stochastic trajectories. Learn whether to acquire engines *and* repeatedly buy/play supporting cards or cycle pieces throughout ordinary recruitment.",
            roles="Locked three native interaction groups: Brann/Moira with Battlecry payloads; Drakkari/Lucifron with printed end-of-turn payoffs; Batty/Fire-forged/Magicfin with nonzero-tier native Tavern spells excluding Hero 801 special upgrades. Batty requires another Demon and visible shop minion; count Dragons for the Evoker. Features encode causal opportunity only, not a guarantee of an effect firing, permanent growth or a winning trade. Collect card-ID and capability metadata only from the pinned native catalog. Gold, tier and effect handling remain ordinary native rules.",
            control="Same seven engine IDs, same payload identities, statistical degrees of freedom, legal filters, 11 terminal-trained strengths and common paired cases. In the ablation rotate correspondence of the three engine and supply families but preserve all marginal features for both. Zero-weight starting scores exactly equal the economic policies. Actor corrections cover legal acquiring, playing, selling/replacing, cycling, refreshing and discover targets from T5/tier3 when an engine is visible. No scripted purchases or paid upgrades; retention weight can take either sign.",
            learning="16 fixed mirrored whole-game evolution-strategy generations per role and independent initialization trajectory, 6 directions times 12 ordinary halls times 2 signs, direct utility -rank+2.1*first. Full bank alternates with six source groups. Log all native terminal outcomes and actual interventions, no rank-conditional dropping. At fixed endpoints both seeds need positive gain versus real economic start, independently learned rotated control and own original parent, mean own-parent gain >=.10 with visible rewrites in >=4 normal halls/seed and actual paid-and-operated. Only then fresh 256 shared normal starts, then 40-source development if replicated."))
        if mode=="register":return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.23)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda");experts=d.controls.experts(cat,raw)
        if not (OUT/"fixture.json").exists():
            checks={}
            for s in KEYS:
                opportunities=rewritten=board_roots=0
                for k in mix.DEV_BLOCKS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    pol=Policy(experts[s],roles,np.zeros(len(NAMES)),"aligned",32)
                    live=np.zeros(32,bool)
                    def measured(f,ids,z,lanes):
                        out=pol(f,ids,z,lanes);on=np.flatnonzero((f[:,0]>=.249)&(f[:,10]>=.49))
                        for j in on:
                            legal=np.isfinite(out[j])
                            shop=ids[j,slice(*L.C["shop"])];choice=ids[j,slice(*L.C["choice"])]
                            board=ids[j,slice(*L.C["board"])]
                            live[lanes[j]]|=bool(roles.engine[shop[legal[L.A_BUY:L.A_SELL]]].any() or roles.engine[board].any() or
                                (f[j,L.F["pending"][0]+2] and roles.engine[choice[legal[L.A_CHOOSE:L.A_PLAY]]].any()))
                        return out
                    *_,rows=mix.games.rollout(engine,fields[0][0],net,k,32,measured,trace=True,source_order=fields[0][1])
                    baseline=c.read_gz(r.opening.OUT/"dev"/f"24-{s}"/f"{k}.json.gz")
                    if pol.changed.any() or any((a["actions"],a["native_seed"],a["placement"])!=(b["actions"],b["native_seed"],b["placement"]) for a,b in zip(rows,baseline,strict=True)):
                        raise ValueError("Trigger helper lost zero-weight native parity")
                    probe=Policy(experts[s],roles,np.full(len(NAMES),2.),"aligned",32)
                    mix.games.rollout(engine,fields[0][0],net,k,32,probe)
                    opportunities+=int(live.sum());rewritten+=int((probe.changed>0).sum());board_roots+=int((pol.active>0).sum())
                checks[s]=dict(halls=192,supported_roots=opportunities,positive_probe_changed=rewritten,with_board_engine=board_roots)
            store.freeze(OUT/"fixture.json",checks)
        if not all(v["supported_roots"]>=8 and v["positive_probe_changed"]>=3 for v in mix.read(OUT/"fixture.json").values()):
            store.freeze(OUT/"retired.json",dict(reason="Too few actual ordinary-start opportunities for this cold-start prescription"));return
        if mode=="smoke":return
        for i in range(1,GEN+1):
            for s in KEYS:
                for role in ROLES:
                    if (mix.research.RUN/"pause.requested").exists():return
                    path=OUT/str(s)/role/f"gen-{i:03d}.json"
                    if path.exists():continue
                    old=mix.read(path.parent/f"gen-{i-1:03d}.json") if i>1 else {k:[0.]*len(NAMES) for k in ("m","v","params")}
                    idx=0 if i%2 else 1+(i//2-1)%6
                    store.freeze(path,dict(field=idx,**generation(engine,fields[idx][0],net,experts[s],roles,s,role,i,old)))
                    print(s,role,i,flush=True)
        evaluation(engine,fields[0],net,experts,roles)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["register","smoke","train"])
    main(parser.parse_args().mode)
