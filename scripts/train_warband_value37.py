"""Learn recruit decisions using source-level warband composition and paired terminal returns."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import time

import operating_rollout37 as games
import train_episodic_recruit_adapter37 as es

np, torch, dev, c, L, store = es.np, es.torch, es.dev, es.c, es.L, es.store
OUT = dev.research.OUT / "warband-value-v1"
SEEDS = {19001:1_501_000_000, 29003:1_511_000_000}
GENERATIONS, DIRECTIONS, REPEATS = 48, 8, 12
CHECKPOINTS = (0,8,24,48)
NAMES = ("body","tier","printed_growth","frequent_late","pair_affinity","pair_to_triple",
         "buy","buy_full","sell","sell_full","replace_shop","replace_hand","sell_weak",
         "deploy","deploy_fullness","reroll","reroll_no_offer","upgrade","upgrade_reserve",
         "upgrade_weak_board","end","choose_value")
INITIAL = np.array([.45,.6,.35,.6,.55,1.,.2,-.6,-.8,1.,.8,.9,.55,.5,0.,0.,.3,-.2,.6,-.4,0.,.5])
SCALE = np.array([.6,.75,.65,.7,.7,.9,.8,.9,.9,1.,.7,.7,.65,.7,.7,.8,.7,.8,.9,.75,.7,.65])
assert len(INITIAL)==len(SCALE)==len(NAMES)
read = dev.research.train.base.read


class Composition:
    def __init__(self, catalog, raw):
        self.normal = np.zeros(max(catalog.cards)+1, np.int32)
        self.growth = np.zeros_like(self.normal, dtype=np.float32)
        for key,entry in catalog.cards.items():
            base = catalog.by_id.get(entry.get("normal_id")) or entry
            self.normal[key] = int(base["cid"])+1
            self.growth[key] = catalog.growth[key]
        card_sources = defaultdict(set)
        pair_sources = defaultdict(set)
        contributors = set()
        for row in raw["rows"]:
            if row["turn"]<7:
                continue
            source=row["game"]
            contributors.add(source)
            keys=sorted({self.normal[catalog.by_id[m["card"]]["cid"]+1] for m in row["minions"]})
            for key in keys:
                card_sources[key].add(source)
            for pair in combinations(keys,2):
                pair_sources[pair].add(source)
        self.compact = np.zeros_like(self.normal)
        for index,key in enumerate(sorted(card_sources),1):
            self.compact[key]=index
        self.compact=self.compact[self.normal]
        self.pair = np.zeros((len(card_sources)+1,len(card_sources)+1),np.float32)
        for (a,b),shared in pair_sources.items():
            n=len(shared)
            if n<3:
                continue
            expected=len(card_sources[a])*len(card_sources[b])/len(contributors)
            value=np.clip(np.log((n+2)/(expected+2)), -2,2)*n/(n+5)
            ai,bi=self.compact[a],self.compact[b]
            self.pair[ai,bi]=self.pair[bi,ai]=value
        by_tier=defaultdict(list)
        for key,entry in catalog.cards.items():
            if self.normal[key]==key and entry["kind"]=="minion" and entry.get("tier") and entry.get("implemented"):
                by_tier[entry["tier"]].append(np.log1p(len(card_sources.get(key,()))))
        self.frequency=np.zeros_like(self.growth)
        for key,entry in catalog.cards.items():
            valid=by_tier.get(entry.get("tier"))
            if entry["kind"]=="minion" and valid:
                self.frequency[key]=np.clip((np.log1p(len(card_sources.get(self.normal[key],())))-np.mean(valid))/1.5,-2,2)
        self.receipt=dict(eligible_sources=len(contributors),observed_base_cards=len(card_sources),
                          cooccurring_pairs=sum(len(s)>=3 for s in pair_sources.values()),
                          min_turn=7,public_training_source_statistic="one presence per card/pair per original source")

    def project(self,f,cards,logits,w):
        n=len(f)
        def rows(zone,size):
            return f[:,slice(*L.F[zone])].reshape(n,-1,size)
        def ids(zone):
            return cards[:,slice(*L.C[zone])]
        board,shop,hand,choices = rows("board",L.MINION_F),rows("shop",L.ITEM_F),rows("hand",L.ITEM_F),rows("choice",L.ITEM_F)
        board_ids,shop_ids,hand_ids,choice_ids = (ids(z) for z in ("board","shop","hand","choice"))
        mates=self.compact[board_ids]
        def value(row, keys):
            body=np.maximum(0,10*(row[:,:,1]+row[:,:,2]))
            affinity=self.pair[self.compact[keys][:,:,None],mates[:,None,:]].max(axis=2)
            return (w[:,0,None]*(np.log1p(body)-2.5)+w[:,1,None]*(row[:,:,4]-.35)
                    +w[:,2,None]*self.growth[keys]+w[:,3,None]*self.frequency[keys]+w[:,4,None]*affinity)
        vboard=value(board,board_ids)
        vshop=value(shop[:,:,9:],shop_ids)
        vhand=value(hand[:,:,9:],hand_ids)
        vchoice=value(choices[:,:,9:],choice_ids)
        use_shop=shop[:,:,1].astype(bool)
        use_hand=hand[:,:,1].astype(bool)
        legal_buy=np.isfinite(logits[:,L.A_BUY:L.A_SELL])
        fill=board[:,:,0].mean(axis=1)
        full=(board[:,:,0].sum(axis=1)==L.N_BOARD)
        owned=np.concatenate((board_ids,hand_ids),axis=1)
        dup=((self.normal[shop_ids][:,:,None]==self.normal[owned][:,None,:])&(owned[:,None,:]!=0)).sum(axis=2)
        # Only presently affordable offers, including the one ordinary sale when full.
        affordable=shop[:,:,2]*5 <= f[:,7,None]*10+full[:,None]+1e-4
        usable_shop=use_shop & affordable & (shop[:,:,3]==0)
        best_shop=np.where(usable_shop,vshop,-20).max(axis=1)
        best_hand=np.where(use_hand,vhand,-20).max(axis=1)
        worst=np.where(board[:,:,0]>0,vboard,20).min(axis=1)
        shop_margin=np.clip(best_shop[:,None]-vboard,-3,3)*usable_shop.any(axis=1)[:,None]
        hand_margin=np.clip(best_hand[:,None]-vboard,-3,3)*use_hand.any(axis=1)[:,None]
        result=logits.copy()
        result[:,L.A_BUY:L.A_SELL] += use_shop*(w[:,6,None]+w[:,7,None]*full[:,None]+vshop+w[:,5,None]*((dup>=2)&(shop_ids!=0)))
        result[:,L.A_SELL:L.A_ACTIVATE] += (w[:,8,None]+w[:,9,None]*full[:,None]-w[:,12,None]*vboard
                +full[:,None]*(w[:,10,None]*shop_margin+w[:,11,None]*hand_margin))
        deploy=use_hand*(w[:,13,None]+w[:,14,None]*fill[:,None]+.35*vhand)
        result[:,L.A_PLAY:L.A_MAGNETIZE] += np.repeat(deploy,L.N_POS,axis=1)
        result[:,L.A_CHOOSE:L.A_PLAY] += w[:,21,None]*vchoice*choices[:,:,1]
        no_good_offer=~(legal_buy&use_shop&(vshop>worst[:,None])).any(axis=1)
        result[:,L.A_REFRESH] += w[:,15]+w[:,16]*full*no_good_offer
        result[:,L.A_UPGRADE] += w[:,17]+w[:,18]*(f[:,7]-f[:,11])+w[:,19]*(1-fill)
        result[:,L.A_END] += w[:,20]
        return result


def evaluate(engine,bank,model,prior,seed,g,w):
    root=OUT/str(seed)
    data=[]
    for start in dev.BLOCKS:
        dest=root/f"dev-{g:03d}-{start}.json.gz"
        if es.PAUSE.exists():
            return
        if not dest.exists():
            _,_,runs=games.rollout(engine,bank,model,start,32,lambda f,cards,l,lanes:
                       prior.project(f,cards,l,np.broadcast_to(w,(len(lanes),len(w)))),trace=True)
            c.gzip_write(dest,runs)
        data.extend(c.read_gz(dest))
    stats=dev.score(data)
    stats["vs_parent"]={}
    for tag in [f"parent-{s}" for s in SEEDS]+[f"50000-{seed}"]:
        other=sum((c.read_gz(dev.OUT/tag/f"{b}.json.gz") for b in dev.BLOCKS),[])
        if [r["native_seed"] for r in data]!=[r["native_seed"] for r in other]:
            raise ValueError("Development pairing changed")
        diff=np.array([b["placement"]-a["placement"] for a,b in zip(data,other,strict=True)])
        ci=np.quantile(np.random.default_rng(1591000000).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
        stats["vs_parent"][tag]=dict(gain=float(diff.mean()),fixed_bank_95=ci.tolist())
    store.freeze(root/f"evaluation-{g:03d}.json",stats)
    print(seed,g,"development",stats,flush=True)


def fit(engine,bank,model,prior,seed,g,prev):
    key=SEEDS[seed]+g*10000
    rng=np.random.default_rng(key)
    noise=rng.normal(size=(DIRECTIONS,len(INITIAL)))
    displacement=SCALE*noise
    old=np.array(prev["weights"])
    def run(sign):
        ws=np.repeat(old+sign*displacement,REPEATS,axis=0)
        return games.rollout(engine,bank,model,key,len(ws),lambda f,cards,l,lanes:prior.project(f,cards,l,ws[lanes]))[:2]
    start=time.monotonic()
    positive,p_paid=run(1)
    negative,n_paid=run(-1)
    diff=(negative-positive).reshape(DIRECTIONS,REPEATS).mean(1)
    grad=(diff[:,None]*noise).mean(0)/2
    m=.9*np.asarray(prev["m"])+.1*grad
    v=.99*np.asarray(prev["v"])+.01*grad**2
    weights=old+.15*SCALE*(m/(1-.9**g))/(np.sqrt(v/(1-.99**g))+1e-8)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite terminal-return update")
    return dict(generation=g,start=key,weights=weights.tolist(),m=m.tolist(),v=v.tolist(),
                positive=positive.tolist(),negative=negative.tolist(),paid_actions=[int(p_paid.sum()),int(n_paid.sum())],
                paired_terminal_difference=diff.tolist(),seconds=time.monotonic()-start)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with dev.research.run_lock(OUT):
        engine,bank,catalog,_,ref=dev.research.train.field.inputs()
        raw=read(c.direct.pilot.DATA/"banks/train.json")
        prior=Composition(catalog,raw)
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.30)
        heads={s:read(dev.OUT.parent/f"weight-{s}-50000.json") for s in SEEDS}
        store.freeze(OUT/"protocol.json",dict(modules={p.name:dev.research.train.sha(p) for p in (Path(__file__),Path(games.__file__))},
            heads=heads,bank=ref["replay_banks"]["warmstart"],features=prior.receipt,parameter_names=NAMES,initial=INITIAL.tolist(),
            noise=SCALE.tolist(),optimizer=dict(lr=.15,betas=[.9,.99]),generations=GENERATIONS,directions=DIRECTIONS,repeats=REPEATS,
            seed_namespace=SEEDS,checkpoint_generations=CHECKPOINTS,development_starts=dev.BLOCKS,
            update_target="paired raw rank difference across the entire natural game, with visible composition features at deployment",
            advance="positive mean rank gain versus own fixed parent and natural paid for both seeds at a common milestone; 40-source development next"))
        models={}
        for s,head in heads.items():
            dev.research.train.old.expect_sha(Path(head["path"]),head["sha256"])
            models[s]=c.load_policy(head["path"],"cuda")
        for g in range(GENERATIONS+1):
            for s in SEEDS:
                if es.PAUSE.exists():
                    return
                root=OUT/str(s)
                dest=root/f"gen-{g:03d}.json"
                if not dest.exists():
                    if not g:
                        # Same native-state trajectory as the parent with all residuals disabled.
                        # Choosing weights all zero eliminates even the derived valuation terms.
                        b=dev.BLOCKS[0]
                        _,_,runs=games.rollout(engine,bank,models[s],b,32,lambda f,cards,l,lanes:
                              prior.project(f,cards,l,np.zeros((len(lanes),len(INITIAL)))),trace=True)
                        baseline=c.read_gz(dev.OUT/f"50000-{s}"/f"{b}.json.gz")
                        if len(runs)!=len(baseline) or any((a["actions"],a["placement"],a["native_seed"])!=
                              (r["actions"],r["placement"],r["native_seed"]) for a,r in zip(runs,baseline,strict=True)):
                            raise ValueError("Zero-residual native parity failed")
                        state=dict(generation=0,weights=INITIAL.tolist(),m=[0.]*len(INITIAL),v=[0.]*len(INITIAL),
                                   zero_residual_parity_games=len(runs))
                    else:
                        state=fit(engine,bank,models[s],prior,s,g,read(root/f"gen-{g-1:03d}.json"))
                    store.freeze(dest,state)
                    print(s,"committed generation",g,flush=True)
                if g in CHECKPOINTS and not (root/f"evaluation-{g:03d}.json").exists():
                    evaluate(engine,bank,models[s],prior,s,g,np.asarray(read(dest)["weights"]))
        store.save_json(OUT/"completed.json",dict(generations=GENERATIONS,seeds=list(SEEDS)))


if __name__=="__main__":
    main()
