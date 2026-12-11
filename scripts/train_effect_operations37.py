"""Train ordinary recruit policies to use factual play-effect forecasts for purchases, deployments and replacements."""
import argparse
from pathlib import Path

import learn_native_play_effects37 as effects

r,d,mix,c,np,L,store=effects.r,effects.d,effects.mix,effects.c,effects.np,effects.L,effects.store
OUT=mix.research.OUT/"effect-guided-operations-v1"
KEYS={19001:549_739_000,29003:555_739_000}
NAMES=("buy_effect","buy_free_slot","deploy_effect","deploy_low_cash","space_for_hand","refresh_opportunity")
ROLES=("context","basic");GEN,DIR,HALL=20,6,12


class Forecast:
    def __init__(self,enc,model,role):
        self.enc=enc;self.role=role
        self.allowed=np.zeros(len(enc.words),bool);self.allowed[model["supported"]]=True
        params=model["models"]["rich" if role=="context" else "x"]
        self.beta=np.array(params["beta"])
        self.offset=np.zeros(len(enc.words))
        for k,v in params["offset"].items():self.offset[int(k)]=v

    def estimate(self,f,board,items,cards,can):
        out=np.zeros(cards.shape)
        lanes,slots=np.nonzero(can&self.allowed[cards]&(items[:,:,1]>0))
        if len(lanes):
            ids=cards[lanes,slots]
            simple,rich=self.enc.encode(f[lanes,:L.F["board"][1]],board[lanes],items[lanes,slots],ids)
            x=rich if self.role=="context" else simple
            out[lanes,slots]=np.clip(x@self.beta+self.offset[ids],-2.5,2.5)
        return out


class Policy:
    def __init__(self,expert,forecaster,params,n):
        self.expert=expert;self.forecaster=forecaster
        self.weights=np.broadcast_to(params,(n,len(NAMES)));self.support=np.zeros(n,int);self.changed=np.zeros(n,int)
        self.families=np.zeros((n,5),int)

    def __call__(self,f,ids,logits,lanes):
        out=self.expert(f,ids,logits,lanes)
        t=np.rint(f[:,0]*20).astype(int)
        on=np.flatnonzero((t>=5)&(t<=13)&(f[:,10]>=.49)&(f[:,L.F["pending"][0]]>0))
        if not len(on):return out
        u=f[on];ii=ids[on];z=out[on].copy();ll=lanes[on];w=self.weights[ll]
        board=u[:,slice(*L.F["board"])].reshape(len(on),L.N_BOARD,L.MINION_F);full=board[:,:,0].sum(1)>=7
        board_ids=ii[:,slice(*L.C["board"])];shopids=ii[:,slice(*L.C["shop"])];handids=ii[:,slice(*L.C["hand"])]
        buy=np.isfinite(z[:,L.A_BUY:L.A_SELL])
        play=np.isfinite(z[:,L.A_PLAY:L.A_MAGNETIZE]).reshape(len(on),L.N_HAND,L.N_POS).any(2)
        sell=np.isfinite(z[:,L.A_SELL:L.A_ACTIVATE]);space=full&sell.any(1)
        shop=u[:,slice(*L.F["shop"])].reshape(len(on),L.N_SHOP,L.ITEM_F)
        hand=u[:,slice(*L.F["hand"])].reshape(len(on),L.N_HAND,L.ITEM_F)
        find=self.forecaster
        s=find.estimate(u,board_ids,shop,shopids,buy)
        h=find.estimate(u,board_ids,hand,handids,play|space[:,None])
        support=((s!=0).any(1)|(h!=0).any(1));self.support[ll]+=support
        before=z.argmax(1)
        z[:,L.A_BUY:L.A_SELL]+=np.clip(s*(w[:,0]+w[:,1]*~full)[:,None],-3,3)
        for_play=np.clip(h*(w[:,2]+w[:,3]*(u[:,7]<=.201))[:,None],-3,3)
        z[:,L.A_PLAY:L.A_MAGNETIZE]+=np.repeat(for_play,L.N_POS,axis=1)
        body=board[:,:,1:3].sum(2)
        weak=sell&(body==np.min(np.where(sell,body,np.inf),axis=1,keepdims=True))
        z[:,L.A_SELL:L.A_ACTIVATE]+=weak*np.clip(w[:,4]*space*np.maximum(0,h.max(1)),-3,3)[:,None]
        z[:,L.A_REFRESH]+=np.clip(w[:,5]*np.maximum(0,s.max(1))*(u[:,7]>=.299),-3,3)
        after=z.argmax(1);changed=before!=after;self.changed[ll]+=changed
        for i,group in enumerate(((after>=L.A_BUY)&(after<L.A_SELL),(after>=L.A_PLAY)&(after<L.A_MAGNETIZE),
                (after>=L.A_SELL)&(after<L.A_ACTIVATE),after==L.A_REFRESH,after==L.A_UPGRADE)):
            self.families[ll,i]+=changed&group
        out[on]=z
        return out


def generation(engine,bank,net,expert,predictor,s,i,old):
    key=KEYS[s]+10000*i;z=np.random.default_rng(key).normal(size=(DIR,len(NAMES)))
    center=np.array(old["params"]);results=[];observed=[]
    for sign in (1,-1):
        w=np.repeat(center+sign*1.5*z,HALL,axis=0);actor=Policy(expert,predictor,w,len(w))
        ranks,paid,_=mix.games.rollout(engine,bank,net,key,len(w),actor)
        results.append(ranks);observed.append(dict(ranks=ranks.tolist(),paid=paid.tolist(),exposed=actor.support.tolist(),
            changed=actor.changed.tolist(),changed_families=actor.families.sum(0).tolist()))
    diff=(r.opening.returns(results[0])-r.opening.returns(results[1])).reshape(DIR,HALL).mean(1)
    gradient=(diff[:,None]*z).mean(0)/(2*1.5)
    m=.9*np.array(old["m"])+.1*gradient;v=.99*np.array(old["v"])+.01*gradient**2
    center+=.22*(m/(1-.9**i))/(np.sqrt(v/(1-.99**i))+1e-8)
    return dict(key=key,observed=observed,params=center.tolist(),m=m.tolist(),v=v.tolist())


def run(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        q=mix.read(effects.OUT/"held.json")
        if not q["eligible_context"]:raise ValueError("Both factual forecasting levels must independently qualify")
        engine,bank,catalog,parents,ref=r.train.field.inputs();raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD)
        protocol=OUT/"protocol.json"
        store.freeze(protocol,dict(code=r.train.sha(Path(__file__)),forecast_code=r.train.sha(Path(effects.__file__)),
            forecast_weights=mix.read(effects.OUT/"locked.json"),held_forecast=r.train.sha(effects.OUT/"held.json"),
            initial=r.train.sha(r.OUT/"protocol.json"),groups=groups,head=head,keys=KEYS,params=NAMES,bank=ref["replay_banks"]["warmstart"],
            roles="Both policies start at identical zero correction to their own greedy Gen24 actor. BASIC uses a supported play's predicted extra attack+health beyond its hand body based on the card, tier, turn and board size. CONTEXT additionally uses the current warband. Same supported card IDs and same six trainable logit coefficients. Tier>=3 and regular recruit decisions on turns 5..13, leave all legal choices available. Score actual offered minions when affordable, actual deployable minions and placements, a legal weakest-unit sale for a promising held minion when full, and rerolling past a promising offer. A shop forecast is conditional on hypothetical subsequent play; no guaranteed growth or combat outcome is assumed.",
            learning="All optimization and evaluation through complete ordinary native cold starts with seven unmodified recorded rivals. Six independent matched Gaussian directions x 12 openings x two signs per generation (144 full terminal observations). Twenty fixed generations per arm and seed. Steps optimize -rank+2.1*first, never predicted stats, fixed optimizer settings. Alternate full bank and six fixed source subsets. Fixed seed-local policies checked for real action and terminal parity before fitting. No evaluation of intermediate checkpoints for model selection.",
            screen="At the locked generation 20 compare on 192 canonical training-bank starts vs both original parents, economic Gen24 and the matched basic-effect policy. If CONTEXT improves over both own economic and BASIC in both seeds, own parent gains positive and seed-mean >=.10 with actual changes and paid-followed-by-operation, proceed to fresh 256 normal starts. If only BASIC improves vs economic in both seeds with identical own-parent threshold and behavior checks, isolate BASIC as a separate component on the same fresh openings and report both endpoints. Neither can announce mature operating skill based on forecast accuracy or generated extra stats."))
        if mode=="register":return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.24)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda")
        enc=effects.Encoder(catalog);experts=d.controls.experts(catalog,raw)
        preds={}
        for s in KEYS:
            path=effects.OUT/str(s)/"weights.json";r.train.old.expect_sha(path,mix.read(effects.OUT/"locked.json")[str(s)])
            for role in ROLES:preds[s,role]=Forecast(enc,mix.read(path),role)
        if mode=="smoke":
            checks={};key=mix.DEV_BLOCKS[0]
            for s in KEYS:
                expected=c.read_gz(r.opening.OUT/"dev"/f"24-{s}"/f"{key}.json.gz")
                actor=Policy(experts[s],preds[s,"context"],np.zeros(len(NAMES)),32)
                *_,rows=mix.games.rollout(engine,fields[0][0],net,key,32,actor,trace=True,source_order=fields[0][1])
                if any((a["actions"],a["placement"],a["native_seed"])!=(b["actions"],b["placement"],b["native_seed"])
                        for a,b in zip(rows,expected,strict=True)) or actor.changed.any():
                    raise ValueError("Zero operation weights failed ordinary native parity")
                probe=Policy(experts[s],preds[s,"context"],np.array([1.5,.5,1.5,.5,.5,-.5]),32)
                mix.games.rollout(engine,fields[0][0],net,key,32,probe)
                checks[s]=dict(exposed=int((actor.support>0).sum()),probe_changed_halls=int((probe.changed>0).sum()),
                    probe_changed_decisions=int(probe.changed.sum()),probe_families=probe.families.sum(0).tolist())
            store.freeze(OUT/"fixture.json",dict(protocol=r.train.sha(protocol),checks=checks))
            return
        fixture=mix.read(OUT/"fixture.json")
        if fixture["protocol"]!=r.train.sha(protocol):raise ValueError("Unverified operation forecast policy")
        if not all(v["probe_changed_halls"] for v in fixture["checks"].values()):
            store.freeze(OUT/"retired.json",dict(reason="Forecast was unable to change normal actions in both seeds"));return
        for i in range(1,GEN+1):
            for s in KEYS:
                for role in ROLES:
                    if (mix.research.RUN/"pause.requested").exists():return
                    path=OUT/str(s)/role/f"gen-{i:03d}.json"
                    if path.exists():continue
                    old=mix.read(path.parent/f"gen-{i-1:03d}.json") if i>1 else {k:[0.]*len(NAMES) for k in ("params","m","v")}
                    field=0 if i%2 else 1+(i//2-1)%6
                    row=generation(engine,fields[field][0],net,experts[s],preds[s,role],s,i,old)
                    store.freeze(path,dict(field=field,**row));print(s,role,i,flush=True)
        absolute={};paired={};candidates={role:[] for role in ROLES};gains={role:[] for role in ROLES}
        for s in KEYS:
            runs={f"parent-{t}":[c.read_gz(mix.OUT/"dev"/f"parent-{t}"/f"{key}.json.gz") for key in mix.DEV_BLOCKS] for t in KEYS}
            runs["economic"]=[c.read_gz(r.opening.OUT/"dev"/f"24-{s}"/f"{key}.json.gz") for key in mix.DEV_BLOCKS]
            for role in ROLES:
                runs[role]=[];coeff=mix.read(OUT/str(s)/role/f"gen-{GEN:03d}.json")["params"]
                for key in mix.DEV_BLOCKS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    path=OUT/"dev"/f"{s}-{role}"/f"{key}.json.gz"
                    if not path.exists():
                        actor=Policy(experts[s],preds[s,role],coeff,32)
                        *_,rows=mix.games.rollout(engine,fields[0][0],net,key,32,actor,trace=True,source_order=fields[0][1])
                        for j,v in enumerate(rows):v.update(effect_changes=int(actor.changed[j]),effects_seen=int(actor.support[j]))
                        c.gzip_write(path,rows)
                    runs[role].append(c.read_gz(path))
                flat=sum(runs[role],[]);absolute[f"{s}-{role}"]=dict(**mix.dev.score(flat),changed_halls=sum(v["effect_changes"]>0 for v in flat))
            for role in ROLES:
                res={k:r.compare.interval(r.compare.compare(runs[role],v,False)) for k,v in runs.items() if k!=role}
                a=absolute[f"{s}-{role}"];gains[role].append(res[f"parent-{s}"]["estimate"][0])
                candidates[role].append(a["paid_then_buy_and_play_or_magnetize"]>0 and a["changed_halls"]>0 and
                    min(res[f"parent-{s}"]["estimate"][0],res["economic"]["estimate"][0])>0 and (role=="basic" or res["basic"]["estimate"][0]>0))
                paired[f"{s}-{role}"]=res
        passed={k:bool(all(v) and np.mean(gains[k])>=.10) for k,v in candidates.items()}
        store.freeze(OUT/"screen.json",dict(absolute=absolute,paired=paired,eligible=passed,eligible_for_fresh=any(passed.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["register","smoke","train"])
    run(p.parse_args().mode)
