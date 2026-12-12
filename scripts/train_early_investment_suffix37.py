"""Train continuations after paying early or spending the same limited wallet on a real minion."""
import argparse
import time
from pathlib import Path
from unittest.mock import patch

import train_native_order37 as train

study,base,c,L,r,mix,store,torch,np=train.study,train.base,train.c,train.L,train.r,train.mix,train.store,train.torch,train.np
OUT=train.OUT.parent/"early-investment-suffix-v1"
RUN=train.RUN.parent/OUT.name
END=64


def assignment(seed,key,role=None):
    groups=([("normal",0)]*8+[(a,t) for a in ("pay","buy") for t in range(2,6) for _ in range(3)]
            if role is None else [(role,t) for t in range(2,6) for _ in range(8)])
    rng=np.random.default_rng([seed,key,13059])
    return [groups[i] for i in rng.permutation(32)]


class Course(torch.nn.Module):
    def __init__(self,model,prefix,plan):
        super().__init__()
        self.model,self.prefix,self.plan=model,prefix,plan
        self.events=[None]*32
        self.indices=np.zeros(32,int); self.effective=np.zeros(32,int)
        self.keep=[];self.applied={}

    def bind(self,obs,own):
        self.indices[own//8]+=1
        self.lanes=(own[obs["action_mask"][own].sum(1)>1]//8).tolist()
        self.applied={}

    def forward(self,f,ids,mask,hero):
        assert len(self.lanes)==len(f)
        if self.model is self.prefix:
            score=self.model(f,ids,mask,hero).clone()
        else:
            # Same inference width for all paired root generators and continuations.
            pad=torch.arange(32).clamp(max=len(f)-1)
            args=(f[pad],ids[pad],mask[pad],hero[pad])
            later=torch.tensor([self.events[h] is not None for h in self.lanes])[:,None]
            score=torch.where(later,self.model(*args)[:len(f)],self.prefix(*args)[:len(f)])
        forced=[]
        for j,h in enumerate(self.lanes):
            self.effective[h]+=1
            role,target_turn=self.plan[h]
            if role=="normal" or self.events[h] is not None:continue
            turn,tier,gold,fee=[round(float(f[j,i])*n) for i,n in ((0,20),(10,6),(7,10),(11,10))]
            if turn!=target_turn or tier!=1 or fee<=0 or not mask[j,L.A_UPGRADE]:continue
            shop=f[j,slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
            prices=(shop[:,2]*5).round().long()
            available=mask[j,L.A_BUY:L.A_BUY+L.N_SHOP] & (shop[:,1]>0) & (prices>0) & (gold<prices+fee)
            options=torch.where(available)[0]+L.A_BUY
            if not len(options):continue
            best=int(options[score[j,options].argmax()])
            a=L.A_UPGRADE if role=="pay" else best
            self.events[h]=dict(index=int(self.indices[h]-1),nontrivial=int(self.effective[h]),turn=turn,tier=tier,gold=gold,
                fee=fee,buy=best,buy_price=int(prices[best-L.A_BUY]),options=options.tolist(),executed=a,arm=role,
                relevant_shop_id=int(ids[j,L.C["shop"][0]-L.C["board"][0]+best-L.A_BUY]))
            self.applied[h]=a
            forced.append((j,a))
        for j,a in forced:
            score[j].fill_(-1e9);score[j,a]=0
        return score

    def value(self,f):
        return self.model.value(f)


def collect(field,model,prefix,seed,key,training,role=None):
    wrapper=Course(model,prefix,assignment(seed,key,role))
    observe=c.observation;step=c.step
    def track(env,seats,live):
        obs,own,moves=observe(env,seats,live);wrapper.bind(obs,own)
        return obs,own,moves
    def owner(env,h):
        g=c.orjson.loads(env.save(h))["game"];p=g["players"][0]
        return dict(turn=g["turn"],tier=p["tier"],gold=p["gold"],buys=p["stats"]["minions_bought"])
    def accepted(env,live,actions,obs):
        previous={h:owner(env,h) for h in wrapper.applied}
        result=step(env,live,actions,obs)
        for h,a in wrapper.applied.items():
            event=wrapper.events[h];new=owner(env,h);old=previous[h]
            if int(actions[h*8])!=a or (old["turn"],old["tier"],old["gold"])!=(event["turn"],1,event["gold"]):
                raise ValueError("Scripted choice did not reference its actual pre-action state")
            if a==3 and new["tier"]!=2:raise ValueError("Missing early paid tier")
            if a!=3 and new["buys"]<=old["buys"]:raise ValueError("Missing real minion purchase")
            event["post"]=new
        return result
    with patch.object(c,"observation",track),patch.object(c,"step",accepted):
        rows,cost,data=base.play(study.engine,field,wrapper,key,32,training,seed)
    keep=None if not training else torch.ones(len(data["lane"]),dtype=torch.bool)
    for h,(g,event) in enumerate(zip(rows,wrapper.events,strict=True)):
        g["course_assignment"]=wrapper.plan[h];g["pivot"]=event
        if event:
            assert g["actions"][event["index"]]==event["executed"]
            if training:
                ix=torch.where(data["lane"]==h)[0]
                assert len(ix)==wrapper.effective[h] and int(data["action"][ix[event["nontrivial"]-1]])==event["executed"]
                keep[ix[:event["nontrivial"]]]=False
    if training:
        cost["all_nontrivial"]=len(keep)
        cost["excluded_through_scripted_pivot"]=int((~keep).sum())
        data={k:v[keep] for k,v in data.items()}
    return rows,cost,data


def receipt(s,i):return OUT/str(s)/f"update-{i:03}.json"


def restore(cat,s,i):
    model,opt=train.restore(cat,s,"whole",0)
    if i:
        ck=mix.read(receipt(s,i))["checkpoint"];path=Path(ck["path"])
        r.train.old.expect_sha(path,ck["sha256"])
        z=torch.load(path,map_location="cpu",weights_only=True)
        if (z["s"],z["i"],z["next_key"],z["native"])!=(s,i,train.KEYS[s]+128*(i+1),study.repair.NEW):
            raise ValueError("Incorrect course sampler or rule state")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
    return model,opt


def protocol():
    prior=mix.read(train.OUT/"investment-initial/results.json")
    evidence={}
    for s in train.KEYS:
        tapes=train.OUT/"investment-initial"/str(s)/"natural"
        rows=sum((c.read_gz(path)["rows"] for path in sorted(tapes.glob("*.gz"))),[])
        paid=[g["roots"]["pay"] for g in rows if "pay" in g["roots"]]
        assert len(rows)==128 and len(paid)==prior["paired"][f"{s}-wait_turn"]["exposed"]
        evidence[s]=dict(n=len(rows),paid=len(paid),first_cash_from_one=sum(v["tier"]==1 for v in paid))
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),native=study.repair.NEW,
        baseline=r.train.sha(train.OUT/"protocol.json"),attribution=r.train.sha(train.OUT/"investment-initial/results.json"),
        evidence=evidence,keys=train.KEYS,updates=END,normal_dev=mix.DEV_BLOCKS,
        fixed_course_evaluation=[631_735_037+64*j for j in range(4)],
        hypothesis="After removing the position-limit dependency, both greedy initializers paid only from tier 2 "
        "in 128 ordinary starts each. The old action-stratified experiment only targeted menus where pay and refresh "
        "each already had >=.02 probability and weighted the entire continuation by current action probability. "
        "Here train the ability to operate at genuinely rare, early paid states even if the actor assigns fee "
        "effectively zero mass. No attempt to update the timing decision using imposed actions.",
        course="Every update uses the SAME 32 ordinary full-native openings as the ongoing whole-order arm, same "
        "public model, inherited optimizer, mixture decoder and reward. Before seeing any menu or outcome assign "
        "eight ordinary and exactly three per arm x target turn 2..5. For a pay or buy assignment take first "
        "natural tier-one menu in that turn with positive legal fee and a legal minion purchase with positive "
        "posted price such that the wallet cannot immediately pay both. Force precisely one upgrade, or choose "
        "the originally highest-scored qualifying minion and buy it. At all other decisions the sampled actor "
        "controls the seat. Keep the true paid cost, hand and roster. No grafted resources or weaker opponents. "
        "Exclude every decision up to AND including the forced action from PPO and value loss for that hall; "
        "rehearsal and never-triggered halls keep every real on-policy decision. No reinforcement target for the "
        "imposed choice. Whole-hall count and key schedule matched; report unequal effective decisions, optimizer "
        "draws and cost. Atomic checkpoints and raw training tapes on E. Forced payment is never autonomy evidence.",
        evaluation="Fixed 64 updates both seeds. First compare three greedy continuations (initializer, same-budget "
        "whole ordinary 64 and course 64) from identical init-policy prefixes/own source draws on 128 NEW native "
        "openings per seed, allocated evenly to turns 2..5. Run both pay and reasonable buy at the same root "
        "and let each continuation play to terminal. No qualifying menu: keep denominator and original identical "
        "outcome. Require >=48 eligible roots per seed, positive pay-branch improvement vs both ordinary64 and "
        "initializer in each seed, equal-seed paid gain vs ordinary64 >=.10 and lower paired 95% >0, and buy-branch "
        "gain vs ordinary64 no worse than -.20 point in either seed, before further use as an early-after-payment "
        "continuation. Report its own pay-vs-buy difference overall and T2/3 and T4/5 (descriptive). Additionally "
        "evaluate true normal, fully autonomous starts vs matched ordinary64, initializer and both original parents "
        "on native/historical supports. A useful continuation alone cannot demonstrate an optimal investment or "
        "authorize supervised upgrade preferences. No source holdout or new formal confirmation at this stage."))


def run():
    field,cat,_,_=study.inputs();models={}
    for i in range(1,END+1):
        for s in train.KEYS:
            if base.paused():return
            dst=receipt(s,i)
            if dst.exists():continue
            if s not in models:models[s]=restore(cat,s,i-1)
            model,opt=models[s];key=train.KEYS[s]+128*i;start=time.monotonic()
            rows,cost,data=collect(field,model,model,s,key,True)
            if i==1:
                reference=c.read_gz(train.receipt(s,"whole",1).with_suffix(".json.gz"))
                for g,b in zip(rows,reference,strict=True):
                    assert g["native_seed"]==b["native_seed"]
                    if g["pivot"]:
                        j=g["pivot"]["index"];assert g["actions"][:j]==b["actions"][:j]
                    else:assert g["actions"]==b["actions"] and g["placement"]==b["placement"]
            metrics=base.update(model,opt,data,key,32);del data
            path=RUN/str(s)/f"update-{i:03}.pt"
            store.durable(path,lambda fd:torch.save(dict(i=i,s=s,native=study.repair.NEW,next_key=key+128,
                model=model.state_dict(),optimizer=opt.state_dict()),fd))
            tape_path=path.with_suffix(".json.gz")
            tape=c.gzip_write(tape_path,rows)
            forced={k:sum(bool(g["pivot"] and g["pivot"]["arm"]==k) for g in rows) for k in ("pay","buy")}
            store.freeze(dst,dict(i=i,s=s,key=key,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),forced=forced,
                tape=dict(path=str(tape_path),sha256=tape),cost=cost,seconds=time.monotonic()-start,**metrics))
            print(s,i,forced,metrics["decisions"],cost["excluded_through_scripted_pivot"],flush=True)
    store.freeze(OUT/"locked.json",{s:mix.read(receipt(s,END))["checkpoint"] for s in train.KEYS})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","train"))
    args=cli.parse_args();protocol()
    if args.mode=="train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),train.native_support():run()
