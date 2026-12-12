"""Learn ordinary recruiting on native legal moves, including the value of rearranging one's board."""
import argparse
import math
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import continue_reflector_rules37 as study

base,c,r,mix,store,torch,np = study.base,study.c,study.r,study.mix,study.store,study.torch,study.base.np
L=base.L
OUT=study.OUT.parent/"native-order-ppo-v1"
RUN=study.RUN.parent/OUT.name
ROLES=("direct","whole")
START,END=384,256
KEYS={19001:581_735_037,29003:591_735_037}
NATIVE_FILTER=dict(move_cap=0,cancel_cap=0,no_refreeze=False)


def coefficients(whole):
    n=L.N_BOARD
    matrix=torch.zeros(n*n,n,n)
    for src in range(n):
        for dst in range(n):
            row=matrix[src*n+dst]
            if whole:
                order=list(range(n))
                order.insert(dst,order.pop(src))
                for slot,unit in enumerate(order):
                    row[unit,slot]+=1
                    row[unit,unit]-=1
            else:
                row[src,dst]+=1
                row[src,src]-=1
    return matrix.flatten(1)


class OrderedPolicy(torch.nn.Module):
    def __init__(self,actor,role):
        super().__init__()
        self.actor=actor
        self.slots=torch.nn.Linear(32,L.N_BOARD,bias=False)
        torch.nn.init.zeros_(self.slots.weight)
        self.register_buffer("coefficients",coefficients(role=="whole"))
        self.use_order=True

    def slot_scores(self,f,ids):
        board=f[:,slice(*L.F["board"])].reshape(-1,L.N_BOARD,L.MINION_F)
        cid=ids[:,:L.N_BOARD].long()
        padded=torch.nn.functional.pad(board,(L.ITEM_F-L.MINION_F,0))
        unit=self.actor.unit(torch.cat((torch.asinh(padded),self.actor.card(cid),self.actor.printed[cid]),-1))
        return self.slots(unit)

    def forward(self,f,ids,mask,hero=None):
        scores=self.actor(f,ids,mask,hero)
        nonmove=scores[:,:L.A_MOVE+1]
        move_mask=mask[:,L.A_MOVE+1:]
        count=move_mask.sum(1,keepdim=True).clamp_min(1)
        delta=self.slot_scores(f,ids).flatten(1)@self.coefficients[1:].T
        move=nonmove.max(1,keepdim=True).values-count.log()-.15
        move=move+(4*delta if self.use_order else torch.zeros_like(delta))
        z=torch.cat((nonmove,move.masked_fill(~move_mask,-1e9)),1)
        # The PPO collector and recomputation both use exactly this distribution.
        # Both components preserve the greedy ordering; the floored warm component permits exploration.
        warm=z.log_softmax(1)+math.log(.4)
        cold=(z/.35).log_softmax(1)+math.log(.6)
        return torch.logaddexp(warm,cold)

    def value(self,f):
        return self.actor.value(f)


def native_support():
    return patch.object(base.p,"filter_spec",lambda:SimpleNamespace(cfg=SimpleNamespace(**NATIVE_FILTER)))


def receipt(s,role,i):
    return OUT/str(s)/role/f"update-{i:03}.json"


def restore(cat,s,role,i):
    actor,opt=base.restore(cat,s,START)
    model=OrderedPolicy(actor,role)
    opt.add_param_group(dict(params=model.slots.parameters(),lr=.0008))
    if i:
        rec=mix.read(receipt(s,role,i))["checkpoint"]
        path=Path(rec["path"])
        r.train.old.expect_sha(path,rec["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["role"],state["i"],state["next_key"],state["native"])!=(s,role,i,KEYS[s]+128*(i+1),study.repair.NEW):
            raise ValueError("Wrong order policy, optimizer or next native sample")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
    return model,opt


def protocol():
    evidence=study.OUT.parent/"compact-move-allowance-v1/results.json"
    if not mix.read(evidence)["prioritize_order_training"]:raise ValueError("No verified reliance on trainer move cap")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),evidence=r.train.sha(evidence),native=study.repair.NEW,
        rules=mix.dev.exam.fnd.store.old.full_rules(),filter=NATIVE_FILTER,roles=ROLES,seeds=KEYS,
        start={s:study.control.state_at(s,START) for s in KEYS},updates=END,origins_per_update=32,
        fresh_keys=[601_735_037+64*i for i in range(16)],
        intervention="Train complete public recruit policies on the native legal set; no trainer move/cancel/refreeze "
        "quotas in either training or deployment. Retain the same original native 50-action rules, Timewarp and "
        "185-source unscaled field. At original update 384 an unmodified frozen policy selected no paid upgrade in "
        "128 new full-move games per seed; native funded turn caps were reached in every game. Replace its symmetric "
        "move scores in both training arms, retaining all economic choices, policy weights and inherited AdamW state. "
        "A shared zero-initialized per-unit seven-slot preference gives exactly the same initial action probabilities "
        "and initial greedy non-move behavior to both arms. The direct arm scores just the mover's new minus old slot "
        "value. The whole arm scores the sum of changes for every unit displaced by the native remove-and-insert "
        "operation. Since every greedy move must increase that board's scalar slot utility, a pure sequence on a "
        "fixed warband cannot profitably cycle. All legal moves remain eligible stochastically. This property is an "
        "architectural prior, not learned tactical evidence. No fixed best board, family of purchases or upgrade rule.",
        learning="For both roles, move logit = best legal nonmove logit - log(number of legal moves) - .15 + 4*"
        "slot_score_difference. Other logits inherited. Fit the complete policy with the exact 40% ordinary and "
        "60% temperature-.35 softmax mixture for action sampling and PPO log probabilities; both components "
        "share the same argmax. The scheduled 32 whole native games, rank CE, unmodified rank plus first utility, "
        "minibatch RNG, two-pass KL rule and clip follow compact PPO. New slot head AdamW .0008; original actor "
        "and optimizer .00018. Log actual effective draws. No search, labels, private inputs or reward for paying.",
        evaluation="Frozen 256-update endpoint per seed and role. Diagnose initial and update 64 on development only. "
        "Use the prior 192 ordinary development openings; re-execute the original two 6M parents with the same pure "
        "native support, retain the corrected canonical-filter parents for the original formal standard. Include the "
        "untouched compact 384 without filtering, the shared zero-slot initializer and, with each endpoint's other "
        "weights fixed, zero its order logits for attribution. Primary whole arm must beat both native parents, "
        "own canonical parent, own zero-slot initializer and equal-budget direct on mean for each seed, mean gain "
        "vs own native parent >=.20, >=1 first, >=32 naturally paid games, >=16 paid-then-buy-and-play games and "
        "<=10% roots with a native cap close at >=3 gold per seed. Order-specific gains vs endpoint zero-slot are "
        "reported independently. Never attribute the initialization's effect to learning. Only after a joint pass "
        "lock both weights and use the disjoint 512 new training-bank openings with identical comparisons and gates. "
        "Formal 40/39-source rank, championship and safety gates plus payment attribution remain additional."))


def fixture(field,cat):
    checks={}
    for s in KEYS:
        a,_=restore(cat,s,"direct",0);b,_=restore(cat,s,"whole",0)
        key=KEYS[s]+96
        aa,cost,x=base.play(study.engine,field,a,key,4,True,s)
        bb,other,y=base.play(study.engine,field,b,key,4,True,s)
        assert aa==bb and cost==other and all(torch.equal(x[k],y[k]) for k in x)
        use=torch.where(x["mask"][:,197:].any(1))[0][:64]
        assert len(use)>=16
        ff,ids,mask,hero=(x[k][use] for k in ("f","ids","mask","hero"))
        raw=b(ff,ids,mask,hero)
        assert torch.allclose(raw.exp().sum(1),torch.ones(len(raw)),atol=1e-5)
        assert (raw.argmax(1)<=196).all() and (raw[:,197:].exp()[mask[:,197:]]>0).all()
        z=raw[:,197:][mask[:,197:]].mean()
        z.backward()
        assert 0<float(b.slots.weight.grad.norm())<1e5
        # Verify every native (from,to) permutation against explicit remove/insert on fixed scores.
        probe=torch.randn(7,7,generator=torch.Generator().manual_seed(s))
        inferred=(probe.flatten()@b.coefficients.T).reshape(7,7)
        for src in range(7):
            for dst in range(7):
                p=list(range(7));p.insert(dst,p.pop(src))
                new=probe[p,:];d=new.diagonal().sum()-probe.diagonal().sum()
                reverse=(new.flatten()@b.coefficients.T).reshape(7,7)[dst,src]
                assert torch.allclose(inferred[src,dst],d,atol=2e-6) and abs(float(d+reverse))<2e-6
        checks[s]=dict(identical_roots=len(aa),decisions=len(x["act"] if "act" in x else x["action"]),
                       eligible_move_menus=len(use),gradient=float(b.slots.weight.grad.norm()),native_permutations=49,
                       native_mask_equals_filter=all(not v for v in NATIVE_FILTER.values()))
    store.freeze(OUT/"engineering.json",checks)


def train(field,cat):
    models={}
    for i in range(1,END+1):
        for s in KEYS:
            for role in ROLES:
                if base.paused():return
                dst=receipt(s,role,i)
                if dst.exists():continue
                if (s,role) not in models:models[s,role]=restore(cat,s,role,i-1)
                model,opt=models[s,role]
                key=KEYS[s]+128*i;start=time.monotonic()
                rows,cost,data=base.play(study.engine,field,model,key,32,True,s)
                if i==1 and role=="whole" and rows!=c.read_gz(receipt(s,"direct",i).with_suffix(".json.gz")):
                    raise ValueError("Same starting logits failed paired full-batch parity")
                metrics=base.update(model,opt,data,key,32)
                del data
                path=RUN/str(s)/role/f"update-{i:03}.pt"
                store.durable(path,lambda fd:torch.save(dict(s=s,role=role,i=i,native=study.repair.NEW,next_key=key+128,
                       model=model.state_dict(),optimizer=opt.state_dict()),fd))
                tape=c.gzip_write(dst.with_suffix(".json.gz"),rows)
                store.freeze(dst,dict(i=i,s=s,role=role,key=key,cost=cost,tape=tape,
                    checkpoint=dict(path=str(path),sha256=r.train.sha(path)),absolute=mix.dev.score(rows),
                    seconds=time.monotonic()-start,**metrics))
                print(i,s,role,metrics["decisions"],metrics["paid_in_batch"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(receipt(s,role,END))["checkpoint"] for s in KEYS for role in ROLES})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","fixture","train"))
    args=parser.parse_args();protocol()
    if args.mode!="register":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),native_support():
            field,cat,_,_=study.inputs()
            if not (OUT/"engineering.json").exists():fixture(field,cat)
            if args.mode=="train":train(field,cat)
