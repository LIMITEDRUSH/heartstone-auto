"""Compare ways of leaving an actually recurring, publicly identical cancelled prompt."""
import argparse
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import train_native_order37 as train

study,base,c,r,mix,store,np,torch,L=train.study,train.base,train.c,train.r,train.mix,train.store,train.np,train.torch,train.L
OUT=train.OUT/"repeated-cancel"
KEYS=[621_735_037+64*i for i in range(4)]
ROLES=("natural","abandon","answer")


def prior_evidence():
    result={}
    for s in train.KEYS:
        tallies=Counter()
        for key in mix.DEV_BLOCKS:
            path=train.OUT/"evaluation/development-tapes"/f"{s}-initial"/f"{key}.json.gz"
            for row in c.read_gz(path):
                ends=[i for i,a in enumerate(row["actions"]) if a==L.A_END]
                close={v["turn"]:i for v,i in zip(row["end_turn"],ends,strict=True)}
                for cap in row["cap_closes"]:
                    if cap["gold"]<3:continue
                    i=close[cap["turn"]];tail=row["actions"][i-6:i]
                    tallies["funded_native_closes"]+=1
                    tallies["three_identical_proposal_cancel_pairs"]+=len(tail)==6 and tail[1::2]==[L.A_CANCEL]*3 and len(set(tail[::2]))==1
        result[s]=dict(tallies)
    return result


def protocol():
    evidence=prior_evidence()
    if any(v["three_identical_proposal_cancel_pairs"]<24 for v in evidence.values()):raise ValueError("Sparse observed loops")
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),evidence=evidence,
        initializer=r.train.sha(train.OUT/"evaluation/initial/results.json"),keys=KEYS,roles=ROLES,block=32,
        question="After restoring ordinary economy, actual cap closes with unspent gold often end in the same "
        "native proposal/cancel sequence three consecutive times. The current compact actor omits the owner's "
        "pending source card and its choice-entity score is additive in the pooled context. Is there measurable "
        "payoff from abandoning a just-cancelled proposal, or instead answering its repeated identical prompt?",
        design="Fixed zero-order-initialized full-native policies, fresh 185-source openings. Require two accepted "
        "actions: propose in a menu then cancel a cancellable prompt. Activate only if owner-visible fields, "
        "owner card/slot IDs and entire native mask match the earlier origin menu byte-for-byte in the same turn, "
        "and the policy proposes the same action. Abandon selects highest-scoring other legal origin action. "
        "Answer allows the proposal and overrides cancellation only if the identical public prompt recurs at the "
        "next learner decision and the policy again chooses cancel; pick highest legal visible answer. Repeat "
        "throughout the game, no changes elsewhere. Natural performs no override. All outcomes are diagnostic "
        "script comparisons, never human demonstrations or upgrade labels. No hidden data for the controller.",
        criterion="Positive = natural placement minus intervention placement. For each route separately require >=16 "
        "actually changed roots and positive point estimate in both seeds, equal-seed mean gain >=.10 and positive "
        "lower 2.5th bootstrap percentile (two one-sided screens). Use paired independent root resamples with the same "
        "indices in both seeds. Positive result may justify training state memory/target completion on full native "
        "support. No candidate promotion from these results."))


class Chooser(torch.nn.Module):
    def __init__(self,actor,role):
        super().__init__();self.actor=actor;self.role=role
        self.previous=[deque(maxlen=2) for _ in range(32)]
        self.expect=[None]*32
        self.meta=[dict(recurrences=0,overrides=[]) for _ in range(32)]
        self.indices=np.zeros(32,dtype=int)

    def bind(self,obs,own):
        self.now={};self.active=[]
        for slot in own:
            h=int(slot)//8
            f,ids,mask=obs["features"][slot],obs["cards"][slot],obs["action_mask"][slot]
            signature=sha256()
            for x in (f[:L.F["choice"][1]],ids[:L.C["choice"][1]],mask):signature.update(x.tobytes())
            self.now[h]=dict(sig=signature.digest(),turn=round(float(f[0])*20),
                src=int(ids[L.C["pending_src"][0]]),cancellable=bool(mask[L.A_CANCEL]))
            if mask.sum()>1:self.active.append(h)

    def forward(self,f,ids,mask,hero):
        n=len(f);assert n==len(self.active)
        ix=torch.arange(32).clamp(max=n-1)
        logits=self.actor(f[ix],ids[ix],mask[ix],hero[ix])[:n].clone()
        chosen=logits.log_softmax(1).argmax(1).tolist()
        for j,h in enumerate(self.active):
            a=chosen[j];state=self.now[h];previous=self.previous[h];record=self.meta[h]
            expect=self.expect[h];self.expect[h]=None
            recurrence=(len(previous)==2 and previous[-1]["a"]==L.A_CANCEL and previous[-1]["cancellable"]
                and previous[0]["sig"]==state["sig"] and previous[0]["turn"]==state["turn"] and
                previous[0]["a"]==a and a not in (L.A_CANCEL,L.A_END) and not state["cancellable"])
            replace=False
            if recurrence:
                record["recurrences"]+=1
                if self.role=="abandon":replace=True
                if self.role=="answer":self.expect[h]=previous[-1]["sig"]
            if expect==state["sig"] and a==L.A_CANCEL and state["cancellable"]:replace=True
            if replace:
                alt=logits[j].clone();alt[a]=-torch.inf
                b=int(alt.argmax());assert b!=a and mask[j,b]
                if self.role=="answer" and not L.A_CHOOSE<=b<L.A_CHOOSE+L.N_CHOICE:raise ValueError("Not a native prompt response")
                record["overrides"].append(dict(i=int(self.indices[h]),turn=state["turn"],old=a,new=b,
                    source=state["src"] if self.role=="answer" else previous[-1]["src"]))
                logits[j].fill_(-1e9);logits[j,b]=0
        return logits

    def accept(self,actions):
        for h,state in self.now.items():
            self.previous[h].append(dict(**state,a=int(actions[h*8])))
            self.indices[h]+=1


def play(field,actor,key,s,role):
    chooser=Chooser(actor,role)
    observe=c.observation;step=c.step
    def tracked(env,seats,live):
        obs,own,moves=observe(env,seats,live);chooser.bind(obs,own)
        return obs,own,moves
    def accept(env,live,actions,obs):
        result=step(env,live,actions,obs);chooser.accept(actions)
        return result
    with patch.object(c,"observation",tracked),patch.object(c,"step",accept):
        rows,cost,_=base.play(study.engine,field,chooser,key,32,False,s)
    for h,row in enumerate(rows):
        if chooser.indices[h]!=len(row["actions"]):raise ValueError("Missing accepted action")
        row["prompt_recurrence"]=chooser.meta[h]
    return dict(rows=rows,cost=cost)


def summarize(runs):
    base.source_parity(runs)
    absolute={};paired={};decisions={};effects={k:[] for k in ROLES[1:]}
    for s in train.KEYS:
        reference=runs[s,"natural"]
        for k in ROLES:
            group=runs[s,k];rows=sum(group,[])
            if len({g["native_seed"] for g in rows})!=128:raise ValueError("Wrong source cohort")
            changed=0;events=0
            for a,b in zip(sum(reference,[]),rows,strict=True):
                overrides=b["prompt_recurrence"]["overrides"];events+=len(overrides)
                if overrides:
                    changed+=1
                    first=overrides[0];j=first["i"]
                    assert a["actions"][:j]==b["actions"][:j] and a["actions"][j]==first["old"] and b["actions"][j]==first["new"]
                else:assert a["actions"]==b["actions"] and a["placement"]==b["placement"]
            absolute[f"{s}-{k}"]=dict(**mix.dev.score(rows),changed_games=changed,overrides=events,
                    recurrent_games=sum(g["prompt_recurrence"]["recurrences"]>0 for g in rows))
            if k!="natural":
                d=r.compare.compare(group,reference,False);effects[k].append(d)
                paired[f"{s}-{k}"]=r.compare.interval(d)
    for k in ROLES[1:]:
        equal=r.compare.interval(np.mean(effects[k],axis=0))
        passed=(equal["estimate"][0]>=.10 and equal["interval"][0][0]>0 and
                all(absolute[f"{s}-{k}"]["changed_games"]>=16 and paired[f"{s}-{k}"]["estimate"][0]>0 for s in train.KEYS))
        decisions[k]=dict(equal=equal,qualifies=bool(passed))
    return dict(absolute=absolute,paired=paired,decisions=decisions)


def main(run):
    protocol()
    if not run or (OUT/"results.json").exists():return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),train.native_support():
        field,cat,_,_=study.inputs();runs={}
        for s in train.KEYS:
            model=train.restore(cat,s,"whole",0)[0]
            for role in ROLES:
                blocks=runs[s,role]=[]
                for key in KEYS:
                    if base.paused():return
                    dest=OUT/str(s)/role/f"{key}.json.gz"
                    if not dest.exists():c.gzip_write(dest,play(field,model,key,s,role))
                    blocks.append(c.read_gz(dest)["rows"])
        store.freeze(OUT/"results.json",summarize(runs))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","run"))
    main(cli.parse_args().mode=="run")
