"""Check whether natural play supports learning how to operate a Timewarped engine after acquisition."""
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze

OUT=BASE/"timewarp-followthrough-v1"
DATA=BASE/"goal-conditioned-recruit-v1"
S15=Path.home()/".local/share/heartstone-37.2"
GROUPS=(("BG34_Giant_032","BG34_Giant_006","BG37_Giant_835"),("BG37_Giant_815",),
        ("BG34_Giant_319",),("BG37_Giant_894",),("BG37_Giant_902",),("BG37_Giant_500",),
        ("BG37_Giant_503","BG34_Giant_205"),("BG34_PreMadeChamp_011",))
NAMES=("deploy_owned","open_slot_for_owned","buy_followup","play_or_buy_for_trigger","sell_owned_engine")
FILES=("new372_d.rs","tw_quilboar_neutral.rs","tw_elementals.rs","tw_murlocs_mechs.rs","tw_demons.rs","mod.rs")


def read(path):return json.loads(path.read_bytes())


class Semantics:
    def __init__(self,engine):
        cards=json.loads(engine.catalog_json())
        self.engine=np.zeros((engine.N_CARDS,len(GROUPS)),bool)
        self.tier=np.zeros(engine.N_CARDS,int)
        self.tavern=np.zeros(engine.N_CARDS,bool)
        self.death=np.zeros(engine.N_CARDS,bool)
        self.gem=0
        for v in cards:
            i=v["cid"]+1;name=v.get("normal_id") or v["id"]
            self.tier[i]=v["tier"] or 0
            self.tavern[i]=v["kind"]=="tavern_spell" and self.tier[i]>0 and not v["id"].startswith("BG31_HERO_801pt")
            txt=re.sub(r"<[^>]*>","",v["text"] or "").lower()
            self.death[i]=v["kind"]=="minion" and ("deathrattle:" in txt or "rally:" in txt)
            if v["id"]=="BG20_GEM":self.gem=i
            for k,group in enumerate(GROUPS):
                if name in group:
                    if not v["scripted"] or not v["implemented"]:raise ValueError("Named mechanism not implemented")
                    self.engine[i,k]=True
        if not self.gem or not self.engine.any(0).all():raise ValueError("Missing rule mapping")
        layout=dict(engine.layout())
        self.board_start=layout["GLOBAL_F"]+layout["N_QUESTS"]*layout["QUEST_F"]+layout["PENDING_KINDS"]
        self.pending=self.board_start-layout["PENDING_KINDS"]
        if (layout["MINION_F"],layout["ITEM_F"],layout["A_PLAY"],layout["A_MAGNETIZE"],layout["A_MOVE"])!=(34,43,46,126,196):
            raise ValueError("Observation or action layout changed")

    def flags(self,zone,ids,highest):
        m=zone[:,:,1]>0;race=zone[:,:,30:41]>0
        if race.shape[-1]!=11:raise ValueError("Wrong dynamic race bits")
        tier=self.tier[ids]
        tavern=self.tavern[ids]|((ids==self.gem)&(np.rint(zone[:,:,10]*6)==4))
        return np.stack((m&race[:,:,3],m&race[:,:,7],(tier>=1)&(tier<=3),m&~race.any(2),
            (ids>0)&(tier<=highest[:,None]),self.death[ids],tavern,np.zeros_like(m)),axis=2)

    def features(self,f,ids,sham):
        n=len(f);base=self.board_start
        board=f[:,base:base+7*34].reshape(n,7,34)
        base+=7*34;hand=f[:,base:base+10*43].reshape(n,10,43)
        base+=10*43;shop=f[:,base:base+8*43].reshape(n,8,43)
        b,h,s=ids[:,:7],ids[:,7:17],ids[:,17:25]
        engines=self.engine[b]
        held=self.engine[h].any(2);placed=engines.any(2)
        active=engines.any(1)
        if sham:active=np.roll(active,1,axis=1)
        highest=np.rint(6*board[:,:,4]).max(1)
        hand_supply=(self.flags(hand,h,highest)&active[:,None,:]).any(2)
        shop_supply=(self.flags(shop,s,highest)&active[:,None,:]).any(2)
        buys_trigger=active[:,7]&(board[:,:,22]>0).any(1)  # Demon or All in the live race field.
        x=np.zeros((n,245,len(NAMES)),np.float32)
        x[:,46:126,0]=np.repeat(held,8,axis=1)
        x[:,16:23,1]=~placed&(b>0)&((b>0).all(1)&held.any(1))[:,None]
        x[:,8:16,2]=shop_supply
        x[:,46:126,3]=np.repeat(hand_supply,8,axis=1)
        x[:,8:16,3]=buys_trigger[:,None]
        x[:,16:23,4]=placed
        return x


def block(sem,s,i):
    rec=DATA/str(s)/f"block-{i:03d}.json";meta=read(rec);file=Path(meta["arrays"])
    tape=rec.with_suffix(".json.gz")
    if digest(file)!=meta["sha256"] or digest(tape)!=meta["tapes_sha256"]:raise ValueError("Archived cohort changed")
    games=json.loads(gzip.decompress(tape.read_bytes()))["games"]
    roots=[g["native_seed"] for g in games[0]]
    if roots!=[g["native_seed"] for g in games[1]] or len(set(roots))!=32:raise ValueError("Missing matched original lobby")
    ranks=np.array([[v["placement"] for v in side] for side in games])
    gradients=np.zeros((2,2,32,len(NAMES)));seen=np.zeros((32,6),int)
    with np.load(file) as a:
        f=a["f"];ids=a["ids"];tag=a["tag"];acts=a["act"];sides=a["side"];ref=a["reference"]
        keep=np.flatnonzero((tag[:,1]>=6)&(tag[:,1]<=14)&(f[:,1]==0)&(f[:,sem.pending]>0)&sem.engine[ids[:,:17]].any((1,2)))
        for start in range(0,len(keep),256):
            ix=keep[start:start+256];lane,t,k=tag[ix].T;act=acts[ix];side=sides[ix];order=np.arange(len(ix))
            if any(games[b][j]["actions"][step]!=action for b,j,step,action in zip(side,lane,k,act,strict=True)):
                raise ValueError("Action tape and pre-action state differ")
            log=ref[ix].astype(float);prob=np.exp(log-log.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
            for rotated in (0,1):
                x=sem.features(f[ix],ids[ix],rotated)
                expected=np.einsum("na,nak->nk",prob,x)
                chosen=x[order,act]
                np.add.at(gradients[rotated],(side,lane),chosen-expected)
                if not rotated:
                    overlap=(expected>=.04)&(expected<=.96)
                    follows=overlap[:,2:4].any(1)
                    flags=np.column_stack((np.ones(len(ix)),overlap.any(1),follows,
                        (overlap[:,2:4]*chosen[:,2:4]).any(1),overlap[:,0],chosen[:,0]))
                    np.add.at(seen,lane,flags.astype(int))
    y=-ranks+2.1*(ranks==1)
    score=gradients[:,0]-gradients[:,1]
    return np.array(roots,np.uint64),score,seen,np.stack((y[0]-y[1],ranks[1]-ranks[0],(ranks[0]==1).astype(int)-(ranks[1]==1)))


def main():
    sys.path.insert(0,str(S15/".venv/Lib/site-packages"))
    import taverngym as engine
    if engine.build_info()["source_hash"]!="6c2afe6701810e7c":raise ValueError("Unexpected receiver")
    out=OUT;out.mkdir(exist_ok=True)
    parts=read(BASE/"outcome-batch-support-v1/protocol.json")["parts"]
    freeze(out/"protocol.json",dict(driver=digest(Path(__file__)),rules={str(f):digest(S15/"alternative/crates/taverngym/src/content"/f) for f in FILES},
        version=engine.build_info()["source_hash"],groups=GROUPS,features=NAMES,parts=parts,
        paper="Blizzard Season 15 release notes, https://hearthstone.blizzard.com/en-us/news/24316976/ . Numerical effects and triggers fixed to the pinned native 37.2 build.",
        question="Prior Timewarp studies changed the purchased menu or sequence. Earlier seven-engine training covered ordinary Brann, end-of-turn multiplier and Tavern-spell engines. Test subsequent deployment, board-space decisions and repeated matching supply for eleven named seasonal engines specifically after seeing them on the owner's board or hand. Market choice, tier, all prompts and unrelated actions get zero added score. A potential trigger is a pre-action opportunity, not proof of resolving a particular event. Dynamic tribes from visible item and minion bits; tier and printed Deathrattle/Rally are catalog features. Magnetize is excluded.",
        estimator="Entire affected score per native stochastic sibling. Five common additive behavior-logit coordinates. Compare true board-engine to supply correspondence and a one-place cyclic reassignment preserving engine identities and most main effects. Fit unit utility-gradient direction scaled by same fit-only score RMS (floor 1) in each model, independently by seed. Use .5*(utility0-utility1)*(score0-score1); original -rank+2.1*first, also raw-rank and first indicators. Equal roots in fixed 32-origin blocks. Block bootstrap stratified by existing full and six training fields. Derivatives of original stochastic policy, not measured finite policy improvements.",
        gate="Per seed require >=80 distinct origins with overlap on followup buy/play axes and >=24 actually sampled such actions in each fit and held split. Held true utility and raw-rank derivatives positive for each seed, true utility direction better than rotated in both, and lower 95% bound of true utility or true-minus-rotated positive in at least one seed. Only evidence meeting all gates justifies a prospective finite-update normal-lobby trial. No threshold tuning, no sealed data."))
    sem=Semantics(engine);models={};held={};coverage={}
    for s in (19001,29003):
        scores=[];counts=[];ys=[];roots=set()
        for i in range(48):
            ids,x,n,y=block(sem,s,i)
            if roots.intersection(ids.tolist()):raise ValueError("Repeated independent origin")
            roots.update(ids.tolist());scores.append(x);counts.append(n);ys.append(y)
        scores=np.array(scores);counts=np.array(counts);ys=np.array(ys)
        coverage[s]=[dict(origins=len(part)*32,roots=(counts[part]>0).sum((0,1)).tolist(),
            decisions=counts[part].sum((0,1)).tolist()) for part in parts]
        directions=[]
        for role in range(2):
            x=scores[parts[0],role]
            rms=np.maximum(np.sqrt((x*x).mean((0,1))),1)
            g=(.5*ys[parts[0],0,:,None]*x/rms).mean((0,1))
            directions.append(g/max(np.linalg.norm(g),1.e-12)/rms)
        models[s]=np.array(directions).tolist()
        held[s]=(scores[parts[1]],ys[parts[1]])
    freeze(out/"directions.json",models)
    results={};passes=[];support=[]
    fields=np.array([0 if i%2==0 else 1+(i//2)%6 for i in parts[1]])
    for s in (19001,29003):
        x,y=held[s];z=np.einsum("brln,rn->brl",x,np.array(models[s]))
        projected=.5*np.einsum("brl,btl->brt",z,y)/32
        values=np.concatenate((projected,(projected[:,0]-projected[:,1])[:,None,:]),axis=1)
        rng=np.random.default_rng(749381)
        bs=np.concatenate([rng.choice(np.flatnonzero(fields==g),(8000,(fields==g).sum())) for g in np.unique(fields)],axis=1)
        estimate=values.mean(0);ci=np.quantile(values[bs].mean(1),[.025,.975],axis=0)
        enough=all(v["roots"][2]>=80 and v["roots"][3]>=24 for v in coverage[s])
        passes.append(bool(enough and estimate[0,0]>0 and estimate[0,1]>0 and estimate[2,0]>0))
        support.append(bool(ci[0,0,0]>0 or ci[0,2,0]>0))
        results[s]=dict(fit_held_coverage=coverage[s],overlap_pass=enough,derivatives=estimate.tolist(),interval=ci.tolist())
    freeze(out/"results.json",dict(coverage_columns=["owned_seen","any_overlap","supply_overlap","sampled_supply_at_overlap",
        "deploy_overlap","actual_deploy"],rows=["true","rotated","true_minus_rotated"],columns=["utility","rank_gain","first"],
        by_seed=results,qualifies=bool(all(passes) and any(support))))


if __name__=="__main__":main()
