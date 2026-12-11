"""Learn incremental board changes caused by observed native minion plays, including resolved targets."""
import argparse
import hashlib
from pathlib import Path

import collect_goal_recruit37 as d

r,np,c,mix,store,L=d.r,d.np,d.c,d.mix,d.store,d.L
OUT=mix.research.OUT/"native-play-effects-v1"
WORDS=("battlecry","deathrattle","summon","after you play","after you summon","end of your turn","gain","give",
       "double","extra","trigger","attack","health","consume","permanently","magnetic","tavern spell","different")
TURNS=tuple(range(5,14))
CARD_PENALTY=10.


class Encoder:
    def __init__(self,catalog):
        tribes=sorted({q for item in catalog.cards.values() for q in item["races"] if q!="ALL"})
        self.words=np.zeros((max(catalog.cards)+1,len(WORDS)))
        self.tribes=np.zeros((len(self.words),len(tribes)))
        for i,card in catalog.cards.items():
            txt=" ".join((card.get("text") or "").lower().split())
            self.words[i]=[word in txt for word in WORDS]
            self.tribes[i]=[q in card["races"] or "ALL" in card["races"] for q in tribes]

    def encode(self,f,board_ids,item,card):
        n=len(f);board=f[:,slice(*L.F["board"])].reshape(n,L.N_BOARD,L.MINION_F)
        count=board[:,:,0].sum(1)
        atk_hp=np.maximum(0,item[:,10:12]*10)
        x=np.column_stack((np.ones(n),f[:,0],f[:,10],count/7,np.log1p(atk_hp)/4,item[:,13],item[:,14],
            self.words[card],self.tribes[card]))
        card_tags=self.words[card];board_tags=self.words[board_ids].sum(1)
        races=self.tribes[board_ids].sum(1)
        matches=np.any((self.tribes[board_ids]*self.tribes[card,None,:])>0,axis=2).sum(1)
        body=np.maximum(0,10*board[:,:,1:3].sum((1,2)))
        joint=(card_tags[:,[0,2,6,7,13,16,17],None]*board_tags[:,None,[0,2,3,4,6,7,8,9,10]])/4
        rich=np.column_stack((x,np.log1p(body)/6,f[:,5],f[:,7],board_tags/4,races/4,matches/7,
            (board_ids==card[:,None]).sum(1),self.tribes[card]*races/4,joint.reshape(n,-1)))
        return x,rich


def extract(s,i,enc):
    path=d.OUT/str(s)/f"block-{i:03d}.json";meta=mix.read(path)
    r.train.old.expect_sha(Path(meta["arrays"]),meta["sha256"])
    tape=path.with_suffix(".json.gz");r.train.old.expect_sha(tape,meta["tapes_sha256"]);games=c.read_gz(tape)["games"]
    with np.load(meta["arrays"],allow_pickle=False) as a:
        f=a["f"];ids=a["ids"];tag=a["tag"];acts=a["act"];side=a["side"]
    next_ordinary={};future=np.full(len(f),-1)
    for j in range(len(f)-1,-1,-1):
        lane,t,step=map(int,tag[j]);key=(int(side[j]),lane,t)
        future[j]=next_ordinary.get(key,-1)
        if f[j,L.F["pending"][0]]>0:next_ordinary[key]=j
    stat=dict(attempts=0,matched=0,no_observed_next_ordinary=0,intervening_other_action=0,target_resolutions=0)
    starts=[];ends=[];slots=[];all_cards=[];hand=f[:,slice(*L.F["hand"])].reshape(len(f),L.N_HAND,L.ITEM_F)
    board=f[:,slice(*L.F["board"])].reshape(len(f),L.N_BOARD,L.MINION_F)
    offered=ids[:,L.N_BOARD:L.N_BOARD+L.N_HAND]
    candidates=np.flatnonzero((acts>=L.A_PLAY)&(acts<L.A_MAGNETIZE)&np.isin(tag[:,1],TURNS)&(f[:,10]>=.49)&(f[:,L.F["pending"][0]]>0))
    for j in candidates:
        loc=(int(acts[j])-L.A_PLAY)//L.N_POS
        if hand[j,loc,1]<=0:continue
        card=int(offered[j,loc]);all_cards.append(card);stat["attempts"]+=1
        k=future[j];lane,t,step=map(int,tag[j]);tape=games[int(side[j])][lane]["actions"]
        if not card or tape[step]!=acts[j]:raise ValueError("Missing played public entity or shifted action")
        if k<0:stat["no_observed_next_ordinary"]+=1;continue
        end=int(tag[k,2])
        if end<=step:raise ValueError("Next ordinary observation precedes the play")
        if any(not L.A_CHOOSE<=x<L.A_PLAY for x in tape[step+1:end]):
            stat["intervening_other_action"]+=1;continue
        starts.append(int(j));ends.append(int(k));slots.append(loc);stat["matched"]+=1
        stat["target_resolutions"]+=int(end>step+1)
    j=np.array(starts,int);k=np.array(ends,int);sl=np.array(slots,int)
    card=offered[j,sl];item=hand[j,sl]
    before=np.rint(10*board[j,:,1:3].sum((1,2)));after=np.rint(10*board[k,:,1:3].sum((1,2)))
    body=np.rint(10*item[:,10:12].sum(1));extra=after-before-body
    x,rich=enc.encode(f[j],ids[j,:L.N_BOARD],item,card)
    return dict(x=x,rich=rich,card=card,y=np.arcsinh(extra/5),extra=extra,lane=tag[j,0],all_cards=np.asarray(all_cards),stat=stat)


def coefficients(x,card,y,num):
    # Eliminate per-card intercepts analytically, with a fixed small-count shrinkage.
    counts=np.bincount(card,minlength=num);den=counts+CARD_PENALTY
    sums=np.zeros((num,x.shape[1]));np.add.at(sums,card,x)
    sy=np.bincount(card,weights=y,minlength=num)
    penalty=np.full(x.shape[1],20.);penalty[0]=.01
    beta=np.linalg.solve(x.T@x+np.diag(penalty)-sums.T@(sums/den[:,None]),x.T@y-sums.T@(sy/den))
    off=(sy-sums@beta)/den
    if not np.isfinite(beta).all() or not np.isfinite(off).all():raise ValueError("Unstable fit")
    return dict(beta=beta.tolist(),offset={str(k):v for k,v in enumerate(off) if counts[k]})


def prediction(x,card,model):
    return x@np.array(model["beta"])+np.array([model["offset"].get(str(int(i)),0.) for i in card])


def train(blocks,n):
    card=np.concatenate([b["card"] for b in blocks]);all_cards=np.concatenate([b["all_cards"] for b in blocks])
    seen=np.bincount(all_cards,minlength=n);known=np.bincount(card,minlength=n);y=np.concatenate([b["y"] for b in blocks])
    supported=np.flatnonzero((known>=8)&(known>=.80*seen))
    return dict(rows=len(y),attempts=len(all_cards),nonzero=int((y!=0).sum()),supported=supported.tolist(),
        models={mode:coefficients(np.concatenate([b[mode] for b in blocks]),card,y,n) for mode in ("x","rich")})


def compare(blocks,weights):
    totals=[];stats={};distinct=set();nonzero=0
    for b in blocks:
        for key,count in b["stat"].items():stats[key]=stats.get(key,0)+count
        keep=np.isin(b["card"],weights["supported"]);y=b["y"][keep];cards=b["card"][keep]
        loss=np.stack([y*y,*[(y-prediction(b[k][keep],cards,weights["models"][k]))**2 for k in ("x","rich")]],axis=1)
        distinct.update(cards[b["extra"][keep]!=0].tolist());nonzero+=int((y!=0).sum())
        units=np.zeros((d.N,4))
        np.add.at(units,b["lane"][keep],np.column_stack((loss,np.ones(len(y)))))
        totals.extend(units)
    totals=np.array(totals);roots=np.array(totals)
    used=roots[:,3]>0;root=roots[used,:3]/roots[used,3:4]
    def gains(mean):
        return np.stack((1-mean[...,1]/mean[...,0],1-mean[...,2]/mean[...,1]),axis=-1)
    rng=np.random.default_rng(51991)
    bands=np.quantile(gains(root[rng.integers(len(root),size=(8000,len(root)))].mean(1)),[.025,.975],axis=0).T
    return dict(denominators=stats,supported_rows=int(totals[:,3].sum()),supported_roots=int(used.sum()),all_roots=len(roots),
        positive_or_negative_effects=nonzero,distinct_effect_cards=len(distinct),mse=root.mean(0).tolist(),
        relative_reduction=gains(root.mean(0)).tolist(),ci95=bands.tolist())


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,_,catalog,_,ref=r.train.field.inputs();enc=Encoder(catalog)
        protocol=OUT/"protocol.json"
        store.freeze(protocol,dict(code=r.train.sha(Path(__file__)),archive=r.train.sha(d.OUT/"data-protocol.json"),
            native=engine.build_info()["source_hash"],catalog=hashlib.sha256(engine.catalog_json().encode()).hexdigest(),words=WORDS,
            population="Both independent native behavior siblings. An actual minion PLAY at tavern tier >=3, regular recruit turns 5..13. Pair its pre-action observation to the first later recorded ordinary decision in that same round. Allow only accepted Choose replies in between. Record denominator and exclusion reason including missing final decision and other intervening actions. Full play effects may include triggered effects from the board, powers, or choices; not unique-entity attribution. Gold, survival and final rank do not enter target.",
            evidence="In four fitting blocks/seed there were 2,438/1,114 eligible minion plays, including 304/187 nonzero extra-body observations at an immediately adjacent decision, 180/117 gains of at least five additional attack-plus-health. Some cards need target resolution; those with only native Choose replies before the next measured ordinary state are included.",
            target="asinh((visible board attack+health after - visible board attack+health before - played hand minion attack+health before)/5). Omit non-minion spells and magnetizations. Actor-side features all public at action time. Estimate gains or losses over the body's own immediate stats, without converting them to preferred actions.",
            design="Per seed fit 36 existing blocks. Fix continuous ridge 20 except intercept .01, per-native-card shrinkage 10. Basic candidate includes printed IDs, stats, race, text flags, tier, turn and board occupancy. Rich adds current own board race and mechanic counts and proposed-card/board interactions. Learn all weights before opening the 12 previously exposed offline development blocks (source groups 2,4,6). Use only card IDs with >=8 training completions and >=80% observed retention at deployment; publish coverage and excluded trajectories.",
            gate="For each seed in the held blocks require >=128 supported roots and >=12 supported card IDs with nonzero measured effects. Basic model must reduce root-equal transformed MSE by >=10% against zero extra effect and its root bootstrap lower bound exceed zero in both seeds. Rich eligible only if it also improves over basic by >=2% with positive lower bounds in both seeds. These criteria lock whether a learned forecast may be tested as a feature for native recruiting. Real rank gain requires subsequent matched ordinary trials; no action receives a reward just for predicted growth."))
        if register:return
        for s in d.SEEDS:
            path=OUT/str(s)/"weights.json"
            if path.exists():continue
            blocks=[]
            for i in range(d.BLOCKS):
                if (mix.research.RUN/"pause.requested").exists():return
                if i%4!=3:blocks.append(extract(s,i,enc))
            store.freeze(path,train(blocks,len(enc.words)))
        store.freeze(OUT/"locked.json",{s:r.train.sha(OUT/str(s)/"weights.json") for s in d.SEEDS})
        results={}
        for s in d.SEEDS:
            blocks=[]
            for i in range(3,d.BLOCKS,4):
                if (mix.research.RUN/"pause.requested").exists():return
                blocks.append(extract(s,i,enc))
            results[s]=compare(blocks,mix.read(OUT/str(s)/"weights.json"))
        ok=all(v["supported_roots"]>=128 and v["distinct_effect_cards"]>=12 and
            v["relative_reduction"][0]>=.10 and v["ci95"][0][0]>0 for v in results.values())
        rich=ok and all(v["relative_reduction"][1]>=.02 and v["ci95"][1][0]>0 for v in results.values())
        store.freeze(OUT/"held.json",dict(by_seed=results,eligible_basic=bool(ok),eligible_context=bool(rich)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--register",action="store_true")
    main(p.parse_args().register)
