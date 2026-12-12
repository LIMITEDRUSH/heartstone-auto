"""Build action-before and outcome-after pairs from verified consecutive native recruitment."""
import gzip
import json
from pathlib import Path

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze

OUT=BASE/"recruit-consequence-pretraining-v1"
RUN=Path("E:/TavernGym-runs/policy-research")/OUT.name
DATA=BASE/"goal-conditioned-recruit-v1"
SEEDS=(19001,29003)
KINDS=("buy","sell","play_minion","play_spell","magnetize","activate","upgrade","refresh")
TARGETS=("gold","hand_count","board_attack","board_health","effective_life","next_turn_extra_gold",
         "spell_attack_health_bonus","gem_attack_health_bonus","tavern_attack_health_bonus")
SCALE=np.array([1,1,5,5,3,1,2,2,5],np.float32)
GROUPS=((0,4,5),(1,),(2,3),(6,7,8))
PAUSE=RUN.parent/"buy-head-v1"/"pause.requested"


def read(path):return json.loads(path.read_bytes())


def select(pack,games,layout,key):
    f,ids,tag,side,act=(pack[k] for k in ("f","ids","tag","side","act"))
    pending=layout["GLOBAL_F"]+layout["N_QUESTS"]*layout["QUEST_F"]
    b=pending+layout["PENDING_KINDS"];h=b+7*34;s=h+10*43
    board=f[:,b:h].reshape(-1,7,34);hand=f[:,h:s].reshape(-1,10,43);shop=f[:,s:s+8*43].reshape(-1,8,43)
    ordinary=f[:,pending]>0
    next_regular={};targets=np.full(len(f),-1,int)
    for j in range(len(f)-1,-1,-1):
        lane,t,step=tag[j];group=(int(side[j]),int(lane),int(t))
        targets[j]=next_regular.get(group,-1)
        if ordinary[j]:next_regular[group]=j
    before=[];after=[];families=[];sources=[];objects=[];positions=[];opened=missing=intervened=0
    for j in np.flatnonzero(ordinary):
        a=int(act[j]);src=dst=-1;pos=-1
        if 8<=a<16:kind=0;src=17+a-8
        elif 16<=a<23:kind=1;src=a-16
        elif 46<=a<126:
            slot,pos=divmod(a-46,8);src=7+slot;kind=2 if hand[j,slot,1]>0 else 3
        elif 126<=a<196:
            slot,dst=divmod(a-126,7);src=7+slot;kind=4
        elif 23<=a<30:kind=5;src=a-23
        elif a==3:kind=6
        elif a==1:kind=7
        else:continue
        opened+=1
        k=targets[j]
        if k<0:missing+=1;continue
        lane,t,step=tag[j];end=tag[k,2]
        sequence=games[side[j]][lane]["actions"]
        if end<=step or sequence[step]!=a or tag[k,0]!=lane or side[k]!=side[j] or tag[k,1]!=t:
            raise ValueError("Native source or action offset shifted")
        if any(not 30<=v<46 for v in sequence[step+1:end]):intervened+=1;continue
        if ((src>=0 and not ids[j,src]) or (dst>=0 and not ids[j,dst])):raise ValueError("Missing selected entity")
        before.append(j);after.append(k);families.append(kind);sources.append(src);objects.append(dst);positions.append(pos)
    if opened!=missing+intervened+len(before):raise ValueError("Unaccounted candidate")
    family=np.array(families,int);rng=np.random.default_rng(key)
    # Give rarer operations coverage, keeping both sibling histories together in their original split.
    pool=np.arange(len(before));take=[]
    for g in range(len(KINDS)):
        candidates=pool[family==g]
        take.extend(rng.permutation(candidates)[:100])
    rest=np.setdiff1d(pool,take)
    take=np.array(sorted([*take,*rng.permutation(rest)[:max(0,1024-len(take))]]),int)
    j,k=np.array(before)[take],np.array(after)[take]
    family=family[take];src=np.array(sources)[take];dst=np.array(objects)[take];pos=np.array(positions)[take]
    def values(ix):
        z=f[ix]
        body=board[ix,:,1:3].sum(1)*10
        return np.rint(np.column_stack((10*z[:,7],10*z[:,34],body,
            40*z[:,5]+20*z[:,6],5*z[:,9],5*z[:,29:31].sum(1),5*z[:,31:33].sum(1),10*z[:,38:40].sum(1))))
    delta=values(k)-values(j)
    buy,sell,play,mag,up,refresh=(family==v for v in (0,1,2,4,6,7))
    delta[buy,0]+=np.rint(5*shop[j[buy],src[buy]-17,2])
    delta[sell,0]-=1
    delta[up,0]+=np.rint(10*f[j[up],11])
    delta[refresh,0]+=np.rint(2*f[j[refresh],12])
    delta[buy,1]-=1;delta[np.isin(family,[2,3,4]),1]+=1
    delta[play|mag,2:4]-=np.rint(10*hand[j[play|mag],src[play|mag]-7,10:12])
    delta[sell,2:4]+=np.rint(10*board[j[sell],src[sell],1:3])
    roots=np.array([games[side[v]][tag[v,0]]["native_seed"] for v in j],np.uint64)
    return dict(f=f[j],ids=ids[j],kind=family,src=src,dst=dst,pos=pos,
        y=np.arcsinh(delta/SCALE).astype(np.float32),root=roots,tag=tag[j],after=tag[k],side=side[j]),dict(
        candidates=opened,no_next_regular=missing,other_action_before_next=intervened,eligible=len(before),
        selected=len(j),counts=np.bincount(family,minlength=8).tolist(),
        nonzero=np.count_nonzero(delta,axis=0).tolist(),roots=len(np.unique(roots)))


def prepare():
    # Use only the pinned public 37.2 layout, no environment advances are needed.
    import sys
    sys.path.insert(0,str(Path.home()/".local/share/heartstone-37.2/.venv/Lib/site-packages"))
    import taverngym as engine
    layout=dict(engine.layout())
    if engine.build_info()["source_hash"]!="6c2afe6701810e7c" or tuple(layout[k] for k in
       ("A_BUY","A_SELL","A_ACTIVATE","A_CHOOSE","A_PLAY","A_MAGNETIZE","A_MOVE"))!=(8,16,23,30,46,126,196):
        raise ValueError("Unexpected engine")
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"data-protocol.json",dict(driver=digest(Path(__file__)),archive=digest(DATA/"data-protocol.json"),
        native=engine.build_info()["source_hash"],seeds=SEEDS,fit=[i for i in range(48) if i%4!=3],
        held=list(range(3,48,4)),kinds=KINDS,targets=TARGETS,asinh_scale=SCALE.tolist(),groups=GROUPS,
        action="Before a regular accepted action, capture visible owner state and chosen source/target/position. Next ordinary observation must belong to the same seat, origin, episode branch and turn, with only actual choice/target resolutions in between. All missing endpoints or intervening ordinary actions excluded and counted. Both siblings and every overlapping transition stay in their original full block. Catalogue IDs identify printed cards only.",
        target="Cash delta in excess of quoted buy/refresh/upgrade price or nominal +1 sale, visible hand count in excess of simple buy/play/magnet transfer, net board attack and health beyond arrival/removal body, life including armor, extra income next turn, own spell/gem/tavern buff stats. Labels capture the actual engine action and any following target selections, not a pure causal effect of the chosen card in isolation. No terminal rank or reward is used in pretraining.",
        budget="At most 1024 unique transitions per original 32-root block pooled across two policy draws. First up to 100 per observed family, fill uniform without replacement. This deliberately changes the action mix; report held predictive metrics on the same sampling scheme. No new lobbies or policy-gradient updates while preparing."))
    for i in range(48):
        for s in SEEDS:
            if PAUSE.exists():return
            folder=OUT/str(s);folder.mkdir(exist_ok=True)
            rec=folder/f"data-{i:03d}.json"
            if rec.exists():continue
            src=DATA/str(s)/f"block-{i:03d}.json";meta=read(src);tape=src.with_suffix(".json.gz")
            stored=Path(meta["arrays"])
            if digest(stored)!=meta["sha256"] or digest(tape)!=meta["tapes_sha256"]:raise ValueError("Archive changed")
            games=json.loads(gzip.decompress(tape.read_bytes()))["games"]
            if [v["native_seed"] for v in games[0]]!=[v["native_seed"] for v in games[1]]:
                raise ValueError("Missing paired origins")
            with np.load(stored) as pack:arrays,counts=select(pack,games,layout,947711+s+i*41)
            dest=RUN/str(s)/f"data-{i:03d}.npz";dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix(".partial")
            with temp.open("wb") as fd:np.savez_compressed(fd,**arrays)
            temp.replace(dest)
            freeze(rec,dict(source=digest(src),data=str(dest),sha256=digest(dest),**counts))
    freeze(OUT/"prepared.json",{s:[digest(OUT/str(s)/f"data-{i:03d}.json") for i in range(48)] for s in SEEDS})


if __name__=="__main__":prepare()
