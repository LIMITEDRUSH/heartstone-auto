"""Count naturally offered triple-reward choices and their actionable training support."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze

OUT=BASE/"paid-discover-support-v1"
DATA=BASE/"goal-conditioned-recruit-v1"
BLOCKS=(0,1,2,4)


def main():
    sys.path.insert(0,str(Path.home()/".local/share/heartstone-37.2/.venv/Lib/site-packages"))
    import taverngym as engine
    catalog=json.loads(engine.catalog_json());layout=dict(engine.layout())
    if engine.build_info()["source_hash"]!="6c2afe6701810e7c":raise ValueError("Changed native catalog")
    reward=next(v["cid"]+1 for v in catalog if v["id"]=="TB_BaconShop_Triples_01")
    pending=layout["GLOBAL_F"]+layout["N_QUESTS"]*layout["QUEST_F"]
    shop=pending+layout["PENDING_KINDS"]+7*34+10*43
    choice=shop+8*43
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"protocol-v2.json",dict(driver=digest(Path(__file__)),previous_version="f7fb05ed",
        repair="Convert aggregate NumPy counters to Python integers for JSON. Recheck all stored menus unchanged.",
        native=engine.build_info()["source_hash"],
        source=digest(DATA/"data-protocol.json"),fit_blocks=BLOCKS,source_spell=reward,
        method="Existing fitting blocks only. Count every native normal Discover observation T4..14, then require an immediately prior same-turn submitted play of the standard Triple Reward spell with its pre-action hand slot visible. Require earlier real positive-fee upgrade and at least two legal distinct visible minion card types on this menu. Original stochastic behavior probabilities from the archived logits. Do not infer an unobserved spell cast or a target identity. Report unique roots, decisions, actual non-modal picks, their behavior support and frequency of modal slots. No value or intervention attribution."))
    summary={}
    for s in (19001,29003):
        counts=Counter();positions=Counter();picks=Counter();seen=set();options=set();roots=set();menu_rows=[]
        for b in BLOCKS:
            meta=DATA/str(s)/f"block-{b:03d}.json";rec=json.loads(meta.read_bytes())
            path=Path(rec["arrays"]);tape=meta.with_suffix(".json.gz")
            if digest(path)!=rec["sha256"] or digest(tape)!=rec["tapes_sha256"]:raise ValueError("Changed behavior tape")
            games=json.loads(gzip.decompress(tape.read_bytes()))["games"]
            roots.update(g["native_seed"] for g in games[0])
            with np.load(path) as z:f,ids,act,ref,tag,side=(z[k] for k in ("f","ids","act","reference","tag","side"))
            indices={(int(sb),int(v[0]),int(v[2])):j for j,(v,sb) in enumerate(zip(tag,side,strict=True))}
            for j in np.flatnonzero(f[:,pending+2]>0):
                counts["discover"]+=1
                lane,t,k=tag[j];arm=int(side[j]);g=games[arm][lane]
                prev=indices.get((arm,int(lane),int(k)-1))
                if prev is None or tag[prev,1]!=t:
                    counts["preceding_action_unavailable"]+=1;continue
                a=int(act[prev])
                if not 46<=a<126 or ids[prev,7+(a-46)//8]!=reward:
                    counts["not_immediately_after_observed_reward_cast"]+=1;continue
                counts["confirmed_reward_cast"]+=1
                if not any(e["price"]>0 and e["decision"]<k for e in g["upgrades"]):continue
                counts["after_payment"]+=1
                actions=np.flatnonzero(np.isfinite(ref[j]))
                if np.any((actions<30)|(actions>=46)):raise ValueError("Non-choice action in Discover")
                slots=actions-30;cards=ids[j,25+slots]
                zone=f[j,choice:].reshape(16,43)[slots]
                if not np.all(zone[:,0]>0) or not np.all(zone[:,1]>0) or not cards.all() or len(np.unique(cards))<2:continue
                if g["actions"][k]!=act[j] or g["actions"][k-1]!=a:raise ValueError("Shifted observed menu")
                prob=np.exp(ref[j,actions].astype(float)-ref[j,actions].max());prob/=prob.sum()
                best=int(prob.argmax());actual=int(np.flatnonzero(actions==act[j])[0]);counts["eligible"]+=1
                counts["nonmodal"]+=actual!=best;counts["two_options_at_least_10pct"]+=np.count_nonzero(prob>=.10)>=2
                counts["mode_over_95pct"]+=int(prob[best]>.95)
                positions[int(slots[best])]+=1;picks[int(slots[actual])]+=1;options.update(cards.tolist());seen.add(g["native_seed"])
                menu_rows.append(dict(block=b,side=arm,lane=int(lane),native=g["native_seed"],decision=int(k),turn=int(t),
                    tier=int(round(6*f[j,10])),source_tape=rec["tapes_sha256"],cards=cards.tolist(),actions=actions.tolist(),prob=prob.tolist(),actual=int(act[j])))
        if len(roots)!=32*len(BLOCKS):raise ValueError("Overlapping origins")
        freeze(OUT/f"menus-{s}.json",menu_rows)
        summary[s]=dict(origins=len(roots),episodes=2*len(roots),exposed_origins=len(seen),counts={k:int(v) for k,v in counts.items()},
                        mode_position=dict(positions),executed_position=dict(picks),distinct_card_types=len(options))
    freeze(OUT/"coverage.json",dict(by_seed=summary,new_games=0,scope="Descriptive existing fit trajectories only"))


if __name__=="__main__":main()
