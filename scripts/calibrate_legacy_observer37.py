"""Measure dependence on historical observation extensions on the original release field."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from build_legacy_observer37 import WORK, REF, OUT, sha
from train_public_warband_strength37 import freeze

KEYS = tuple(237_319_000 + 64*i for i in range(8))
ROLES = ("zero", "own_history", "release")
N = 8
PAUSE = REF.parent/"buy-head-v1/pause.requested"
WEIGHT = REF/"policy-0750.pt"
DIGEST = "eb2cb3de029705beaa278f079a676999e17b43a2c789fc36da7a2b2547b844b8"
ORIGINAL_DRIVER = "337b4e7082c1627906e290d8c1b747e5d5732fb8f153a27bc59fdc8ad92129cb"


def select(f,c,role,layout,blocks):
    if role=="release":return f,c
    ff=np.zeros_like(f);cc=np.zeros_like(c)
    ff[:,:layout["OBS_FLOATS"]]=f[:,:layout["OBS_FLOATS"]]
    cc[:,:layout["OBS_CARDS"]]=c[:,:layout["OBS_CARDS"]]
    if role=="own_history":
        def offsets(start,sizes):
            out={}
            for key,n in sizes:
                out[key]=slice(start,start+n)
                start+=n
            return out
        fp=offsets(layout["OBS_FLOATS"],blocks[0])
        cp=offsets(layout["OBS_CARDS"],blocks[1])
        start=fp["g2"].start
        ff[:,start+1]=f[:,start+1] # Gold spent this turn.
        ff[:,start+20:start+60]=f[:,start+20:start+60] # 40 named public own statistics.
        for key in ("last_combat","effects_n"):
            ff[:,fp[key]]=f[:,fp[key]]
        cc[:,cp["effects"]]=c[:,cp["effects"]]
        own=ff[:,fp["board_x"]].reshape(len(f),7,9)
        observed=f[:,fp["board_x"]].reshape(len(f),7,9)
        own[:,:,[0,1,3,4,5,8]]=observed[:,:,[0,1,3,4,5,8]]
    elif role!="zero":raise ValueError(role)
    return ff,cc


def play(tg,torch,net,role,key,d,blocks):
    games=[tg.Game(seed=key+i) for i in range(N)]
    hidden=net.initial_state(N)
    rows=[dict(seed=key+i,actions=[],upgrades=[],end_tiers=[]) for i in range(N)]
    for _ in range(8000):
        active=[i for i,g in enumerate(games) if not g.is_over() and g.needs_action(0)]
        if active:
            observations=[games[i].observe2(0) for i in active]
            f=np.stack([np.frombuffer(a,"<f4") for a,_ in observations])
            c=np.stack([np.frombuffer(b,"<i4") for _,b in observations]).astype(np.int64)
            masks=np.stack([np.frombuffer(games[i].legal_mask(0),np.uint8).astype(bool) for i in active])
            ff,cc=select(f,c,role,d,blocks)
            valid=np.flatnonzero(masks[:,:196].any(1))
            actions=masks.argmax(1)
            if len(valid):
                lanes=np.array(active)[valid]
                acts,_,after=net.act_batch(torch.from_numpy(ff[valid]),torch.from_numpy(cc[valid]),
                    torch.from_numpy(masks[valid,:196]),tuple(h[lanes] for h in hidden))
                actions[valid]=acts.numpy()
                for h,hh in zip(hidden,after,strict=True):h[lanes]=hh
            for j,i in enumerate(active):
                action=int(actions[j]);row=rows[i]
                if not masks[j,action]:raise ValueError("Illegal legacy action")
                if action==3:row["upgrades"].append([len(row["actions"]),games[i].turn,round(float(f[j,11])*10)])
                if action==0:row["end_tiers"].append([games[i].turn,round(float(f[j,10])*6)])
                games[i].step(0,action);row["actions"].append(action)
        for g in games:
            if not g.is_over():
                for p in range(1,8):
                    if g.needs_action(p):g.step(p,g.bot_action(p))
        if all(g.is_over() for g in games):
            for g,row in zip(games,rows,strict=True):
                row.update(rank=g.placements()[0],turns=g.turn,turn_guard=g.turn_limit_end,
                           truncated_combats=g.truncated_combats)
                if not 1<=row["rank"]<=8:raise ValueError("Missing native terminal")
            return rows
    for g,row in zip(games,rows,strict=True):
        row.update(rank=g.placements()[0] if g.is_over() else None, turns=g.turn,
                   turn_guard=g.turn_limit_end, truncated_combats=g.truncated_combats)
        if not g.is_over():
            row["incomplete"]=dict(outer_step_limit=8000,needs_action=[p for p in range(8) if g.needs_action(p)],
                                   native_placements=list(g.placements()),last_actions=row["actions"][-32:])
    return rows


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/"protocol.json",dict(script=ORIGINAL_DRIVER,keys=KEYS,roles=ROLES,lanes=N,weight=DIGEST,
        purpose="Diagnose observation dependence of iteration 750 in its own published game version, separately from 37.2 transfer. Default legacy rule configuration with seven native bots. No 37.2 source files, no substitute for the target opponent field.",
        arms="Same CPU float32 greedy release network, hidden state reset by independent game, same 0..195 mask and starting game seeds. Zero keeps observe v1 only. Own history adds only g2 gold spent in turn and forty owner stat counters, last combat, permanent effect IDs/stacks, and six board_x values available in 37.2 (attachment count, counter, temporary attack/health, activations, triple reward). Release uses original observe2.",
        gates="A positive full-minus-zero rank benefit with paired lower bound above zero supports a historical observation dependence. If own_history improves at least +.15 rank over zero and the lower bound exceeds 0, qualify its narrowly reconstructible channels for a new 37.2 comparison. Do not infer that historical script results replicate on 37.2 or apply to players.",
        metrics="Each start counts once per role, ordinary complete terminal rank, first/top4/eighth, posted paid and free upgrades; paired bootstrap of 64 whole starts with 10000 draws, seed 67411. Record every action and guard outcome. No best checkpoint."))
    freeze(OUT/"recovery.json",dict(driver=sha(Path(__file__)),original_protocol=sha(OUT/"protocol.json"),
        incident="After 12 complete blocks the fifth block, zero arm, reached the original 8000-iteration guard. The historical default has an empty turn_action_caps schedule. Keep that schedule and the guard. The 37.2 evaluation is separate.",
        handling="At the original guard serialize each actually completed lobby, retain all incomplete lobbies with rank null and last actions. No replacement, synthetic end or lower cap. Run the scheduled remaining keys. Any incomplete lobby prevents the prespecified qualification. Conditional complete-pair differences and unconditional best/worst possible average gains are descriptive only. Earlier complete block files are reused verbatim."))
    if mode=="register" or PAUSE.exists():return
    if sha(WEIGHT)!=DIGEST:raise ValueError("Wrong weight")
    sys.path[:0]=[str(WORK/"site"),str(REF/"asd-inference/src")]
    import taverngym as tg
    import torch
    from hearthstone_bg_agent.model import load_policy
    if tg.game_version()!="36.6.3.253932" or not tg.build_is_current(str(WORK/"source")):
        raise ValueError("Must use the isolated legacy release with native observe2")
    torch.set_num_threads(1)
    net,_=load_policy(WEIGHT,"cpu")
    d,blocks=dict(tg.layout()),tg.obs2_blocks()
    panels={role:[] for role in ROLES}
    with torch.inference_mode():
        for key in KEYS:
            for role in ROLES:
                if PAUSE.exists():return
                dest=OUT/role/f"{key}.json.gz"
                if not dest.exists():
                    data=play(tg,torch,net,role,key,d,blocks)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    tmp=dest.with_suffix(".tmp")
                    tmp.write_bytes(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))
                    tmp.replace(dest);print(key,role,len(data),flush=True)
                panels[role]+=json.loads(gzip.decompress(dest.read_bytes()))
    missing={k:[r["seed"] for r in rows if r["rank"] is None] for k,rows in panels.items()}
    if any(missing.values()):
        comparisons={}
        for role in ("own_history","release"):
            pairs=[(a["rank"],b["rank"]) for a,b in zip(panels["zero"],panels[role],strict=True)]
            assert [r["seed"] for r in panels["zero"]]==[r["seed"] for r in panels[role]]
            known=[a-b for a,b in pairs if a is not None and b is not None]
            worst=np.mean([(a or 1)-(b or 8) for a,b in pairs])
            best=np.mean([(a or 8)-(b or 1) for a,b in pairs])
            comparisons[role]=dict(complete_pairs=len(known),conditional_mean_gain=float(np.mean(known)) if known else None,
                                   all_scheduled_mean_gain_bounds=[float(worst),float(best)])
        freeze(OUT/"results.json",dict(status="incomplete",unknown_ranks=missing,game_denominators={k:len(v) for k,v in panels.items()},
            paired_vs_zero=comparisons,public_extension_qualifies=False,original_observation_dependence=None))
        return
    def values(rows):
        z=np.array([r["rank"] for r in rows])
        return np.column_stack((z,z==1,z<=4,z==8))
    ix=np.random.default_rng(67411).integers(0,64,(10000,64));paired={};absolute={}
    for role,rows in panels.items():
        current=values(rows)
        absolute[role]=dict(mean_rank_first_top4_eighth=current.mean(0).tolist(),
            autonomous_paid_games=sum(any(u[2]>0 for u in x["upgrades"]) for x in rows),
            paid_upgrades=sum(u[2]>0 for x in rows for u in x["upgrades"]),
            free_upgrades=sum(u[2]==0 for x in rows for u in x["upgrades"]),
            turn_guard_games=sum(x["turn_guard"] for x in rows))
        if role!="zero":
            if [v["seed"] for v in rows]!=[v["seed"] for v in panels["zero"]]:raise ValueError("Unmatched origins")
            v=(current-values(panels["zero"]))*[-1,1,1,1]
            paired[role]=dict(point=v.mean(0).tolist(),interval=np.quantile(v[ix].mean(1),[.025,.975],axis=0).T.tolist())
    rich=paired["own_history"]
    freeze(OUT/"results.json",dict(absolute=absolute,paired_vs_zero=paired,
        original_observation_dependence=paired["release"]["interval"][0][0]>0,
        public_extension_qualifies=rich["point"][0]>=.15 and rich["interval"][0][0]>0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","run"))
    main(p.parse_args().mode)
