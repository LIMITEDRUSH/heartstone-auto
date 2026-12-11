"""Verify naturally available positive-price investment and playable golden choices on native fit tapes."""
import argparse
from collections import Counter
from pathlib import Path

import collect_goal_recruit37 as d

r,mix,c,np,L,store=d.r,d.mix,d.c,d.np,d.L,d.store
OUT=mix.research.OUT/"golden-investment-order-v1"
FIT=tuple(i for i in range(d.BLOCKS) if i%4!=3)


def offers(f,hand_ids,scores):
    n=len(f)
    hand=f[:,slice(*L.F["hand"])].reshape(n,L.N_HAND,L.ITEM_F)
    play=np.isfinite(scores[:,L.A_PLAY:L.A_MAGNETIZE]).reshape(n,L.N_HAND,L.N_POS).any(2)
    mag=np.isfinite(scores[:,L.A_MAGNETIZE:L.A_MOVE]).reshape(n,L.N_HAND,L.N_BOARD).any(2)
    unique=(hand_ids[:,:,None]==hand_ids[:,None,:]).sum(2)==1
    slots=(hand[:,:,0]>0)&(hand[:,:,1]>0)&(hand[:,:,14]>0)&unique&(play|mag)
    legal=(f[:,L.F["pending"][0]]>0)&(f[:,11]>0)&np.isfinite(scores[:,L.A_UPGRADE])&(
        np.rint(6*f[:,10])<=4)&(np.rint(20*f[:,0])>=4)&(np.rint(20*f[:,0])<=12)
    direct=np.repeat(slots,L.N_POS,axis=1)
    magnetic=np.repeat(slots,L.N_BOARD,axis=1)
    allowed=np.concatenate([direct,magnetic],axis=1)
    best=np.where(allowed,scores[:,L.A_PLAY:L.A_MOVE],-np.inf).argmax(1)+L.A_PLAY
    selected=scores.argmax(1)
    return legal&slots.any(1)&((selected==L.A_UPGRADE)|(selected==best)),best


def hand_slot(a):
    if L.A_PLAY<=a<L.A_MAGNETIZE:return (a-L.A_PLAY)//L.N_POS
    if L.A_MAGNETIZE<=a<L.A_MOVE:return (a-L.A_MAGNETIZE)//L.N_BOARD
    return None


def inspect(seed,i,reward):
    file=d.OUT/str(seed)/f"block-{i:03d}.json"
    meta=mix.read(file); path=Path(meta["arrays"])
    r.train.old.expect_sha(path,meta["sha256"])
    tape=file.with_suffix(".json.gz")
    r.train.old.expect_sha(tape,meta["tapes_sha256"])
    games=c.read_gz(tape)["games"][0]
    with np.load(path) as archive:
        take=archive["side"]==0
        f,ids,tag,scores,act=[archive[k][take] for k in ("f","ids","tag","reference","act")]
    start=L.C["board"][0];lo,hi=L.C["hand"]
    hand=ids[:,lo-start:hi-start]
    ok,best=offers(f,hand,scores)
    results=[]
    for lane,game in enumerate(games):
        ix=np.flatnonzero(tag[:,0]==lane)
        if not np.array_equal(np.asarray(game["actions"])[tag[ix,2]],act[ix]):
            raise ValueError("Actions do not match original native tape")
        choice=ix[ok[ix]]
        row=dict(native=game["native_seed"],eligible=bool(len(choice)),events=int(len(choice)))
        if len(choice):
            j=choice[0];action=int(best[j]); slot=hand_slot(action)
            target=int(hand[j,slot]);turn,step=map(int,tag[j,1:])
            row.update(turn=turn,step=step,tier=int(round(6*float(f[j,10]))),price=int(round(10*float(f[j,11]))),
                       gold=int(round(10*float(f[j,7]))),target=target,play=action,initial=int(scores[j].argmax()),
                       actually_executed=int(act[j]),prior_paid=any(u["price"]>0 and u["decision"]<step for u in game["upgrades"]),
                       observed_play_at=None,reward_proved_immediately=False)
            # Outcome telemetry only. Require exact adjacent decision numbers for the
            # observed reward. Unavailable, substituted and unresolved outcomes stay in the denominator.
            for k in ix[(tag[ix,2]>=step)&(tag[ix,2]<=step+8)&(tag[ix,1]==turn)]:
                a=int(act[k]);pos=hand_slot(a)
                if pos is not None and hand[k,pos]==target:
                    h=f[k,slice(*L.F["hand"])].reshape(L.N_HAND,L.ITEM_F)
                    if h[pos,1] and h[pos,14] and (hand[k]==target).sum()==1:
                        row["observed_play_at"]=int(tag[k,2])
                        next_ix=ix[(tag[ix,2]==tag[k,2]+1)&(tag[ix,1]==turn)]
                        if len(next_ix)==1:
                            row["reward_proved_immediately"]=bool((hand[next_ix[0]]==reward).sum()==(hand[k]==reward).sum()+1)
                        break
        results.append(row)
    return results


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        _,_,cat,_,ref=r.train.field.inputs()
        reward=cat.by_id["TB_BaconShop_Triples_01"]["cid"]+1
        store.freeze(OUT/"coverage-protocol.json",dict(code=r.train.sha(Path(__file__)),
            archive=r.train.sha(d.OUT/"data-protocol.json"),train_bank=ref["replay_banks"]["warmstart"],
            fit_blocks=FIT,seeds=list(d.SEEDS),one_fixed_side=0,
            distinction="Old 6M post-triple comparison forced a purchase then paid now vs forbade another paid investment in the current turn. Here the economic policy acquires its own hand, and the proposed test compares paying immediately before vs after the same already-held golden play, and against deploying while remaining at current tier. Both pay orders spend gold. No prescribed purchase, rates or external assistant teacher.",
            root="Earliest T4..12 regular decision in each already collected fitting trajectory, tier 1..4, positive price, effective legal upgrade and play/magnetize of an unambiguous visible golden hand type; unmodified Gen24 proposes either pay or the highest-scored such actual play. Nothing about rank, eventual merge provenance, hidden triple_reward flag, subsequent reward or future fee influences enrollment. The sample is generated under economic stochastic T=.5. Retain original actions and payment history, no forced action in measuring exposure.",
            check="Standard reward witness requires a same-turn play of that unique golden hand type within at most eight subsequent accepted moves and a +1 count of the regular reward item in the immediately adjacent recorded own observation. Unresolved or alternative rewards do not imply no reward. Exclude locked archived development blocks. Count entire assigned opening, once each.",
            gate="For an actual paired operating/investment order experiment require >=64 independent eligible training origins per seed, >=24 with prior paid investment, and >=16 directly observed regular reward witnesses per seed. This only establishes actionable support. No order or investment superiority inferred; no preference labels or held sources."))
        if register:return
        by={}
        for s in d.SEEDS:
            rows=[]
            for i in FIT:
                if (mix.research.RUN/"pause.requested").exists():return
                dest=OUT/str(s)/f"support-{i:03d}.json.gz"
                if not dest.exists():
                    c.gzip_write(dest,inspect(s,i,reward))
                rows.extend(c.read_gz(dest))
            if len({v["native"] for v in rows})!=len(rows):
                raise ValueError("Duplicate native opening")
            ok=[v for v in rows if v["eligible"]]
            paid=sum(v["prior_paid"] for v in ok)
            reward_count=sum(v["reward_proved_immediately"] for v in ok)
            by[s]=dict(scheduled=len(rows),eligible=len(ok),prior_payment=paid,accepted_golden_within_8=sum(v["observed_play_at"] is not None for v in ok),
                       witnessed_reward=reward_count,proposed_upgrade=sum(v["initial"]==L.A_UPGRADE for v in ok),
                       sampled_upgrade=sum(v["actually_executed"]==L.A_UPGRADE for v in ok),
                       by_turn=dict(Counter(v["turn"] for v in ok)),by_tier=dict(Counter(v["tier"] for v in ok)),
                       sufficient=len(ok)>=64 and paid>=24 and reward_count>=16)
        store.freeze(OUT/"coverage.json",dict(by_seed=by,sufficient=all(v["sufficient"] for v in by.values())))
        print(by,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
