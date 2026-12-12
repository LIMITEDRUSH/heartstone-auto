"""Describe the exact accepted action suffixes at real, funded native action-cap closes."""
from collections import Counter
from pathlib import Path

import evaluate_native_economic_transfer37 as trial


def inspect(g):
    ends=[j for j,a in enumerate(g["actions"]) if a==0]
    if len(ends)!=len(g["end_turn"]):
        raise ValueError("A recorded END has no corresponding native turn")
    end_turns=[v["turn"] for v in g["end_turn"]]
    rows=[]
    for event in g["cap_closes"]:
        if event["gold"]<3:
            continue
        t=event["turn"]
        use=[j for j,v in enumerate(end_turns) if v==t]
        if len(use)!=1:
            rows.append(dict(turn=t,reason="ambiguous_or_unaligned_end"))
            continue
        j=use[0]
        current=g["actions"][ends[j-1]+1 if j else 0:ends[j]]
        last=current[-16:]
        cycle=None
        for width in range(1,5):
            if len(last)>=4*width and last[-width:]*4==last[-4*width:]:
                cycle=last[-width:]
                break
        rows.append(dict(turn=t,gold=event["gold"],native_counter=event["counter"],last=last,cycle=cycle))
    return rows


def main():
    root=trial.OUT/"cap-prefix"
    ref=trial.r.train.sha(trial.OUT/"results.json")
    result={}
    for s in trial.order.KEYS:
        for role in trial.ROLES:
            rows=[]
            for k in trial.KEYS:
                file=trial.OUT/str(s)/role/f"{k}.json.gz"
                rows.extend(dict(native=g["native_seed"],events=es) for g in trial.c.read_gz(file)["rows"] if (es:=inspect(g)))
            target=root/f"{s}-{role}.json.gz"
            digest=trial.c.gzip_write(target,rows) if not target.exists() else trial.r.train.sha(target)
            cycles=Counter()
            no_cycle=ambiguous=0
            for row in rows:
                for e in row["events"]:
                    if "reason" in e:
                        ambiguous+=1
                    elif e["cycle"] is None:
                        no_cycle+=1
                    else:
                        cycles[",".join(map(str,e["cycle"]))]+=1
            result[f"{s}-{role}"]=dict(origins=len(rows),unresolved=ambiguous,no_cycle=no_cycle,cycles=dict(cycles.most_common()),tape=digest)
    trial.store.freeze(root/"results.json",dict(code=trial.r.train.sha(Path(__file__)),source=ref,results=result,
        definition="Native cap close with >=3 unspent gold and exactly one logged accepted END in the same turn. "
        "Look backward before END for the shortest repeated sequence of identical action IDs, length 1..4, at least "
        "four repeats. Identical IDs alone do not guarantee same target, same state or loss. No re-simulation."))


if __name__=="__main__":
    main()
