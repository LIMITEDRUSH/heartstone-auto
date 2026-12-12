"""Locate the late-board shortfall using only already completed normal-opening transcripts."""
from collections import Counter
from pathlib import Path
from statistics import median

from describe_reverse_warbands37 import ROOT,archive,digest,frozen,read

OUT=ROOT/"normal-market-operator-v1"
TURNS=(8,10,12,14)
ROLES=("incumbent","early768","late1536","early1536")


def run():
    reference=read(ROOT/"reachable-strength-v1/protocol.json")
    if reference["train_bank"]!=read(OUT/"protocol.json")["bank"]:
        raise ValueError("Different recorded opponent bank")
    frozen(OUT/"warbands/definition.json",dict(driver=digest(Path(__file__)),panel=digest(OUT/"results.json"),
        opponent_reference=digest(ROOT/"reachable-strength-v1/protocol.json"),turns=TURNS,
        scope="Descriptive analysis of the completed 185-source development openings. Separate denominator for each turn and controller: exactly one recorded learner END at that turn. Missing/duplicate ENDs retained separately; absence does not itself imply death. Use source-median of recorded board attack+HP only as a scale reference; seat/timing and abilities differ. Compare the two policies' changes on the same simulated origins with unique END in both arms, noting survivor selection. No new episode, candidate selection, score, shaping or trading label."))
    result,matched={},{}
    keys=read(OUT/"protocol.json")["keys"]
    for s in (19001,29003):
        games={k:[] for k in ROLES}
        for i,key in enumerate(keys):
            ref=read(OUT/str(s)/f"block-{i:03}.json")
            if ref["key"]!=key: raise ValueError("Unrecognized market block")
            block=archive(Path(ref["path"]),ref["sha256"])
            for k in ROLES: games[k].extend(block[k])
        roots=[g["native_seed"] for g in games[ROLES[0]]]
        if len(set(roots))!=1024 or any([g["native_seed"] for g in rows]!=roots for rows in games.values()):
            raise ValueError("Different normal-market openings")
        for t in TURNS:
            scale=reference["reference"][str(t)]["medians_of_source_board_totals"][1]
            at={}
            for k,rows in games.items():
                ends=[[v for v in g["end_turn"] if v["turn"]==t] for g in rows]
                at[k]=[e[0] if len(e)==1 else None for e in ends]
                bodies=[v["total_atk_hp"] for v in at[k] if v]
                tiers=Counter(v["tier"] for v in at[k] if v)
                result[f"{s}/{k}/{t}"]=dict(total=len(rows),ends=len(bodies),no_end=sum(not e for e in ends),
                    duplicate=sum(len(e)>1 for e in ends),median=median(bodies) if bodies else None,
                    field_reference=scale,at_field_median=sum(v>=scale for v in bodies),tiers=dict(tiers))
            for k in ROLES[:-1]:
                pairs=[(a,b) for a,b in zip(at[k],at["early1536"],strict=True) if a and b]
                ds=[b["total_atk_hp"]-a["total_atk_hp"] for a,b in pairs]
                matched[f"{s}/vs-{k}/{t}"]=dict(both=len(ds),median_difference=median(ds) if ds else None,
                    positive=sum(d>0 for d in ds),zero=ds.count(0),negative=sum(d<0 for d in ds))
    frozen(OUT/"warbands/results.json",dict(by_seed=result,matched=matched,new_games=0))


if __name__=="__main__": run()
