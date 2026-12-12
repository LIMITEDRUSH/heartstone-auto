"""Compare locked menu-memory policies with both original parents and the existing validation field."""
import argparse
import hashlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import evaluate_native_menu_exits37 as exam
import evaluate_operating_validation37 as validation
from evaluate_corrected_parents37 import serialized_parents

fit,base,order,mix,r,c,store,np=exam.fit,exam.base,exam.order,exam.mix,exam.r,exam.c,exam.store,exam.np
OUT=fit.OUT/"transfer"
VALKEYS=tuple(941735037+64*i for i in range(32))
PARENTS=("canonical","native_parent")


def register():
    if not mix.read(exam.OUT/"results.json")["qualifies"]: raise ValueError("Native menu endpoint missed development gate")
    _,_,parents,_=order.study.inputs()
    ref=mix.read(r.train.field.fnd.OUT/"protocol.json")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),development=r.train.sha(exam.OUT/"results.json"),
        heads=mix.read(fit.OUT/"locked.json"),parents={s:h for s,(_,h) in parents.items()},exam_bank=ref["replay_banks"]["exam"],
        phase1="Use the unchanged 512 exposed development keys, crypto-verified frozen candidate/control tapes. "
               "Generate both original 6M policies with their original trained/exam filters (canonical) and also "
               "with the full native candidate support. Same physical rules and streams. Measure every contrast. "
               "Permit 40-source development only when both candidates improve raw placement against BOTH "
               "canonical parents, each has a first and >0 actual paid and fielded, and the equal-seed gain vs "
               "own canonical parents is >=.20 with 95% lower>0. The earlier menu-specific development gate also "
               "must pass. This first comparison reuses the candidate tape, not an independent confirmation.",
        phase2="Only after passing the above, take the historically development-exposed 40-source bank. First "
               "16x32 fresh ordinary lobbies on the original full bank, then 2x32 lobbies per each of the eight "
               "existing five-source disjoint groups. Same bank version, difficulty and seven seats; nearest-turn "
               "sampling per historical evaluator. Groups are fixed by its original seeded hash; disjoint panel "
               "changes opponent mixture and is separately reported. 16 normal and 16 grouped keys fixed now. "
               "All 10 actors (two seeds times unchanged clone, observed-labelled head, departure-labelled head, "
               "canonical 6M and unfiltered 6M). Report signed rank/first/top4/eighth and all absolute outcomes, "
               "exact paid and same-entity follow-through; root intervals on ordinary field and bootstrap eight "
               "whole source groups on disjoint panel. Same opening-level pairs combined within seed contrasts. "
               "These are development intervals after many historical candidates on this bank, never independent "
               "global proof. No protected data accessed.",
        valkeys=VALKEYS, readiness="Both fields report candidate vs both parents and matched controls. On each "
                "field both candidates must improve rank vs both canonical parents and observed control, the "
                "equal-seed rank gain vs own canonical >=.20 with lower>0. Each candidate needs top4>=.50 and "
                "first-rate advantage vs own canonical >=.02 with positive lower, top4 lower>=-.02 and eighth "
                "upper<=.02. Publish separately all failed conditions and inherited scope. No passage from this "
                "development alone to sealed; reasonable fee decisions and post-fee operation counterfactuals, "
                "equal-budget formal controls, and locked independent confirmation remain separate."))


def roll(field,cat,model,role,head,k,s):
    if role not in PARENTS: return exam.play(field,cat,model,head,k,s)
    filt=c.action_filter
    spec=SimpleNamespace(cfg=SimpleNamespace(**order.NATIVE_FILTER))
    forced=patch.object(c,"action_filter",lambda policy,n:filt(spec,n)) if role=="native_parent" else nullcontext()
    with forced,exam.assess.pay.track_deployments(cat) as units,exam.assess.assess.count_native_caps() as caps:
        rows=mix.games.rollout(order.study.engine,field[0],model,k,32,trace=True,source_order=field[1])[2]
    for g,u,cap in zip(rows,units,caps,strict=True):
        g.update(acquisitions=list(u.values()),cap_closes=cap)
    return rows,dict(origins=len(rows),learner_actions=sum(len(g["actions"]) for g in rows))


def field_set():
    ref=mix.read(r.train.field.fnd.OUT/"protocol.json")
    bank,rows,sources=validation.validation_field(order.study.engine,ref)
    ordered=sorted(sources,key=lambda s:hashlib.sha256(("operating-field-v1/"+s).encode()).digest())
    if len(ordered)!=40: raise ValueError("Expected the 40 development sources")
    groups=[ordered[k:k+5] for k in range(0,40,5)]
    store.freeze(OUT/"validation"/"fields.json",dict(groups=groups,bank=ref["replay_banks"]["exam"],keys=VALKEYS))
    fields=[]
    for group in [ordered,*groups]:
        boards,ids={},{}
        for t,members in rows.items():
            idx=[j for j,(_,z) in enumerate(members) if z["game"] in group]
            if idx:
                boards[t]=[bank[t][j] for j in idx]
                ids[t]=[members[j][1]["game"] for j in idx]
        fields.append((boards,ids))
    return [fields[0]]*16+[v for field in fields[1:] for v in (field,field)]


def result(blocks,grouped):
    if grouped:
        blocks={key:[a+b for a,b in zip(data[::2],data[1::2],strict=True)] for key,data in blocks.items()}
    base.source_parity(blocks)
    absolute={f"{s}/{role}":exam.assess.summarize(v) for (s,role),v in blocks.items()}
    diffs={}
    for s in fit.SEEDS:
        for control in [(b,k) for b in fit.SEEDS for k in PARENTS]+[(s,"clone"),(s,"observed")]:
            diffs[s,control]=r.compare.compare(blocks[s,"departure"],blocks[control],grouped)
    paired={f"{s}/vs-{b}-{k}":r.compare.interval(v) for (s,(b,k)),v in diffs.items()}
    equal={k:r.compare.interval(np.mean([diffs[s,(s,k)] for s in fit.SEEDS],axis=0)) for k in (*PARENTS,"observed","clone")}
    entry=equal["canonical"]["estimate"][0]>=.20 and equal["canonical"]["interval"][0][0]>0
    stages={}
    for s in fit.SEEDS:
        actual=absolute[f"{s}/departure"]
        p=paired[f"{s}/vs-{s}-canonical"]
        greater=all(paired[f"{s}/vs-{b}-canonical"]["estimate"][0]>0 for b in fit.SEEDS)
        entry &= greater and actual["first"]>=1 and actual["paid_games"]>0 and actual.get("paid_then_higher_tier_fielded",0)>0
        stages[str(s)]=dict(positive_vs_both_parents=greater,positive_vs_observed=paired[f"{s}/vs-{s}-observed"]["estimate"][0]>0,
            absolute_top_four=actual["top4"]/actual["games"]>=.50,
            first_improvement=p["estimate"][1]>=.02 and p["interval"][1][0]>0,
            top_four_protection=p["interval"][2][0]>=-.02,eighth_protection=p["interval"][3][1]<=.02)
    ready=entry and all(all(v.values()) for v in stages.values())
    return dict(absolute=absolute,paired=paired,equal=equal,entry=bool(entry),quality_checks=stages,quality_ready=bool(ready))


def run(phase):
    dest=OUT/phase
    if (dest/"results.json").exists(): return
    if phase=="validation" and not mix.read(OUT/"parents"/"results.json")["entry"]:
        store.freeze(dest/"skipped.json",dict(reason="Frozen training-field original-parent entrance not satisfied"))
        return
    training,cat,parents,_=order.study.inputs()
    fields=[training]*16 if phase=="parents" else field_set()
    keys=exam.KEYS if phase=="parents" else VALKEYS
    runs={}
    for s in fit.SEEDS:
        for role in (*exam.ROLES,*PARENTS):
            model=head=None
            blocks=runs[s,role]=[]
            for k,field in zip(keys,fields,strict=True):
                if base.paused(): return
                old=phase=="parents" and role not in PARENTS
                index=(exam.OUT if old else dest)/str(s)/role/f"{k}.json"
                if not index.exists():
                    if old: raise ValueError("A frozen development tape is missing")
                    if model is None:
                        if role in PARENTS:
                            path,sha=parents[s]
                            fit.offline.checked(path,sha)
                            model=c.load_policy(path,"cuda" if fit.torch.cuda.is_available() else "cpu")
                        else:
                            model=fit.clone(cat,s)
                            if role!="clone":
                                head=fit.Head().eval()
                                fit.restore(s,role,fit.EPOCHS,head)
                    rows,cost=roll(field,cat,model,role,head,k,s)
                    path=fit.RUN/"transfer"/phase/str(s)/role/f"{k}.json.gz"
                    digest=c.gzip_write(path,dict(rows=rows,cost=cost))
                    store.freeze(index,dict(path=str(path),sha256=digest,count=len(rows),cost=cost))
                ref=mix.read(index)
                path=Path(ref["path"])
                fit.offline.checked(path,ref["sha256"])
                blocks.append(c.read_gz(path)["rows"])
            if len({g["native_seed"] for g in sum(blocks,[])})!=32*len(keys): raise ValueError("Inexact opening cohort")
    if phase=="parents":
        store.freeze(dest/"results.json",result(runs,False))
    else:
        standard=result({k:v[:16] for k,v in runs.items()},False)
        grouped=result({k:v[16:] for k,v in runs.items()},True)
        store.freeze(dest/"results.json",dict(standard=standard,source_groups=grouped,
            quality_ready=standard["quality_ready"] and grouped["quality_ready"],sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","parents","validation"))
    mode=cli.parse_args().mode
    fit.torch.set_num_threads(1)
    if mode!="register" and fit.torch.cuda.is_available(): fit.torch.cuda.set_per_process_memory_fraction(.22)
    register()
    if mode!="register":
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support(),serialized_parents():
            run(mode)
