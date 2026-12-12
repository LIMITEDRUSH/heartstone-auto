"""Continue matched normal-recruit studies from their common rule-change boundary."""
import argparse
import time
from pathlib import Path
from unittest.mock import patch

import check_reflector_origin37 as repair

# Bind the new extension before importing helpers that reference the historical package.
engine = repair.native(True)
import train_crown_target37 as crown
import train_recorded_operations37 as operations

control, base, c, r, mix, store, torch = crown.control,crown.base,crown.c,crown.r,crown.mix,crown.store,crown.torch
OUT = control.OUT.parent/"reflector-rules-v2"
RUN = control.RUN.parent/OUT.name
CUT = operations.LAST_GUIDED
STUDIES = {"ordinary":("ordinary",),"crown":("crown",),"history":operations.ROLES}


def receipt(role, seed, update):
    if update == CUT:
        if role=="crown": return crown.file(seed,update)
        if role=="ordinary": return control.receipt(seed,update)
        return operations.receipt(seed,role,update)
    return OUT/role/str(seed)/f"update-{update:04}.json"


def inputs():
    ref = r.train.field
    original = mix.read(ref.fnd.OUT/"protocol.json")
    if (original["native"],engine.game_version(),engine.build_info()["source_hash"])!=(
            repair.OLD,original["build"],repair.NEW):
        raise ValueError("Rule migration does not match pinned original or corrected native engine")
    if not engine.build_is_current(repair.ROOT/"source"):
        raise ValueError("Corrected source or binary changed")
    parents = {s:c.direct.get_weight("original",s,ref.routes.prior.BUDGET) for s in base.KEYS}
    if {str(s):sha for s,(_,sha) in parents.items()}!=original["weights"]:
        raise ValueError("Parent hash changed")
    provenance = original["replay_banks"]["warmstart"]
    bankfile = c.direct.pilot.DATA/"banks/train.json"
    r.train.old.expect_sha(bankfile,provenance["bank_sha256"])
    raw = mix.read(bankfile)
    sources = set(raw["source_games"])
    if (raw["role"]!="train" or raw["build"]!=258741 or len(sources)!=provenance["source_games"] or
            len(sources)!=185 or len(raw["rows"])!=provenance["boards"] or
            any(row["game"] not in sources or row["split"]!="train" for row in raw["rows"])):
        raise ValueError("Not the original 185-source training bank")
    catalog_data = c.orjson.loads(engine.catalog_json())
    bank, meta = c.direct.exam.diag.load_exam(bankfile,catalog_data)
    if meta["rejected"] or meta["unique_boards"]!=provenance["boards"]:
        raise ValueError("Corrected engine failed to load the original boards")
    catalog = ref.recruit.RecruitCatalog(catalog_data)
    catalog.by_id = {card["id"]:card for card in catalog.cards.values()}
    return mix.fields(bank,raw)[0][0],catalog,parents,raw


def register():
    transition = control.OUT/"recovery-0579/transition-check.json"
    if mix.read(transition)["corrected"]!=repair.NEW: raise ValueError("Missing transition check")
    design = mix.read(OUT/"design.json")
    if CUT!=design["training_cut"] or set(base.KEYS)!=set(design["seeds"]):
        raise ValueError("Changed cut or seeds")
    store.freeze(OUT/"protocol.json",dict(design=r.train.sha(OUT/"design.json"),transition=r.train.sha(transition),
        code={p.name:r.train.sha(p) for p in map(Path,(__file__,repair.__file__,base.__file__,crown.__file__,
                  operations.__file__,operations.history.__file__,control.__file__))},
        native=repair.NEW,binary=r.train.sha(Path(engine.build_info()["file"])),
        inherited={k:r.train.sha(OUT.parent/design[k]["development_protocol"]) for k in STUDIES},
        rules=mix.dev.exam.fnd.store.old.full_rules(),filter=base.p.FILTER))


def restore(catalog,role,seed,update):
    if role=="ordinary":
        agent,opt = control.restore(catalog,seed,CUT)
        aux = None
    elif role=="crown":
        agent,opt = crown.load(catalog,seed,CUT)
        aux = None
    else:
        agent,opt,aux = operations.model_at(catalog,seed,role,CUT)
    if update>CUT:
        rec = mix.read(receipt(role,seed,update))
        ckpt = rec["checkpoint"]
        path = Path(ckpt["path"])
        r.train.old.expect_sha(path,ckpt["sha256"])
        state = torch.load(path,map_location="cpu",weights_only=True)
        if (state["role"],state["s"],state["i"],state["next_key"],state["native"])!=(
                role,seed,update,base.KEYS[seed]+128*(update+1),repair.NEW):
            raise ValueError("Mismatched checkpoint or next sampler key")
        if role=="crown" and state["next_bonus"]!=rec["next_bonus"]:
            raise ValueError("Crown controller state changed")
        agent.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
        if aux is not None: aux.load_state_dict(state["guidance_optimizer"])
    return agent,opt,aux


def train(study):
    field,catalog,_,_ = inputs()
    roles = STUDIES[study]
    out = OUT/"runs"/study
    store.freeze(out/"starts.json",{f"{s}-{role}":dict(receipt=r.train.sha(receipt(role,s,CUT)),
        checkpoint=mix.read(receipt(role,s,CUT))["checkpoint"]) for role in roles for s in base.KEYS})
    agents = {}
    stages = mix.read(OUT/"design.json")[study]["milestones"]
    for i in range(CUT+1,stages[-1]+1):
        for s in base.KEYS:
            key = base.KEYS[s]+128*i
            for role in roles:
                if base.paused():return
                dest = receipt(role,s,i)
                if dest.exists():continue
                if (s,role) not in agents: agents[s,role]=restore(catalog,role,s,i-1)
                model,opt,aux=agents[s,role]
                start=time.monotonic()
                recent = mix.read(receipt(role,s,i-1)) if role=="crown" else None
                b = recent["next_bonus"] if recent else 2.1
                play = operations.history.play if role in operations.ROLES else base.play
                with patch.object(base,"UTILITY",crown.utility(b)):
                    rows,cost,data=play(engine,field,model,key,32,True,s)
                    metrics=base.update(model,opt,data,key,32)
                extra,record={},{}
                if aux is not None:
                    record["guidance"]=operations.history.guide(model,aux,data,None,role=="conditional",key,False)
                    extra["guidance_optimizer"]=aux.state_dict()
                del data
                score=mix.dev.score(rows)
                if recent:
                    first=(i-control.START-1)%crown.PERIOD==0
                    wins=score["first"]+(0 if first else recent["window_firsts"])
                    origins=32+(0 if first else recent["window_origins"])
                    nxt=crown.bonus(b,wins,origins) if origins==1024 else b
                    record.update(bonus=b,next_bonus=nxt,window_firsts=wins,window_origins=origins)
                    extra["next_bonus"]=nxt
                path=RUN/role/str(s)/f"update-{i:04}.pt"
                store.durable(path,lambda fd:torch.save(dict(role=role,s=s,i=i,native=repair.NEW,next_key=key+128,
                    model=model.state_dict(),optimizer=opt.state_dict(),**extra),fd))
                tape=c.gzip_write(dest.with_suffix(".json.gz"),rows)
                store.freeze(dest,dict(s=s,i=i,role=role,native=repair.NEW,key=key,cost=cost,tape=tape,absolute=score,
                    seconds=time.monotonic()-start,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),**record,**metrics))
                print(study,s,i,role,metrics["decisions"],flush=True)
        if i in stages:
            store.freeze(out/f"lock-{i:04}.json",{f"{s}-{role}":mix.read(receipt(role,s,i))["checkpoint"]
                for s in base.KEYS for role in roles})
            assessment=out/f"dev-{i:04}/results.json"
            if not assessment.exists():return
            result=mix.read(assessment)
            if result["qualifies"] or result.get("joint_regression") or i==stages[-1]:return


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","train"))
    cli.add_argument("study",nargs="?",choices=STUDIES)
    args=cli.parse_args()
    register()
    if args.mode=="train":
        if not args.study: cli.error("Choose a study to train")
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT/"runs"/args.study),base.p.replay.recover.deferred_opponent_discover():
            train(args.study)
