"""Evaluate eligible final operating policies and their paired controls on the 40 development sources."""
import argparse
import hashlib
from pathlib import Path

import evaluate_operating_donor37 as control
import train_golden_investment_order37 as golden
import train_public_standing_ppo37 as standings
import train_serial_rivals37 as serial
import train_paid_shop_redraw37 as redraw
import train_survival_credit37 as credit

mem=standings.ppo
r,mix,c,torch,np,store=mem.r,mem.mix,mem.c,mem.torch,mem.np,mem.store
val=control.val
FAMILIES={"memory":mem.OUT,"standing":standings.OUT,"golden":golden.OUT,"serial":serial.OUT,
          "redraw":redraw.OUT,"credit":credit.OUT}
ROLES={"memory":mem.ROLES,"standing":standings.ROLES,"golden":("constant","state"),"serial":serial.ROLES,
       "redraw":redraw.ROLES,"credit":credit.ROLES}


def eligibility(family):
    path=FAMILIES[family]/"normal"/"results.json"
    if not path.exists():return []
    row=mix.read(path)
    if family=="memory":return [k for k in mem.ROLES if row["eligible"][k]]
    if family=="standing":return ["standings"] if row["qualifies"] else []
    if family=="golden":return ["state"] if row["eligible_for_40"] else []
    if family in ("redraw","credit"):
        return [{"redraw":"shop","credit":"split"}[family]] if row["qualifies"] else []
    return ["serial"] if row["passes"] else []


def runner(family,role,s,expert,cat,net,lock):
    if family=="redraw":
        market=redraw.policy.Cards(cat);w=np.array(lock[f"{s}-{role}"])
        return lambda engine,field,key:redraw.play(engine,field,net,redraw.policy.Policy(expert,market,32,key,w,role),key)
    if family=="credit":
        model,_=credit.load(cat,s,role,credit.UPDATES);model.eval()
        def play_credit(engine,field,key):
            actor=credit.p.Scores(expert,model,32)
            return mix.games.rollout(engine,field[0],net,key,32,actor,trace=True,source_order=field[1])[2]
        return play_credit
    if family=="golden":
        rid=cat.by_id["TB_BaconShop_Triples_01"]["cid"]+1
        weights=lock[str(s)][role]
        return lambda engine,field,key:golden.play(engine,field,net,expert,rid,key,32,"parent",weights)
    if family=="serial":
        init=mix.read(mem.OUT/"lock-032.json")
        model,_=serial.load(cat,s,role,0 if role=="start" else serial.UPDATES,init)
    else:
        rec=lock[f"{s}-{role}"]
        if family=="standing":
            model,_=standings.create(cat,s)
            standings.read_checkpoint(rec,model,None,s,role,96)
        else:
            model,_=mem.agent(cat,s,role)
            path=Path(rec["path"]);r.train.old.expect_sha(path,rec["sha256"])
            blob=torch.load(path,map_location="cuda",weights_only=True)
            if (blob["i"],blob["s"],blob["role"])!=(96,s,role):raise ValueError("Wrong locked memory role")
            model.load_state_dict(blob["model"])
    model.eval()
    factory=standings.factory(mix.read(standings.study.OUT/"locked.json"),s,role) if family=="standing" else mem.Controller
    def play(engine,field,key):
        actor=factory(expert,model,32,key)
        *_,rows=mix.games.rollout(engine,field[0],net,key,32,actor,trace=True,source_order=field[1])
        return rows
    return play


def run(family):
    selected=eligibility(family)
    if not selected:raise ValueError("Fresh training-library gate is absent or failed")
    base=FAMILIES[family];dest=val.OUT/f"locked-{family}-v1"
    dest.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(dest):
        eng,bank,cat,parents,ref=r.train.field.inputs()
        train_raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,train_raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        file=base/("lock-096.json" if family in ("standing","memory") else "locked.json")
        lock=mix.read(file);roles=list(ROLES[family])+(["start"] if family=="serial" else [])
        store.freeze(dest/"eligibility.json",dict(roles=selected,matched=roles,driver=r.train.sha(Path(__file__)),
            fresh_ordinary_results=r.train.sha(base/"normal/results.json"),model_lock=r.train.sha(file),
            development_only=True,controls="Both original parents plus seed-matched economic policy, both matched training roles, and serial route warm checkpoint when applicable. Same previously exposed 40-source groups and normal starts. No sealed access."))
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.28)
        net=c.load_policy(head["path"],"cuda");experts=mem.d.controls.experts(cat,train_raw)
        policies={(s,k):runner(family,k,s,experts[s],cat,net,lock) for s in parents for k in roles}
        first_dir=base/"normal"/f"{next(iter(parents))}-{roles[0]}"
        first=min(int(p.name.split(".")[0]) for p in first_dir.glob("*.json.gz"))
        same={}
        if not (dest/"train-field-parity.json").exists():
            for (s,k),play in policies.items():
                if (mix.research.RUN/"pause.requested").exists():return
                old=c.read_gz(base/"normal"/f"{s}-{k}"/f"{first}.json.gz")
                actual=play(eng,field,first)
                if len(old)!=32 or not all(all(x[z]==y[z] for z in ("native_seed","actions","upgrades","end_turn","placement","sources"))
                    for x,y in zip(old,actual,strict=True)):raise ValueError("Evaluation adapter failed exact fresh training-field parity")
                same[f"{s}-{k}"]=len(old)
            store.freeze(dest/"train-field-parity.json",dict(key=first,complete_games=same))
        bank,rows,sources=val.validation_field(eng,ref)
        if len(sources)!=40:raise ValueError("Expected exactly 40 development sources")
        ordered=sorted(sources,key=lambda s:hashlib.sha256(("operating-field-v1/"+s).encode()).digest())
        groups=[ordered[i:i+5] for i in range(0,40,5)]
        old_econ=mix.read(val.OUT/"opening-economy-24/protocol.json")
        if old_econ["groups"]!=groups or old_econ["validation_bank"]!=ref["replay_banks"]["exam"] or old_econ["start"]!=val.START:
            raise ValueError("Historical reference field differs")
        store.freeze(dest/"field.json",dict(bank=ref["replay_banks"]["exam"],start=val.START,groups=groups,block_size=32,
            score="Parent minus candidate mean rank, candidate minus parent first/top4/eighth. Fixed-bank paired origin intervals and cluster bootstrap over eight groups of five in source-disjoint layout. Cross-seed combined intervals use identical resampled units. Reused development data."))
        records={}
        for s,(parent_path,h) in parents.items():
            r.train.old.expect_sha(parent_path,h)
            meta=old_econ["policies"][f"candidate-{s}"]
            if meta["backbone"]!=head["sha256"] or meta["scorer"]!=r.train.sha(r.opening.OUT/str(s)/"gen-024.json"):
                raise ValueError("Wrong economic reference")
            parent_folder=val.OUT/"controls"/f"parent-{s}"
            expected=dict(parent=h,validation=ref["replay_banks"]["exam"],groups=groups,start=val.START,
                rollout_sha=r.train.sha(Path(mix.games.__file__)),evaluator_sha=r.train.sha(Path(val.__file__)))
            if mix.read(parent_folder/"identity.json")!=expected:raise ValueError("Cached parent identity failed")
            for i in range(16):
                if (mix.research.RUN/"pause.requested").exists():return
                use=sources if i<8 else set(groups[i-8])
                pool={};order={}
                for turn,entries in rows.items():
                    ix=[j for j,(_,x) in enumerate(entries) if x["game"] in use]
                    if ix:pool[turn]=[bank[turn][j] for j in ix];order[turn]=[entries[j][1]["game"] for j in ix]
                for role in ("parent","economic",*roles):
                    folder=(parent_folder if role=="parent" else val.OUT/"opening-economy-24"/f"candidate-{s}") if role in ("parent","economic") else dest/f"{s}-{role}"
                    path=folder/f"block-{i:02d}.json.gz"
                    if not path.exists():
                        if role in ("parent","economic"):raise ValueError("Original development reference block missing")
                        c.gzip_write(path,policies[s,role](eng,(pool,order),val.START+64*i))
                    block=c.read_gz(path)
                    if len(block)!=32 or any(not g["sources"] or any(v[2] not in use for v in g["sources"]) for g in block):
                        raise ValueError("Incorrect source exposure or missing lobby")
                    records[s,role,i]=block
        result={}
        for label,first in (("full_bank",0),("source_disjoint",8)):
            blocks=range(first,first+8);sets={}
            def sample(s,k):return [records[s,k,i] for i in blocks]
            for role in selected:
                absolute={f"{s}-{k}":mix.dev.score(sum(sample(s,k),[])) for s in parents for k in ("parent","economic",*roles)}
                paired={};joint={}
                for s in parents:
                    references=[(p,"parent") for p in parents]+[(s,"economic")]
                    references.extend((s,k) for k in roles if k!=role)
                    for p,k in references:
                        a=control.compare(sample(s,role),sample(p,k),bool(first))
                        paired[f"{s}-{role}_vs_{p}-{k}"]=control.interval(a)
                        if s==p:joint.setdefault(k,[]).append(a)
                sets[role]=dict(absolute=absolute,paired=paired,seed_equal={k:control.interval(np.mean(v,axis=0)) for k,v in joint.items()})
            result[label]=sets
        store.freeze(dest/"results.json",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("status","run"));cli.add_argument("family",choices=FAMILIES)
    args=cli.parse_args()
    if args.mode=="status":print(eligibility(args.family))
    elif args.family=="standing":
        from continue_public_standing_ppo37 import deferred_opponent_discover
        with deferred_opponent_discover() as events:
            run(args.family)
        if events:
            store.freeze(val.OUT/"locked-standing-v1"/"deferred"/(c.sha(c.canonical(events))+".json"),events)
    else:run(args.family)
