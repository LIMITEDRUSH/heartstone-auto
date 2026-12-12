"""Describe the first changed decision and funded-cap outcomes in the completed menu-memory screen."""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"results/curriculum-37.2/policy-research/native-menu-exits-v1/development"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(index):
    ref=read(index)
    path=Path(ref["path"])
    if digest(path)!=ref["sha256"]:raise ValueError("Changed terminal tape")
    with gzip.open(path) as stream: rows=json.load(stream)["rows"]
    return rows,ref


def collect(seed):
    loc=ROOT/str(seed)
    exits=Counter()
    switches=Counter()
    outcomes=defaultdict(list)
    example={}
    n=0
    for index in sorted((loc/"clone").glob("*.json")):
        left,base=load(index)
        right,candidate=load(loc/"departure"/index.name)
        for lane,(a,b) in enumerate(zip(left,right,strict=True)):
            if a["native_seed"]!=b["native_seed"]:raise ValueError("Unpaired opening")
            x,y=a["actions"],b["actions"]
            diff=next((j for j,(a0,b0) in enumerate(zip(x,y)) if a0!=b0),None)
            if (diff is None)!=(x==y) or (diff is None and a["placement"]!=b["placement"]):raise ValueError("Unexplained action or rank difference")
            gain=a["placement"]-b["placement"]
            if diff is not None: exits[x[diff],y[diff]]+=1
            funded=any(z["gold"]>=3 for z in a["cap_closes"])
            funded_new=any(z["gold"]>=3 for z in b["cap_closes"])
            switches[funded,funded_new]+=1
            outcomes[funded].append(gain)
            bucket="improved" if gain>0 else "worsened" if gain<0 else "tied_changed"
            if diff is not None and bucket not in example:
                example[bucket]=dict(native_seed=a["native_seed"],block=index.stem,lane=lane,
                    first_changed_decision_zero_based=diff,original_action=x[diff],new_action=y[diff],
                    actions_before=x[max(0,diff-4):diff],original_next=x[diff:diff+5],new_next=y[diff:diff+5],
                    original_rank=a["placement"],new_rank=b["placement"],
                    original_paid=[u for u in a["upgrades"] if u["price"]>0],new_paid=[u for u in b["upgrades"] if u["price"]>0],
                    original_trajectory=base,candidate_trajectory=candidate)
            n+=1
    if n!=512:raise ValueError("Incomplete frozen development cohort")
    return dict(n=n,changed=sum(exits.values()),unchanged=n-sum(exits.values()),
        first_differences=[dict(original=k[0],new=k[1],openings=v) for k,v in exits.most_common()],
        funded_cap_pairs=[dict(original=k[0],new=k[1],count=v) for k,v in sorted(switches.items())],
        rank_by_original_funded_cap=[dict(original_funded=k,n=len(v),total_rank_gain=sum(v),mean_rank_gain=sum(v)/len(v),
            gain_contribution_per_all_512=sum(v)/512,improved=sum(x>0 for x in v),worsened=sum(x<0 for x in v))
            for k,v in sorted(outcomes.items())],
        examples=example)


if __name__=="__main__":
    import sys
    result=dict(design=digest(ROOT/"results.json"),code=digest(Path(__file__)),
        scope="Post hoc decomposition of the already exposed 512 ordinary development starts per seed. The two "
              "strata use whether the baseline actually exhausted 50 actions with >=3 gold in the whole game, "
              "not information available at the first changed action. No causal mediation, extra simulations "
              "or ranking of new actors. Examples are the first encountered changed pair in each outcome group "
              "in sorted block/lane order. Action codes are the native 245-action layout.")
    result["seeds"]={s:collect(s) for s in ("19001","29003")}
    dest=ROOT/"path-diagnosis.json"
    if dest.exists() and read(dest)!=result:sys.exit("Existing diagnosis no longer matches its frozen inputs")
    if not dest.exists():
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        tmp.replace(dest)
