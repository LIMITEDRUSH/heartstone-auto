"""Decompose first-place opportunity in existing natural survival trees, retaining root weights."""
from pathlib import Path
import qualify_survival_splitting37 as t

np=t.np
OUT=t.OUT/"windows"


def root_stats(tree):
    nodes={tuple(v["path"]):v for v in tree}
    crown=reach=paid=inside=direct=0.
    variance=np.zeros(2);informative=np.zeros(2)
    by_turn=np.zeros((3,3))
    for path,node in nodes.items():
        if "rank" in node:
            crown+=node["mass"]*(node["rank"]==1)
            continue
        stage=int(node["split_alive"]<=2)
        children=[nodes[(*path,j)] for j in range(node["split"])]
        means=[]
        for j,kid in enumerate(children):
            cp=(*path,j)
            positive=sum(v["mass"] for p,v in nodes.items()
                         if p[:len(cp)]==cp and v.get("rank")==1)
            means.append(positive/kid["mass"])
        m=np.mean(means)
        variance[stage]+=node["mass"]*np.var(means)
        decisions=[v["actions"][0] for v in children if v["actions"]]
        informative[stage]+=node["mass"]*(len(set(decisions))>1 and np.ptp(means)>0)
        if stage:
            reach+=node["mass"]
            paid+=node["mass"]*any(price>0 for i in range(len(path)+1) for price in nodes[path[:i]]["paid"])
            inside+=node["mass"]*m
            direct+=node["mass"]*(len(path)==0)
            period=int(np.digitize(node["split_turn"],[11,14]))
            by_turn[period]+=[node["mass"],node["mass"]*m,node["mass"]*(1-m)]
    if not np.isclose(variance.sum(),crown*(1-crown)):
        raise ValueError("Nested conditional variance does not telescope")
    return np.r_[crown,reach,paid,inside,direct,variance,informative,by_turn.ravel()]


def estimates(x):
    m=x.mean(0);c,reach,paid,inside,direct=m[:5]
    return np.array([c,reach,paid,inside,c-inside,inside/reach if reach else np.nan,reach-inside,
        (inside+.02)/reach if reach else np.nan,direct,x[:,0].var(),*m[5:9],*m[9:]])


def main():
    t.store.freeze(OUT/"protocol.json",dict(code=t.r.train.sha(Path(__file__)),qualification=t.r.train.sha(t.OUT/"results.json"),
        question="How often was there actually a learnable two-survivor decision, and what conversion rate would an intervention starting only there need to raise the current sampled economic policy's first rate by two points? Distinguish earlier survival and final-stage variability using the already collected trees.",
        unit="All terminal mass, including firsts reached without any owned ordinary two-survivor decision. Parent mass times conditional population variance across children sums by stage, and together with variation across independent root means reproduces weighted empirical Bernoulli variance. These are finite-tree descriptive components; they mix opponent draws, combat and action noise. A difference between child means or action IDs is not an action effect. Whole root bootstrap conditional on the training library. No new simulations or selection."))
    out={}
    columns=["mass_first","mass_reach_final_decision","mass_paid_before_final_decision","mass_first_after_final_decision",
        "mass_first_without_final_decision","first_given_final_decision","additional_first_if_every_final_won",
        "required_first_given_final_for_plus_two_pp_on_same_policy","direct_to_final_mass","between_sampled_root_variance",
        "between_first_stage_children_variance","between_final_stage_children_variance",
        "early_joint_action_and_child_crown_variation_mass","final_joint_action_and_child_crown_variation_mass",
        *[f"turn_{band}_{k}" for band in ("before11","11to13","14plus") for k in ("reach","first","lost")]]
    for s in t.KEYS:
        seen=set();xs=[]
        for i in range(t.BLOCKS):
            b=t.c.read_gz(t.OUT/str(s)/f"block-{i:03d}.json.gz")
            for g in b["trees"]:
                root=g[0]["native"]
                if root in seen:raise ValueError("Duplicate root")
                seen.add(root);xs.append(root_stats(g))
        x=np.array(xs);e=estimates(x);rng=np.random.default_rng(21043)
        if not np.isclose(sum(e[9:12]),e[0]*(1-e[0])):
            raise ValueError("Unaccounted first-place variance")
        ci=np.nanquantile([estimates(x[rng.integers(len(x),size=len(x))]) for _ in range(3000)],[.025,.975],axis=0).T
        out[s]=dict(n=len(x),estimate=e.tolist(),ci=ci.tolist())
    t.store.freeze(OUT/"results.json",dict(columns=columns,by_seed=out))


if __name__=="__main__":main()
