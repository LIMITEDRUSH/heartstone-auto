"""Two-step offline policy improvement from complete native recruit trajectories."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import sequential_recruit_choice37 as method
from train_public_warband_strength37 import BASE, digest, freeze

np = method.np
OUT = BASE/"sequential-recruit-improvement-v1"
ARCHIVE = BASE/"goal-conditioned-recruit-v1"
RUN = Path("E:/TavernGym-runs/policy-research")/OUT.name
PAUSE = RUN.parent/"buy-head-v1/pause.requested"
SEEDS = (19001, 29003)
ROLES = ("terminal", "sequential")
FIT = [i for i in range(48) if i % 4 != 3]
HELD = list(range(3, 48, 4))
FRESH = [194_913_000+64*j for j in range(8)]


def read(path):
    return json.loads(path.read_bytes())


def record(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    freeze(path, obj)


def engine_and_view():
    sys.path.insert(0, str(Path.home()/".local/share/heartstone-37.2/.venv/Lib/site-packages"))
    import taverngym
    if taverngym.build_info()["source_hash"] != "6c2afe6701810e7c":
        raise ValueError("Unexpected native observer")
    return method.PublicFeatures(dict(taverngym.layout()))


def fixture():
    # Enumerate a two-stage tree, a missed contrast outside the proposed pair,
    # and an early exit. Deliberately misspecify both outcome nuisances.
    b = np.array([.50, .30, .20])
    paths = [(a, z) for a in range(3) for z in (range(3) if a != 2 else [-1])]
    reward = np.array([a + (2*z-1 if z >= 0 else 0) for a,z in paths], float)
    a = []; stage = []; lane = []; factual = []; weights = []
    delta = method.shift(np.array(.7), b[:2])
    target = b + np.array([-delta, delta, 0.])
    for i, (first, second) in enumerate(paths):
        for t, chosen in enumerate((first, second)):
            if chosen >= 0:
                lane.append(i); stage.append(t); a.append(chosen if chosen < 2 else -1)
        factual.append(b[first]*(b[second] if second >= 0 else 1.))
        weights.append(target[first]*(target[second] if second >= 0 else 1.))
    d = dict(picked=np.array(a), stage=np.array(stage), episode=np.array(lane), utility=reward,
             p=np.tile(b[:2], (len(a),1)), h=np.ones((len(a),1)), x=np.ones((len(a),1)))
    model = dict(base=[-.8], effect=[.7])
    _, dr, ratios = method.backward(d,model,np.ones(len(a),bool))
    exact = float(reward@weights)
    if not np.allclose([np.dot(dr, factual), np.dot(reward*ratios,factual)],exact,atol=1e-12):
        raise ValueError("Sequential estimator disagrees with enumeration")
    return dict(paths=len(paths), exact=exact, doubly_robust=float(np.dot(dr,factual)))


def prepare(view, s, block):
    src = ARCHIVE/str(s)/f"block-{block:03d}.json"
    meta = read(src)
    archive, tape = Path(meta["arrays"]), src.with_suffix(".json.gz")
    if digest(archive) != meta["sha256"] or digest(tape) != meta["tapes_sha256"]:
        raise ValueError("Changed source trajectory")
    games = json.loads(gzip.decompress(tape.read_bytes()))["games"]
    with np.load(archive) as data:
        tag, side, act, ref, f, ids = (data[k] for k in ("tag","side","act","reference","f","ids"))
    first, second, p0, p1 = method.menus(method.probabilities(ref))
    eligible = (f[:,view.pending] > 0) & (p1 >= .08)
    examples = {k:[] for k in ("x","h","episode","stage","picked","p","paid","cmd","actual","index","fee")}
    n = len(games[0])
    if n != 32 or [g["native_seed"] for g in games[0]] != [g["native_seed"] for g in games[1]]:
        raise ValueError("Sibling roots lost")
    for sibling, rows in enumerate(games):
        for lane, g in enumerate(rows):
            ii = np.flatnonzero((side == sibling) & (tag[:,0] == lane))
            steps = tag[ii,2]
            if not np.array_equal(act[ii], np.array(g["actions"])[steps]) or np.any(np.diff(steps)<=0):
                raise ValueError("Decision index lost")
            first_paid = min((e["decision"] for e in g["upgrades"] if e["price"]>0), default=len(g["actions"]))
            for turn in range(4,15):
                hit = ii[(tag[ii,1] == turn) & eligible[ii]]
                for visit in (1,3):
                    if len(hit)<visit:continue
                    j = hit[visit-1]
                    pair = (first[j], second[j]); p = (p0[j],p1[j])
                    paid = first_paid < tag[j,2]
                    x,h = view.describe(f[j],ids[j],pair,p,paid,visit)
                    group = method.GROUP[act[j]]
                    picked = 0 if group == pair[0] else 1 if group == pair[1] else -1
                    values = (x,h,sibling*n+lane,2*(turn-4)+int(visit == 3),picked,p,paid,pair,act[j],tag[j,2],
                              int(round(10*f[j,11])))
                    for dest,value in zip(examples.values(),values,strict=True):
                        dest.append(value)
    arrays = {k:np.asarray(v) for k,v in examples.items()}
    rank = np.array([g["placement"] for group in games for g in group])
    if len(rank)!=64 or not np.isin(rank,range(1,9)).all() or not all(g["sources"] for group in games for g in group):
        raise ValueError("Missing terminal or source")
    roots = np.asarray([g["native_seed"] for g in games[0]], dtype=np.uint64)
    arrays.update(rank=rank,utility=4.5-rank+2.1*(rank==1),root=np.tile(roots,2))
    dest = RUN/str(s)/f"block-{block:03d}.npz"
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix(".partial").open("wb") as fd:
        np.savez_compressed(fd,**arrays)
    dest.with_suffix(".partial").replace(dest)
    record(OUT/str(s)/f"data-{block:03d}.json",dict(path=str(dest),sha256=digest(dest),
           source=str(src.relative_to(BASE)),source_hash=digest(src),source_tape_hash=meta["tapes_sha256"],
           roots=n,episodes=2*n,opportunities=len(arrays["stage"]),postpaid=int(arrays["paid"].sum()),
           paid_actions=int(np.count_nonzero((arrays["actual"]==3)&(arrays["fee"]>0))),
           free_actions=int(np.count_nonzero((arrays["actual"]==3)&(arrays["fee"]==0)))))


def grouped(s, blocks):
    parts = []
    for i,b in enumerate(blocks):
        rec = read(OUT/str(s)/f"data-{b:03d}.json")
        path = Path(rec["path"])
        if digest(path) != rec["sha256"]:raise ValueError("Changed fitting shard")
        with np.load(path) as z:part = {k:z[k] for k in z.files}
        part["block"] = np.full(len(part["stage"]), b)
        part["episode"] += 64*i
        parts.append(part)
    d = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(np.unique(d["root"])) != 32*len(blocks):raise ValueError("Overlapping original lobbies")
    return d


def fit(s):
    d = grouped(s,FIT); whole = np.ones(len(d["stage"]),bool)
    y = d["utility"][d["episode"]]; suffix = np.full(len(y),np.nan)
    first_models = []; folds = []
    for k in (0,1):
        other = np.isin(d["block"],FIT[k::2])
        first = method.learn(d,y,~other)
        target,_,_ = method.backward(d,first,other)
        suffix[other] = target[other]
        first_models.append(first);folds.append(FIT[k::2])
    if not np.isfinite(suffix).all():raise ValueError("Incomplete out-of-fold continuation targets")
    models = dict(terminal=method.learn(d,y,whole),sequential=method.learn(d,suffix,whole))
    rank_prior = method.learn(d,4.5-d["rank"][d["episode"]],whole)
    record(OUT/str(s)/"weights.json", dict(models=models,rank_nuisance=rank_prior,pilots=first_models,
           pilot_prediction_blocks=folds,roots=len(np.unique(d["root"])),opportunities=len(y),
           changed_suffix_targets=int(np.count_nonzero(abs(suffix-y)>1e-9)),post_paid=int(d["paid"].sum())))


def interval(x):
    # Keep both siblings together; resample original roots within each fixed archive block.
    block = x.reshape(-1,2,32).mean(1)
    rng = np.random.default_rng(819371)
    draws = sum(row[rng.integers(32,size=(5000,32))].mean(1) for row in block)/len(block)
    return dict(estimate=float(block.mean()),interval=np.quantile(draws,[.025,.975]).tolist())


def held(s):
    locked = read(OUT/str(s)/"weights.json")
    d = grouped(s,HELD); keep = np.ones(len(d["stage"]),bool)
    base = 4.5-d["rank"]
    results = {}; values = {}
    for role,m in locked["models"].items():
        _,u,w = method.backward(d,m,keep)
        _,rank,_ = method.backward(d,m,keep,reward=base,nuisance=locked["rank_nuisance"])
        values[role] = rank
        results[role] = dict(rank_gain=interval(rank-base),utility_gain=interval(u-d["utility"]),
             raw_importance_rank_gain=interval((w-1)*base),ess=float(w.sum()**2/(w@w)),
             ratio_mean=float(w.mean()),ratio_max=float(w.max()))
    seq = results["sequential"]
    nheld = len(np.unique(d["root"][d["episode"]]))
    return dict(roles=results,paired_seq_over_terminal=interval(values["sequential"]-values["terminal"]),
                decision_roots=nheld,paid_roots=len(np.unique(d["root"][d["episode"][d["paid"]]])),
                passes=bool(nheld>=192 and seq["ess"]>=.35*len(base) and seq["rank_gain"]["interval"][1]>0
                            and seq["utility_gain"]["interval"][1]>0))


def main(mode):
    record(OUT/"protocol.json",dict(driver=digest(Path(__file__)),method=digest(Path(method.__file__)),
        archive=digest(ARCHIVE/"data-protocol.json"),seeds=SEEDS,fit=FIT,held=HELD,fresh=FRESH,
        design="Both economic stochastic policies at temperature .5, T4..14. Only at first and third ordinary contest of each turn: two highest probability supported economic commands, each with >=.08 total probability. Separate each bought/sold/played/activated instance; conditional placements/magnet targets preserved. END, refresh, upgrade and hero-power slots also eligible. All other odds unchanged. Use original printed observation and strictly prior paid evidence; nothing hidden. No reward for upgrading. Outside these visits preserve exact stochastic economic policy. All turns remain ordinary eight-seat full rules.",
        training="Fit 36 native archive blocks per seed. Estimate the between-command advantage by regularized least squares on randomized centered pair assignment, with a public conditional outcome baseline. Picked-other rows do not fit this contrast; they remain in complete trajectory values. Transfer .45*min(p0,p1)*tanh(effect/.65) from first to second; ratios supported and strictly positive. Split blocks alternately into two pilots. In the opposite pilot fold recursively evaluate the changed policy at all subsequent visits with sequential doubly robust recursion. Second improvement fits all 36 blocks to these out-of-fold continuations. Matched terminal model gets the exact same data/design and actual final utility only. U=4.5-rank+2.1*first. Independent seeded actor randomness at deployment.",
        development="After locking both pairs of weights open 12 archival development blocks per seed (exposed training-source subsets). Keep sibling trajectories together and resample original roots within block. Report raw unnormalized importance and augmented estimates and weight ESS. Admit new native evaluation when both seeds have >=192 held roots with opportunities, ESS >=35% of episodes, neither utility nor rank 95% upper bound <=0. An inconclusive offline interval alone permits direct evaluation. At 256 fixed fresh original-strength bank origins compare sequential, terminal, matched stochastic economic, greedy economic and both original parents; sequential must beat each seed's economic variants, terminal and both parents, mean own-parent gain >=.10, >=1 first each and >=16 natural paid-and-operated cases each for 40-source development. The public policy is stochastic and includes the economic behavior, no simulation or outcome at inference. Official criteria unchanged.",
        reference="Jiang and Li (2016), https://proceedings.mlr.press/v48/jiang16.html"))
    if mode=="register":return
    record(OUT/"algebra-fixture.json",fixture())
    view = engine_and_view()
    for i in range(48):
        for s in SEEDS:
            if PAUSE.exists():return
            if not (OUT/str(s)/f"data-{i:03d}.json").exists():prepare(view,s,i)
    for s in SEEDS:
        if PAUSE.exists():return
        if not (OUT/str(s)/"weights.json").exists():fit(s)
    record(OUT/"locked.json",{s:digest(OUT/str(s)/"weights.json") for s in SEEDS})
    if not (OUT/"held.json").exists():
        by_seed = {s:held(s) for s in SEEDS}
        record(OUT/"held.json",dict(by_seed=by_seed,qualifies=all(v["passes"] for v in by_seed.values())))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","fit"))
    main(parser.parse_args().mode)
