"""Test whether state-only resemblance to recorded rosters gives distinct operating signal on native roots."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import collect_goal_recruit37 as d

r, np, mix, c, L, store = d.r, d.np, d.mix, d.c, d.L, d.store
OUT = mix.research.OUT/"recorded-board-shape-v1"
TURNS = tuple(range(6,11))
TEXT = ("battlecry","deathrattle","avenge","at the end of your turn","after you","whenever","summon",
        "tavern spell","divine shield","windfury","magnetic","permanently","double","start of combat")


class Shape:
    def __init__(self, cat):
        traits = sorted({race for entry in cat.cards.values() for race in entry["races"] if race != "ALL"})
        size = max(cat.cards)+1
        self.index = {v["id"]:i for i,v in cat.cards.items()}
        self.tags = np.zeros((size,len(TEXT)+len(traits)+2))
        self.normal = np.arange(size)
        for i,v in cat.cards.items():
            self.normal[i] = self.index.get(v["normal_id"] or v["id"],i)
            self.tags[i] = [*(t in v["text"].lower() for t in TEXT), *(s in v["races"] or "ALL" in v["races"] for s in traits),
                            bool(v["normal_id"]), (v["tier"] or 0)/6]

    def encode(self, keys, attack, health):
        # Cards are taken from the same canonical native catalogue for both datasets.
        # Absolute stats and identities never enter the discriminator directly.
        occupied = keys > 0
        n = np.maximum(1.,occupied.sum(1))[:,None]
        full = self.tags[keys]
        attack = np.where(occupied,np.maximum(attack,0),0)
        health = np.where(occupied,np.maximum(health,0),0)
        ash = attack/np.maximum(1.,attack.sum(1,keepdims=True))
        hsh = health/np.maximum(1.,health.sum(1,keepdims=True))
        mean = full.sum(1)/n
        overlap = (self.normal[keys[:,:,None]] == self.normal[keys[:,None,:]]) & occupied[:,:,None] & occupied[:,None,:]
        repeated = ((overlap.sum((1,2))-n[:,0])/n[:,0]**2)[:,None]
        return np.column_stack((mean,mean**2, (ash[:,:,None]*full).sum(1)-mean,
            (hsh[:,:,None]*full).sum(1)-mean, (ash**2).sum(1),(hsh**2).sum(1),(ash*hsh).sum(1),
            ash.max(1),hsh.max(1),repeated))


def human(data, model):
    rows = []
    for v in data["rows"]:
        t = v["turn"]
        if t not in TURNS:
            continue
        units = v["minions"]
        if not 3 <= len(units) <= 7 or any(u["card"] not in model.index for u in units):
            continue
        keys = np.zeros((1,7),int)
        stats = np.zeros((2,1,7))
        for i,u in enumerate(units):
            keys[0,i] = model.index[u["card"]]
            stats[:,0,i] = [u["atk"],u["hp"]]
        rows.append(((t,int(v["tier"]),len(units)),v["source_game"],model.encode(keys,*stats)[0]))
    return rows


def native(s,i,model):
    path = d.OUT/str(s)/f"block-{i:03d}.json"
    meta = mix.read(path)
    r.train.old.expect_sha(Path(meta["arrays"]),meta["sha256"])
    r.train.old.expect_sha(path.with_suffix(".json.gz"),meta["tapes_sha256"])
    games = c.read_gz(path.with_suffix(".json.gz"))["games"]
    with np.load(meta["arrays"]) as arr:
        tags = arr["tag"]
        keep = (arr["act"] == L.A_END) & np.isin(tags[:,1],TURNS)
        ids, f, tags, side = arr["ids"][keep,:L.N_BOARD],arr["f"][keep],tags[keep],arr["side"][keep]
    b = f[:,slice(*L.F["board"])].reshape(len(f),L.N_BOARD,L.MINION_F)
    stats = np.rint(10*b[:,:,1:3])
    x = model.encode(ids,stats[:,:,0],stats[:,:,1])
    return [((int(turn),round(6*float(f[j,10])),int((ids[j] > 0).sum())), games[side[j]][lane]["native_seed"],x[j],
             int(side[j]),int(stats[j].sum()),round(40*float(f[j,5])+20*float(f[j,6])),games[side[j]][lane]["placement"])
            for j,(lane,turn,_) in enumerate(tags) if (ids[j] > 0).sum() >= 3]


def groups(rows):
    out = defaultdict(list)
    for row in rows:
        out[row[0]].append(row)
    return out


def matrix(hum, sim, supported=None):
    a,b = groups(hum),groups(sim)
    if supported is None:
        supported = {k for k in a.keys() & b.keys() if len({v[1] for v in a[k]}) >= 3 and len({v[1] for v in b[k]}) >= 8}
    x,y,w = [],[],[]
    for k in sorted(supported & a.keys() & b.keys()):
        for positive,rows in ((1,a[k]),(0,b[k])):
            counts = Counter(v[1] for v in rows)
            for v in rows:
                x.append(v[2])
                y.append(positive)
                w.append(1/(len(counts)*counts[v[1]]))
    return np.stack(x),np.asarray(y),np.asarray(w),supported


def fit(hum,sim):
    x,y,w,support = matrix(hum,sim)
    w = w/w.sum()
    mu = w @ x
    sd = np.maximum(.08,np.sqrt(w @ (x-mu)**2))
    x = np.column_stack((np.ones(len(y)),np.clip((x-mu)/sd,-5.,5.)))
    coef = np.zeros(x.shape[1])
    ridge = np.full(len(coef),.035)
    ridge[0] = .0001
    for _ in range(16):
        p = 1/(1+np.exp(-np.clip(x @ coef,-20,20)))
        grad = x.T @ (w*(p-y))+ridge*coef
        hess = (x.T*(w*p*(1-p))) @ x + np.diag(ridge)
        step = np.linalg.solve(hess,grad)
        coef -= step
        if np.max(np.abs(step)) < 1.e-7:
            break
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),support=[list(k) for k in sorted(support)])


def logit(x, pars):
    b = np.asarray(pars["coef"])
    return b[0]+np.clip((x-pars["mu"])/pars["sd"],-5.,5.) @ b[1:]


def assess(hum, sim, pars):
    support = set(map(tuple,pars["support"]))
    x,y,w,_ = matrix(hum,sim,support)
    z = logit(x,pars)
    nll = np.average(np.logaddexp(0,z)-y*z,weights=w)
    menus = defaultdict(dict)
    for row in sim:
        (t,tier,size),root,x,side,body,health,rank = row
        if t in (8,10) and (t,tier,size) in support:
            if side in menus[root,t]:
                raise ValueError("Repeated native END in one comparison")
            menus[root,t][side] = (tier,size,body,health,rank,float(logit(x,pars)))
    byroot = defaultdict(list)
    for (root,t),pair in menus.items():
        if set(pair) != {0,1}:
            continue
        a,b = pair[0],pair[1]
        if a[:2] != b[:2] or max(a[2],b[2]) > 1.25*max(1,min(a[2],b[2])) or abs(a[3]-b[3]) > 8:
            continue
        delta = b[4]-a[4]
        # Positive gain over a fair choice between both actually reached states.
        shape = .5*np.sign(a[5]-b[5])*delta
        body = .5*np.sign(a[2]-b[2])*delta
        byroot[root].append([shape,body,shape-body])
    if not byroot:
        return dict(held_domain_nll=nll,paired_roots=0,pass_gate=False)
    arr = np.asarray([np.mean(v,axis=0) for v in byroot.values()])
    rng = np.random.default_rng(240181)
    draws = arr[rng.integers(len(arr),size=(5000,len(arr)))].mean(1)
    ci = np.quantile(draws,[.025,.975],axis=0).T
    return dict(held_domain_nll=nll,neutral_nll=np.log(2),held_domain_records=len(y),paired_roots=len(arr),paired_turns=sum(map(len,byroot.values())),
        shape_body_increment=arr.mean(0).tolist(),ci95=ci.tolist(),
        pass_gate=bool(nll < np.log(2)-.015 and len(arr) >= 50 and ci[0,0] > 0 and arr[:,2].mean() > 0))


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        _,_,cat,_,_ = r.train.field.inputs()
        data = mix.read(c.direct.pilot.DATA/"banks/train.json")
        if data["role"] != "train" or len(set(data["source_games"])) != 185:
            raise ValueError("Source role mismatch")
        locks = {s:sorted(data["source_games"],key=lambda k:hashlib.sha256(f"shape-{s}-{k}".encode()).digest()) for s in d.SEEDS}
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)), data=r.train.sha(d.OUT/"data-protocol.json"),
            bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"), source_fitting={s:v[:149] for s,v in locks.items()},
            source_hold={s:v[149:] for s,v in locks.items()}, concepts=["https://arxiv.org/abs/1906.05274","https://arxiv.org/abs/1807.06158"],
            question="Would matching recorded board state distributions be a justified auxiliary training goal given that T10 absolute human-scale stat totals are almost never reached? This is a frozen supervised density-ratio proxy qualification, not a full adversarial imitation algorithm. Use recorded boards alone; do not infer actions or consecutive observations of the same individual across rounds. No claimed human optimality.",
            representation="T6..10, 3..7 units, both domains use the exact same native card catalogue. Continuous normalized attack and health shares, within-board concentration, normal-card duplication and average public printed capability/tribe/golden/tier terms, covariance of tags with relative size. No absolute body, player ID, card instance, source, final rank or unshared scanner fields enter the classifier. Balance the two domains and each supported cell (same turn, tier, count). Each source/root contributes equal within-cell weight. Fit requires >=3 recorded sources and >=8 native roots/cell. Independent source split 149/36 per seed within 185, native 36/12 blocks per seed; labels and both domains' test data excluded from all fits. Cell balancing prevents learning simply to fill board slots or raise tier.",
            decision="Lock both fits first. On held source/native rows require balanced conditional NLL at least .015 below log(2). Then among stochastic siblings with both observed T8 or T10 ENDs, exact tier and board count, body ratio <=1.25 and health+armor difference <=8, test whether higher human-shape score identifies a better realized terminal rank than fair random sibling selection and simple higher body. Average eligible turns within native root and bootstrap roots. Require >=50 independent matched roots/seed, strictly positive lower bound vs random and positive point improvement over body in each seed. This screens possible training signals only. Hidden realized future, opponents' hands and terminal rank stay separate from deployment. If it fails do not issue the shape-based PPO reward."))
        if register:
            return
        model = Shape(cat)
        hum = human(data,model)
        by = {}
        for s in d.SEEDS:
            folder = OUT/str(s)
            if not (folder/"weights.json").exists():
                rows = [v for i in range(d.BLOCKS) if i%4 != 3 for v in native(s,i,model)]
                known = set(locks[s][:149])
                store.freeze(folder/"weights.json",fit([v for v in hum if v[1] in known],rows))
            by[s] = r.train.sha(folder/"weights.json")
        store.freeze(OUT/"locked.json",by)
        report = {}
        for s in d.SEEDS:
            rows = [v for i in range(d.BLOCKS) if i%4 == 3 for v in native(s,i,model)]
            unseen = set(locks[s][149:])
            report[s] = assess([v for v in hum if v[1] in unseen],rows,mix.read(OUT/str(s)/"weights.json"))
        store.freeze(OUT/"held.json",dict(seeds=report,qualified=all(v["pass_gate"] for v in report.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
