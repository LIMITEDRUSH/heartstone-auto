"""Deploy the locked sequential policy on fresh normal games and preserve every decision tape."""
import argparse
from pathlib import Path

import learn_sequential_recruit37 as fit
import collect_goal_recruit37 as data
from continue_public_standing_ppo37 import deferred_opponent_discover

m, np, r, c, mix = fit.method, fit.np, data.r, data.c, data.mix


class Policy:
    def __init__(self, view, expert, weights, n, action_key, side=0, capture=False):
        self.view, self.expert, self.weights, self.capture = view, expert, weights, capture
        self.rng = [np.random.default_rng(np.random.SeedSequence([action_key,i,side,193])) for i in range(n)]
        self.turn = np.full(n,-1); self.count = np.zeros(n,int); self.step = np.zeros(n,int)
        self.paid = np.zeros(n,bool); self.log = [[] for _ in range(n)]

    def __call__(self,f,ids,raw,lanes):
        clean = self.expert(f,ids,raw,lanes).astype(float)/.5
        gumbel = np.stack([self.rng[i].gumbel(size=245) for i in lanes])
        original = (clean+gumbel).argmax(1)
        ff,ii = data.public(f,ids)
        turns = np.rint(f[:,0]*20).astype(int)
        new = lanes[self.turn[lanes]!=turns]
        self.count[new] = 0; self.turn[lanes] = turns
        first,second,p0,p1 = m.menus(m.probabilities(clean.astype(np.float32)))
        hits = np.flatnonzero((turns>=4)&(turns<=14)&(ff[:,self.view.pending]>0)&(p1>=.08))
        records = []
        for j in hits:
            lane = lanes[j]; self.count[lane] += 1
            visit = self.count[lane]
            if visit not in (1,3):continue
            pair = (first[j],second[j]); mass = np.array([p0[j],p1[j]])
            x,h = self.view.describe(ff[j],ii[j],pair,mass,self.paid[lane],visit)
            change = float(m.shift(h@self.weights["effect"],mass)) if self.weights is not None else 0.
            for g,ratio in zip(pair,(1-change/mass[0],1+change/mass[1]),strict=True):
                clean[j,m.GROUP==g] += np.log(ratio)
            row = dict(stage=2*(int(turns[j])-4)+int(visit==3),step=int(self.step[lane]),paid=bool(self.paid[lane]),
                       commands=[int(a) for a in pair],mass=mass.tolist(),shift=change,original=int(original[j]))
            if self.capture:row.update(x=x,h=h)
            records.append((j,row))
        out = clean+gumbel
        actual = out.argmax(1)
        for j,row in records:
            row["actual"] = int(actual[j]); self.log[lanes[j]].append(row)
        self.paid[lanes] |= (actual==3)&(f[:,11]>0)
        self.step[lanes] += 1
        return out


def fixture(engine,field,net,view,experts):
    receipts = {}
    for s in fit.SEEDS:
        meta = fit.read(fit.ARCHIVE/str(s)/"block-000.json")
        key = meta["key"]
        reference = c.read_gz(fit.ARCHIVE/str(s)/"block-000.json.gz")["games"][0]
        actor = Policy(view,experts[s],None,32,key,capture=True)
        *_,rows = mix.games.rollout(engine,field[0],net,key,32,actor,trace=True,source_order=field[1])
        with np.load(fit.read(fit.OUT/str(s)/"data-000.json")["path"]) as z:
            checked = 0
            for lane,(game,known) in enumerate(zip(rows,reference,strict=True)):
                if game!=known:raise ValueError("Baseline changed accepted actions, sources or terminal")
                ix = np.flatnonzero(z["episode"]==lane)
                for j,row in zip(ix,actor.log[lane],strict=True):
                    if (row["stage"]!=z["stage"][j] or row["step"]!=z["index"][j] or row["paid"]!=z["paid"][j]
                        or row["actual"]!=z["actual"][j] or row["commands"]!=z["cmd"][j].tolist()
                        or not np.allclose(row["mass"],z["p"][j],atol=1e-7,rtol=0)
                        or not np.allclose(row["h"],z["h"][j],atol=1e-6,rtol=0)
                        or not np.allclose(row["x"],z["x"][j],atol=1e-6,rtol=0)):
                        raise ValueError("Online decision inputs differ from training")
                    checked += 1
        receipts[s] = dict(roots=32,full_tape_equal=True,opportunities_checked=checked)
    fit.record(fit.OUT/"native-fixture.json",receipts)


def main(mode):
    folder = fit.OUT/"normal"
    fit.record(folder/"protocol.json",dict(driver=fit.digest(Path(__file__)),training=fit.digest(fit.OUT/"protocol.json"),
               reference="Replicate the entire first fit block in each seed with the zero-change sampling policy before new deployment. Verify every gate, pre-action input and item probability from the serialized training records. Two unrelated RNG schedules for native openings and policy Gumbels, matched across treatments and seeds. Use both original greedy parent controls, both economic greedy and matched stochastic controls, and both terminal-only learners. Full ordinary native rank and complete source exposures."))
    if mode=="register":return
    q=fit.read(fit.OUT/"held.json")
    if not q["qualifies"]:
        fit.record(folder/"skipped.json",dict(qualifier=fit.digest(fit.OUT/"held.json"),reason="Offline admission gate failed"))
        return
    engine,bank,cat,parents,ref = r.train.field.inputs()
    view = m.PublicFeatures(dict(engine.layout()))
    raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
    head=mix.read(r.base.donor.HEAD);r.train.old.expect_sha(Path(head["path"]),head["sha256"])
    r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.25)
    net=c.load_policy(head["path"],"cuda"); experts=data.controls.experts(cat,raw)
    fit.record(folder/"inputs.json",dict(locked=fit.digest(fit.OUT/"locked.json"),head=head,parents={s:h for s,(p,h) in parents.items()},
        economic={s:fit.digest(r.opening.OUT/str(s)/"gen-024.json") for s in parents},bank=ref["replay_banks"]["warmstart"],
        native=engine.build_info()["source_hash"],native_keys=fit.FRESH,policy_keys=[798_311_909+j*1093 for j in range(8)]))
    with mix.research.run_lock(fit.OUT), deferred_opponent_discover():
        if not (fit.OUT/"native-fixture.json").exists():fixture(engine,field,net,view,experts)
        runs={}
        for s,(path,h) in parents.items():
            r.train.old.expect_sha(path,h);parent=c.load_policy(path,"cuda")
            weightfile=fit.OUT/str(s)/"weights.json"
            r.train.old.expect_sha(weightfile,fit.read(fit.OUT/"locked.json")[str(s)])
            models=fit.read(weightfile)["models"]
            for role in ("parent","economic","stochastic",*fit.ROLES):
                label=f"{s}-{role}";runs[label]=[]
                for j,key in enumerate(fit.FRESH):
                    if fit.PAUSE.exists():return
                    dest=folder/label/f"{key}.json.gz"
                    if not dest.exists():
                        actor=None if role=="parent" else experts[s]
                        if role in ("stochastic",*fit.ROLES):
                            actor=Policy(view,experts[s],models.get(role),32,798_311_909+j*1093)
                        *_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else net,key,32,actor,
                                                  trace=True,source_order=field[1])
                        if isinstance(actor,Policy):
                            for lane,row in enumerate(rows):row["recruit_choices"]=actor.log[lane]
                        c.gzip_write(dest,rows)
                    runs[label].append(c.read_gz(dest))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};pairs={};gains=[];passes=[]
        for s in parents:
            label=f"{s}-sequential";controls=[f"{t}-parent" for t in parents]+[f"{s}-{role}" for role in ("economic","stochastic","terminal")]
            pairs[label]={v:r.compare.interval(r.compare.compare(runs[label],runs[v],False)) for v in controls}
            gain=pairs[label][f"{s}-parent"]["estimate"][0];gains.append(gain)
            passes.append(all(v["estimate"][0]>0 for v in pairs[label].values()) and absolute[label]["first"]>=1
                          and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
        fit.record(folder/"results.json",dict(absolute=absolute,paired=pairs,qualifies=bool(all(passes) and np.mean(gains)>=.10)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("register","run"))
    main(parser.parse_args().mode)
