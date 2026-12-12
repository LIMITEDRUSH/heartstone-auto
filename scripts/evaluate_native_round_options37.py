"""Prospectively assign a learned option for one round and measure its actual native effects."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_native_round_options37 as fit
import evaluate_native_order37 as assess
import evaluate_sequential_payment37 as payment

base, order, torch, np, L, mix, store, r = fit.base, fit.order, fit.torch, fit.np, fit.L, fit.mix, fit.store, fit.r
c = order.c
OUT = fit.OUT / "execution"
KEYS = tuple(851735037 + 64*i for i in range(8))
ROLES = (-1, 0, 1, 2, 3)


def register():
    store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), training=r.train.sha(fit.OUT/"protocol.json"),
        native=order.study.repair.NEW, keys=KEYS, roles=ROLES, roots=256, sources=185,
        assignment="T=3+((lane+block_index) mod 8). Each normal root receives all four prospectively set commands, "
                   "or none, on the same single preassigned turn. Before and after that turn the same frozen clone "
                   "acts greedily. Only previous elective own actions advance the visible history. Matching full "
                   "prefix is required. Unreached turns stay in denominator. Read eligibility criteria from training protocol. "
                   "Both paired factorial contrasts average the two levels of the other command within the root. "
                   "10,000 root bootstrap draws, conditional on these 185 sources. Record all raw terminal and postpaid outcomes."))


class Controller(torch.nn.Module):
    def __init__(self, policy, assigned, role):
        super().__init__()
        self.policy = policy
        self.assigned = np.asarray(assigned)
        self.role = role
        self.turn = np.full(len(assigned), -1)
        self.history = np.zeros((len(assigned), 4), np.int32)
        self.totals = np.zeros_like(self.history)
        self.reached = np.zeros(len(assigned), bool)
        self.first = np.full(len(assigned), -1)
        self.cursor = np.zeros(len(assigned), int)

    def observe(self, obs, own):
        self.own = own
        self.active = own[obs["action_mask"][own].sum(1) > 1]
        lanes = own//8
        turns = np.rint(20*obs["features"][own, 0]).astype(int)
        self.history[lanes[self.turn[lanes] != turns]] = 0
        self.turn[lanes] = turns
        new = lanes[(turns == self.assigned[lanes]) & ~self.reached[lanes]]
        self.reached[new] = True
        self.first[new] = self.cursor[new]

    def forward(self, f, ids, mask, hero):
        lanes = self.active//8
        if len(lanes) != len(f):
            raise ValueError("Native elective lane alignment changed")
        pad = torch.arange(32).clamp(max=len(f)-1)
        inputs = [v[pad] for v in (f,ids,mask,hero)]
        original = self.policy.original(*inputs)[:len(f)]
        use = self.turn[lanes] == self.assigned[lanes]
        if self.role == -1 or not use.any():
            return original
        cmd = torch.full((32,),self.role,dtype=torch.long)
        past = torch.from_numpy(self.history[lanes])[pad]
        trained, _ = self.policy(*inputs,cmd,past)
        return torch.where(torch.from_numpy(use)[:,None], trained[:len(f)], original)

    def applied(self, obs, moves):
        lanes = self.active//8
        events = fit.flags(moves[self.active], obs["features"][self.active, 11])
        self.history[lanes] += events
        target = self.turn[lanes] == self.assigned[lanes]
        self.totals[lanes[target]] += events[target]
        self.cursor[self.own//8] += 1


def play(field, model, s, key, index, role):
    ctl = Controller(model, 3 + (np.arange(32)+index)%8, role)
    observe, step = c.observation, c.step
    def before(env,seats,live):
        obs, own, moves = observe(env,seats,live)
        ctl.observe(obs,own)
        return obs,own,moves
    def apply(env,live,moves,obs):
        ctl.applied(obs,moves)
        return step(env,live,moves,obs)
    with patch.object(c,"observation",before), patch.object(c,"step",apply):
        rows, cost, _ = base.play(order.study.engine,field,ctl,key,32,False,s)
    for h,g in enumerate(rows):
        if len(g["actions"]) != ctl.cursor[h]:
            raise ValueError("Actual own actions do not match the command clock")
        g.update(assigned_turn=int(ctl.assigned[h]), assigned_mode=role, reached=bool(ctl.reached[h]),
                 first_index=int(ctl.first[h]), elective_turn_events=ctl.totals[h].tolist())
    return rows, cost


def parity(ref, new):
    for a,b in zip(ref,new,strict=True):
        pos = a["first_index"]
        if (a["native_seed"],a["assigned_turn"],pos) != (b["native_seed"],b["assigned_turn"],b["first_index"]):
            raise ValueError("Divergence before the nominated round")
        if pos < 0:
            if a["actions"] != b["actions"] or a["placement"] != b["placement"]:
                raise ValueError("Policy affected an unreached round")
        elif a["actions"][:pos] != b["actions"][:pos]:
            raise ValueError("Different native action prefix")


def check_fixture(cat):
    fit.fixture()
    for seed in fit.dataset.SEEDS:
        path = fit.OUT / str(seed) / "initial-test.json"
        if path.exists():
            continue
        m = fit.network(cat,seed)
        with fit.offline.shard(seed,1,"actor") as d:
            f, _, turns, _, lo, hi, prev, modes = fit.read_rounds(d)
            ix = np.linspace(0,len(f)-1,256).astype(int)
            mask = torch.from_numpy(np.unpackbits(d["mask"][ix],axis=1,count=245).astype(bool))
            args = (torch.from_numpy(f[ix]),torch.from_numpy(d["ids"][ix]),mask,torch.from_numpy(d["hero"][ix]))
            cmd = torch.from_numpy(np.repeat(modes,hi-lo)[ix])
            target = torch.from_numpy(d["action"][ix].astype(np.int64))
            assert np.all(turns >= 0)
        with torch.no_grad():
            orig = m.original(*args)
        z, _ = m(*args,cmd,torch.from_numpy(prev[ix]))
        if not torch.equal(z[mask],orig[mask]) or not torch.equal(z.argmax(1),orig.argmax(1)):
            raise ValueError("Zero option changes initial legal scores")
        torch.nn.functional.cross_entropy(z,target).backward()
        grad = float(m.family.weight.grad.norm())
        if not np.isfinite(grad) or grad <= 0 or any(p.grad is not None for p in m.original.parameters()):
            raise ValueError("Option gradients did not remain on the new heads")
        store.freeze(path,dict(seed=seed,draws=256,init_scores_exact_on_legal=True,gradient=grad,
                              current_action_excluded_from_progress=True,round_and_lane_reset=True))


def estimate(values):
    rng = np.random.default_rng(852881)
    means = values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
    return dict(mean=float(np.mean(values)),ci95=np.quantile(means,[.025,.975]).tolist())


def run():
    if (OUT/"results.json").exists():
        return
    field, cat, _, _ = order.study.inputs()
    check_fixture(cat)
    locks = mix.read(fit.OUT/"locked.json")
    if locks != {str(s):mix.read(fit.receipt(s,fit.EPOCHS))["checkpoint"] for s in fit.dataset.SEEDS}:
        raise ValueError("Changed option endpoint")
    store.freeze(OUT/"lock.json",dict(models=locks,protocol=r.train.sha(OUT/"protocol.json")))
    runs, absolute, contrasts, gates = {}, {}, {}, {}
    for s in fit.dataset.SEEDS:
        model = fit.network(cat,s).eval()
        fit.restore(s,fit.EPOCHS,model)
        factors = {}
        for mode in ROLES:
            blocks = runs[s,mode] = []
            for i,key in enumerate(KEYS):
                if base.paused():
                    return
                path = OUT/str(s)/str(mode)/f"{key}.json.gz"
                if not path.exists():
                    with payment.track_deployments(cat) as units, assess.count_native_caps() as caps:
                        rows,cost = play(field,model,s,key,i,mode)
                    for g,u,cap in zip(rows,units,caps,strict=True):
                        g.update(acquisitions=list(u.values()),cap_closes=cap)
                    c.gzip_write(path,dict(rows=rows,cost=cost))
                rows = c.read_gz(path)["rows"]
                if mode != -1:
                    parity(runs[s,-1][i],rows)
                blocks.append(rows)
            rows = sum(blocks,[])
            if len({g["native_seed"] for g in rows}) != 256:
                raise ValueError("Incorrect prospective opening count")
            ev = np.asarray([g["elective_turn_events"] for g in rows])
            factors[mode] = np.column_stack((ev[:,0]>0,(ev[:,1]>0)&(ev[:,2]>0))).astype(float)
            absolute[f"{s}/{mode}"] = dict(assess.summarize(blocks),
                reached=sum(g["reached"] for g in rows), events=ev.sum(0).tolist(),
                actual_paid_and_turnover=factors[mode].sum(0).astype(int).tolist(),
                higher_tier_fielded=sum(any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1
                                            for e in g["acquisitions"]) for g in rows))
        pay = estimate(((factors[2]+factors[3]-factors[0]-factors[1])*.5)[:,0])
        rotate = estimate(((factors[1]+factors[3]-factors[0]-factors[2])*.5)[:,1])
        contrasts[str(s)] = dict(payment=pay,turnover=rotate)
        gates[str(s)] = pay["mean"]>=.10 and rotate["mean"]>=.08 and min(pay["ci95"][0],rotate["ci95"][0])>0
    base.source_parity(runs)
    store.freeze(OUT/"results.json",dict(absolute=absolute,contrasts=contrasts,gates=gates,qualifies=all(gates.values()),
        validation_sources=0,sealed_sources=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","fixture","run"))
    mode = cli.parse_args().mode
    torch.set_num_threads(1)
    register()
    if mode == "fixture":
        check_fixture(order.study.inputs()[1])
    elif mode == "run":
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
