"""Collect matched whole-round option interventions with independently preassigned later recruitment."""
import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_native_round_options37 as check

fit, order, base, mix, store, r, c = check.fit, check.order, check.base, check.mix, check.store, check.r, check.c
torch, np, L = check.torch, check.np, check.L
OUT = fit.OUT.parent / "native-option-values-v1"
RUN = fit.RUN.parent / OUT.name
SEEDS = {19001:861735037, 29003:871735037}
BLOCKS = tuple(range(1,129))
OPTIONS = (-1,0,1,2,3)
MASS = np.array([.5,.125,.125,.125,.125])
TURNS = tuple(range(2,15))


def protocol():
    if not mix.read(check.OUT/"results.json")["qualifies"]:
        raise ValueError("The two learned operating axes failed the prospective execution test")
    store.freeze(OUT/"collection-protocol.json",dict(code=r.train.sha(Path(__file__)),execution=r.train.sha(check.OUT/"results.json"),
        lower_policy=r.train.sha(fit.OUT/"locked.json"),lower_code=r.train.sha(Path(fit.__file__)),
        source_bank=185,native=order.study.repair.NEW,seeds=SEEDS,blocks=BLOCKS,options=OPTIONS,
        later_mode_probability=MASS.tolist(),turns=TURNS,
        sampling="Each seed has 4096 genuinely new normal native openings in 128 groups of 32. Predetermine one "
                 "intervention turn per opening cycling through T2..14; no selection on survival, offer, behavior or rank. "
                 "For every optional recruit turn in each opening draw one independent background command using its own "
                 "seed, unused in game RNG; probability .50 for unchanged greedy clone, .125 for each of four learned "
                 "modes. At the assigned turn run all FIVE possibilities from the shared normal prefix; before and after "
                 "that turn prospective background commands use identical indexed draws across arms. Lower actors "
                 "react to the visible state and their strictly prior elective actions. No branch reads another future. "
                 "No fee override, prices, reward and other seats identical. Keep early death and zero divergence. "
                 "The remainder after T14 is always handled by the unchanged clone. Total 40,960 training terminals.",
        evidence="Store first elective visible state features for each eligible round, selected option, native decision "
                 "index, actual within-round transactions, action paths, source assignments, terminal placements and "
                 "resource receipts. Pair by original native seed and assigned turn. Verify identical actual prefix, "
                 "public root, options schedule and opponent stream, and identical terminals when the root is missed. "
                 "All siblings belong to one dataset partition. Every eighth block is reserved for predictive diagnosis. "
                 "Sealed and 40-source libraries excluded. No checkpoint chosen from these branches.",
        learning="Primary upper policy fits raw matched utility contrasts (-rank+2.1*first) for full-round alternatives "
                 "relative to clone, with backward continuation corrections across rounds. Compare with same-data "
                 "one-step return selection, a state-blind schedule and unchanged lower clone. Require future cold-start "
                 "validation for a utility claim; prospective branch assignment alone is not autonomous investment."))


def key_for(s, block):
    return SEEDS[s] + 128*block


def receipt(s, block):
    return OUT/str(s)/f"block-{block:03}.json"


def assignment(s,key):
    rng = np.random.default_rng([s,key,862719])
    return rng.choice(OPTIONS,size=(32,15),p=MASS)


def visible_summary(model, f, ids):
    """Only current public recruiting state; never use mode, future offer, opponent assignment or payout."""
    parts = [torch.asinh(f[:,:L.F["board"][0]])]
    emb = model.original.actor.card
    for name in ("board","hand","shop","choice"):
        lo,hi = L.C[name]
        raw = f[:,slice(*L.F[name])].reshape(len(f),hi-lo,-1)
        present = raw[:,:,0]>0
        count = present.sum(1)
        body = 1 if name=="board" else 10
        stats = raw[:,:,body:body+2]*present[:,:,None]
        card = ids[:,lo-L.C["board"][0]:hi-L.C["board"][0]].long()
        parts.extend((torch.log1p(count[:,None]),torch.asinh(stats.sum(1)),torch.asinh(stats.max(1).values),
                      (emb(card)*present[:,:,None]).sum(1)/count[:,None].clamp_min(1)))
    result = torch.cat(parts,1).detach().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite public operating context")
    return result


class Router(torch.nn.Module):
    def __init__(self,model,choose):
        super().__init__()
        self.model = model
        self.choose = choose
        self.turn = np.full(32,-1)
        self.menu_turn = np.full(32,-1)
        self.mode = np.full(32,-1)
        self.history = np.zeros((32,4),np.int32)
        self.cursor = np.zeros(32,int)
        self.rounds = [[] for _ in range(32)]

    def observe(self,obs,own):
        self.own = own
        self.active = own[obs["action_mask"][own].sum(1)>1]
        lanes = own//8
        turns = np.rint(20*obs["features"][own,0]).astype(int)
        changed = self.turn[lanes]!=turns
        self.history[lanes[changed]] = 0
        self.mode[lanes[changed]] = -1
        self.turn[lanes] = turns

    def forward(self,f,ids,mask,hero):
        lanes = self.active//8
        if len(lanes)!=len(f):
            raise ValueError("Incorrect learning-seat batch")
        current = self.turn[lanes]
        new = np.flatnonzero((current>=2)&(current<=14)&(current!=self.menu_turn[lanes]))
        if len(new):
            # First elective observation of each round; features are local so computation is lane invariant.
            states = visible_summary(self.model,f[new],ids[new])
            for j,state in zip(new,states,strict=True):
                h,t = int(lanes[j]),int(current[j])
                selected = self.choose(h,t,state)
                if selected not in OPTIONS:
                    raise ValueError("Unknown high-level action")
                self.mode[h] = selected
                self.menu_turn[h] = t
                self.rounds[h].append(dict(turn=t,index=int(self.cursor[h]),mode=int(selected),
                    features=state.tolist(), own_events=[0,0,0,0],elective=0))
        pad = torch.arange(32).clamp(max=len(f)-1)
        inputs = [z[pad] for z in (f,ids,mask,hero)]
        cmds = self.mode[lanes]
        if np.all(cmds==-1):
            return self.model.original(*inputs)[:len(f)]
        # Capture the same call's base logits so neutral lanes pay for one backbone evaluation.
        original = []
        hook = self.model.original.register_forward_hook(lambda module,args,value:original.append(value))
        try:
            actual,_ = self.model(*inputs,torch.from_numpy(np.maximum(cmds,0))[pad],
                                  torch.from_numpy(self.history[lanes])[pad])
        finally:
            hook.remove()
        return torch.where(torch.from_numpy(cmds>=0)[:,None],actual[:len(f)],original[0][:len(f)])

    def applied(self,obs,moves):
        lanes = self.active//8
        events = fit.flags(moves[self.active],obs["features"][self.active,11])
        self.history[lanes] += events
        for h in lanes:
            if 2<=self.turn[h]<=14:
                row = self.rounds[h][-1]
                row["elective"] += 1
                row["own_events"] = self.history[h].tolist()
        self.cursor[self.own//8] += 1


def play(field,model,s,key,choose):
    ctl = Router(model,choose)
    observe,step = c.observation,c.step
    def before(env,seats,live):
        obs,own,moves = observe(env,seats,live)
        ctl.observe(obs,own)
        return obs,own,moves
    def execute(env,live,moves,obs):
        ctl.applied(obs,moves)
        return step(env,live,moves,obs)
    with patch.object(c,"observation",before),patch.object(c,"step",execute):
        rows,cost,_ = base.play(order.study.engine,field,ctl,key,32,False,s)
    for h,g in enumerate(rows):
        if len(g["actions"])!=ctl.cursor[h]:
            raise ValueError("Own action count changed")
        g["option_rounds"] = ctl.rounds[h]
    return rows,cost


def verify(arms, turns, schedule):
    base.source_parity({a:[z["rows"]] for a,z in arms.items()})
    eligible,changed = 0,0
    for h in range(32):
        ref = arms[-1]["rows"][h]
        turn = int(turns[h])
        event = next((o for o in ref["option_rounds"] if o["turn"]==turn),None)
        if event:
            eligible += 1
        altered = False
        for a,tape in arms.items():
            row = tape["rows"][h]
            if row["native_seed"]!=ref["native_seed"]:
                raise ValueError("Original native hall changed between options")
            for e in row["option_rounds"]:
                expected = a if e["turn"]==turn else schedule[h,e["turn"]]
                if e["mode"]!=expected:
                    raise ValueError("Noncausal reassignment")
            pivot = next((o for o in row["option_rounds"] if o["turn"]==turn),None)
            if event is None:
                if pivot is not None or row["actions"]!=ref["actions"] or row["placement"]!=ref["placement"]:
                    raise ValueError("Assignment changed a missed opening")
            elif (pivot is None or pivot["features"]!=event["features"] or pivot["index"]!=event["index"] or
                  row["actions"][:event["index"]]!=ref["actions"][:event["index"]]):
                raise ValueError("Matched visible option origin diverged before intervention")
            altered |= row["actions"]!=ref["actions"]
        changed += altered
    return eligible,changed


def collect(s, engineering=False):
    field,cat,_,_ = order.study.inputs()
    model = fit.network(cat,s).eval()
    fit.restore(s,fit.EPOCHS,model)
    for block in ((0,) if engineering else BLOCKS):
        dest = (OUT/str(s)/"fixture.json") if engineering else receipt(s,block)
        if dest.exists():
            continue
        if base.paused():
            return
        key = key_for(s,block)
        schedule = assignment(s,key)
        turns = 2+(np.arange(32)+32*block)%13
        arms,refs = {},{}
        for a in OPTIONS:
            if base.paused():
                return
            path = RUN/str(s)/f"block-{block:03}"/f"option-{a}.json.gz"
            if not path.exists():
                def choose(h,t,state):
                    return int(a if turns[h]==t else schedule[h,t])
                rows,cost = play(field,model,s,key,choose)
                c.gzip_write(path,dict(rows=rows,cost=cost,assigned=turns.tolist(),seed=s,block=block,arm=a))
            tape = c.read_gz(path)
            if (tape["seed"],tape["block"],tape["arm"],tape["assigned"])!=(s,block,a,turns.tolist()):
                raise ValueError("Recovered wrong option family")
            arms[a]=tape
            refs[str(a)]=dict(path=str(path),sha256=r.train.sha(path))
        eligible,changed = verify(arms,turns,schedule)
        key_ids=[g["native_seed"] for g in arms[-1]["rows"]]
        if len(set(key_ids))!=32:
            raise ValueError("Repeated source opening")
        store.freeze(dest,dict(seed=s,block=block,key=key,native_seeds=key_ids,assigned=turns.tolist(),
            fully_paired=32,reached=eligible,changed=changed,terminals=160,archives=refs,
            physical_steps=sum(v["cost"]["physical_steps"] for v in arms.values()),
            batches=sum(v["cost"]["batches"] for v in arms.values())))
        print(s,block,"assigned",32,"reached",eligible,"changed",changed,flush=True)
    if not engineering:
        paths = [receipt(s,i) for i in BLOCKS]
        if len({h for p in paths for h in mix.read(p)["native_seeds"]})!=32*len(paths):
            raise ValueError("Overlapping collection roots")
        store.freeze(OUT/str(s)/"complete.json",dict(blocks=[r.train.sha(p) for p in paths],terminals=160*len(paths)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","fixture","19001","29003"))
    mode=cli.parse_args().mode
    protocol()
    torch.set_num_threads(1)
    if mode!="register":
        with base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            for s in (SEEDS if mode=="fixture" else (int(mode),)):
                folder=OUT/str(s)
                folder.mkdir(parents=True,exist_ok=True)
                with mix.research.run_lock(folder):
                    collect(s,mode=="fixture")
