"""On-policy market training under the already qualified full-native composite controller."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import check_normal_market_operator37 as market

base,order,store,fit,c,r,mix = market.base,market.order,market.store,market.fit,market.c,market.r,market.mix
torch,np = market.torch,market.np
OUT,RUN = market.OUT.parent/"routed-market-ppo-v1",market.RUN.parent/"routed-market-ppo-v1"
TRAIN = {19001:1709735037,29003:1719735037}
DEV = tuple(1729735037+64*i for i in range(32))
ROLES = ("whole","late")
END,DRAWS = 384,1024
M = torch.tensor(market.MARKET)


def register():
    origin = mix.read(market.OUT/"results.json")
    if not origin["qualifies"]: raise ValueError("No qualifying whole-game trader")
    old = mix.read(market.OUT/"protocol.json")
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),assessment_code=r.train.sha(Path(__file__).with_name("evaluate_routed_market37.py")),
        actor_code=r.train.sha(Path(market.__file__)),base_experiment=r.train.sha(market.OUT/"results.json"),
        native=old["engine"],bank=old["bank"],actors=old["heads"],clones=old["clones"],traders=old["operators"]["1536"],
        seeds=TRAIN,validation=DEV,updates=END,draws=DRAWS,
        rationale="The learned market operator trained on an earlier restricted stand-alone policy improved in a different full-native composite at deployment. The complete composite reaches top four frequently on the training bank but first rarely. Now collect and optimize the trader INSIDE its actual investment, prompt and repeat-menu controller. Compare adapting from T1 versus retaining the successful greedy opening and adapting from T8. Prior postpayment and T5-10 tests used another, weaker controller. No change to investment scores and no action-frequency reward.",
        learning="For each arm/seed/update run 32 new normal full-rule lobbies with trained investor and revisits. On ordinary first visits where the investor proposes a market action and >=2 eligible trades, sample the trader's conditional legal softmax during the arm's active window. Use the frozen greedy donor otherwise. Only optimizer and policy noise differ from greedy deployment in that window. Whole uses every turn; late requires turn >=8, irrespective of fee, board or result. Opponents and opening RNG independent by training seed, shared across arms within seed. Lane-indexed per-update categorical action RNG. Public logits for the entire market, not isolated forced interventions. No privileges, target labels, added caps, reset starting states or outcome filtering.",
        objective="Full-terminal MC actor advantage (4.5-rank+2.1*first)/4 minus preupdate public rank-distribution value. Fixed 1024 optimizer decisions per arm/update, permutation without replacement when possible; include all then uniform replacement if fewer. Scale actor mean by number of eligible choices/(32*64). PPO clip .15, entropy .002, public rank cross entropy .20, clip gradient norm 1, four batches of 256. AdamW lr .00012, wd .0002 reset identically from each seed's market-1536; no intermediate selection. Preserve real rank, wins, paid and post-fee coverage, root and decision counts, optimizer and next keyed RNG. Frozen donor still serves earlier turns in late.",
        assessment="After both seeds/arms lock, take 1024 shared new normal training-bank development openings. Report complete rank/first/top4/eighth, verified wallet fees, free/tier and higher-tier same-EID play by next turn. Two primary contrasts versus the frozen current early1536 package; paired root 97.5% percentile intervals, equal seed within each common root. Qualify only if both seed raw-rank gains >0, average >=.10 with lower>0, each seed first >=1 and not fewer than warm, top4/eighth point protection 2pp and >=32 paid, >=16 higher-tier plays. Prioritize whole unless late alone qualifies or both qualify and late's pooled mean placement improves at least .05 over whole with both seed gains >0. No standalone first claim without required 2pp and confirmation. All development, no sealed use."))


class Trader(torch.nn.Module):
    def __init__(self,donor,role):
        super().__init__()
        self.warm = donor.requires_grad_(False)
        self.learner = deepcopy(donor).requires_grad_(True)
        self.role = role
        self.last = None

    def active(self,f):
        return torch.ones(len(f),dtype=torch.bool) if self.role=="whole" else (f[:,0]*20).round()>=8

    def forward(self,f,ids,mask,hero):
        window = self.active(f)
        if window.all():
            z = self.learner(f,ids,mask,hero)
        elif not window.any():
            z = self.warm(f,ids,mask,hero)
        else:
            z = torch.where(window[:,None],self.learner(f,ids,mask,hero),self.warm(f,ids,mask,hero))
        self.last = z
        return z


class Collector(market.MarketPolicy):
    def __init__(self,actors,trader,seed,key):
        super().__init__(actors,trader,"early1536",seed,key,None)
        self.rng = [np.random.default_rng([1937903,seed,key,h]) for h in range(32)]
        self.tape = defaultdict(list)

    def forward(self,f,ids,mask,hero):
        before = self.eligible.copy()
        out = super().forward(f,ids,mask,hero)
        lanes = np.asarray(self.slots)//8
        active = self.trader.active(f).numpy() & (self.eligible[lanes]>before[lanes]) & (mask[:,M].sum(1).numpy()>1)
        ix = np.flatnonzero(active)
        if len(ix):
            raw = self.trader.last[ix][:,M].masked_fill(~mask[ix][:,M],-1e9)
            lp = raw.log_softmax(1)
            lane = lanes[ix]
            noise = np.stack([self.rng[h].gumbel(size=len(M)) for h in lane])
            local = (lp.numpy()+noise).argmax(1)
            selected = M[local].numpy()
            if not mask[ix,selected].all(): raise ValueError("Illegal sampled trade")
            value = (self.trader.learner.value(f[ix]).softmax(1)@base.UTILITY).numpy()
            for k,v in dict(f=f[ix].numpy(),ids=ids[ix].numpy(),mask=mask[ix].numpy(),hero=hero[ix].numpy(),
                   local=local,lp=lp[np.arange(len(ix)),local].numpy(),v=value,lane=lane,
                   post_fee=np.array([self.fees[h] is not None for h in lane])).items():
                self.tape[k].append(v)
            self.proposed[ix] = selected
            out[ix] = 0
            out[ix,selected] = 1
        return out


def collect(field,actors,net,s,key):
    ctl = Collector(actors,net,s,key)
    with ExitStack() as stack:
        stack.enter_context(patch.object(c,"observation",partial(ctl.bind,c.observation)))
        stack.enter_context(patch.object(c,"step",partial(ctl.advance,c.step)))
        rows,cost,_ = base.play(order.study.engine,field,ctl,key,32,False,s)
    for h,row in enumerate(rows): row["first_fee"]=ctl.fees[h]
    data = {k:torch.from_numpy(np.concatenate(v)) for k,v in ctl.tape.items()}
    if not data or len(set(g["native_seed"] for g in rows))!=32: raise ValueError("Missing normal market training decisions or roots")
    rank = torch.tensor([g["placement"]-1 for g in rows])
    data["rank"] = rank[data["lane"]]
    data["adv"] = base.UTILITY[data["rank"]]-data["v"]
    return rows,cost,data


def update(net,opt,data,key):
    rng = np.random.default_rng([key,713975])
    n = len(data["rank"])
    picks = rng.permutation(n)[:DRAWS]
    if len(picks)<DRAWS: picks = rng.permutation(np.r_[picks,rng.choice(n,DRAWS-len(picks))])
    d = {k:v[picks] for k,v in data.items()}
    groups = torch.arange(DRAWS).split(256)
    def log_probs(j):
        logits = net.learner(*(d[k][j] for k in ("f","ids","mask","hero")))
        return logits[:,M].masked_fill(~d["mask"][j][:,M],-1e9).log_softmax(1)
    def chosen(lp,j): return lp.gather(1,d["local"][j,None]).squeeze(1)
    with torch.no_grad():
        err = max((chosen(log_probs(j),j)-d["lp"][j]).abs().max().item() for j in groups)
    if err>.001: raise ValueError(f"Sampled probability differs from optimizer {err}")
    gradients = []
    for j in groups:
        lp = log_probs(j)
        ratio = (chosen(lp,j)-d["lp"][j]).exp()
        adv = d["adv"][j]
        pg = -torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()*n/(32*64)
        ce = torch.nn.functional.cross_entropy(net.learner.value(d["f"][j]),d["rank"][j])
        loss = pg + .20*ce + .002*(lp.exp()*lp).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.learner.parameters(),1.)
        if not torch.isfinite(grad): raise ValueError("Nonfinite market gradient")
        opt.step()
        gradients.append(float(grad))
    return dict(available=n,draws=DRAWS,distinct=len(set(picks)),preupdate_error=err,gradient=float(np.mean(gradients)),
        trained_origins=int(d["lane"].unique().numel()),first_draws=int((d["rank"]==0).sum()),
        post_fee_draws=int(d["post_fee"].sum()),t1_7_draws=int(((d["f"][:,0]*20).round()<8).sum()))


def index(s,role,i): return OUT/str(s)/role/f"update-{i:03}.json"


def restore(cat,s,role,i):
    initial = order.study.restore(cat,"ordinary",s,1536)[0].eval()
    net = Trader(initial,role).eval()
    opt = torch.optim.AdamW(net.learner.parameters(),lr=.00012,weight_decay=.0002)
    if i:
        ref = mix.read(index(s,role,i))["checkpoint"]
        path = Path(ref["path"])
        fit.offline.checked(path,ref["sha256"])
        state = torch.load(path,map_location="cpu",weights_only=True)
        if (state["seed"],state["role"],state["i"],state["next_key"],state["design"])!=(s,role,i,TRAIN[s]+128*(i+1),r.train.sha(OUT/"protocol.json")):
            raise ValueError("Incorrect market recovery point")
        net.learner.load_state_dict(state["learner"])
        opt.load_state_dict(state["opt"])
    return net,opt


def engineering(field,cat,actors,s):
    dst = OUT/str(s)/"engineering.json"
    if dst.exists(): return
    key = market.KEYS[0]
    old = mix.read(market.OUT/str(s)/"block-000.json")
    expected = market.archive(Path(old["path"]),old["sha256"])["early1536"]
    checks = {}
    for role in ROLES:
        net,opt = restore(cat,s,role,0)
        rows,cost = market.play(field,cat,actors,net,"early1536",s,key)
        if any(any(x[k]!=y[k] for k in ("native_seed","actions","first_fee","acquisitions","placement","sources")) for x,y in zip(rows,expected,strict=True)):
            raise ValueError("Untrained routed trader did not reproduce the full warm opening")
        samples,used,d = collect(field,actors,net,s,TRAIN[s])
        metrics = update(net,opt,d,TRAIN[s])
        if not metrics["gradient"]>0 or role=="late" and metrics["t1_7_draws"]!=0: raise ValueError("Wrong market gradient window")
        checks[role] = dict(parity=32,original=old["sha256"],sampled=used,greedy=cost,metrics=metrics,
                             paid=sum(bool(g["first_fee"]) for g in samples),discarded=True)
    store.freeze(dst,checks)


def train(mode):
    field,cat,_,_ = order.study.inputs()
    actors = {s:market.mid.actors(cat,s) for s in TRAIN}
    for s in TRAIN:
        if base.paused(): return
        engineering(field,cat,actors[s],s)
    if mode=="engineering" or (OUT/"locked.json").exists(): return
    nets = {}
    for i in range(1,END+1):
        for s in TRAIN:
            key = TRAIN[s]+128*i
            for role in ROLES:
                if base.paused(): return
                dst = index(s,role,i)
                if dst.exists(): continue
                if (s,role) not in nets: nets[s,role] = restore(cat,s,role,i-1)
                net,opt = nets[s,role]
                rows,cost,d = collect(field,actors[s],net,s,key)
                metrics = update(net,opt,d,key)
                del d
                tape = RUN/str(s)/role/f"update-{i:03}.json.gz"
                sha = c.gzip_write(tape,rows)
                path = tape.with_suffix("").with_suffix(".pt")
                store.durable(path,lambda fd:torch.save(dict(seed=s,role=role,i=i,next_key=key+128,
                    design=r.train.sha(OUT/"protocol.json"),learner=net.learner.state_dict(),opt=opt.state_dict()),fd))
                rank = Counter(g["placement"] for g in rows)
                store.freeze(dst,dict(seed=s,role=role,i=i,key=key,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),
                    trajectory=dict(path=str(tape),sha256=sha),cost=cost,ranks=rank,wallet_paid=sum(bool(g["first_fee"]) for g in rows),metrics=metrics))
                print(i,s,role,metrics["available"],metrics["first_draws"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}/{role}":mix.read(index(s,role,END))["checkpoint"] for s in TRAIN for role in ROLES})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","train"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        register()
        if mode!="register":
            with base.p.replay.recover.deferred_opponent_discover(),order.native_support(): train(mode)
