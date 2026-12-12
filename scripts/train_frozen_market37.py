"""Learn to resume a recruit after real consecutive Freeze actions using paired native returns."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import check_normal_market_operator37 as market

torch, np, L, mix = market.torch, market.np, market.L, market.mix
store, base, c, sha = market.store, market.base, market.c, market.r.train.sha
OUT, RUN = market.OUT.parent/"repeated-freeze-market-v1", market.RUN.parent/"repeated-freeze-market-v1"
TRAIN = {19001:1959735037, 29003:1969735037}
DEV = tuple(1979735037+64*i for i in range(64))
END = 512
MARKET = torch.tensor(market.MARKET)
NAMES = ("turn","gold","tier","fee","can_pay","frozen","had_paid","actions_this_recruit","health","armor",
         "board_count","hand_count","shop_count","log_board_body","can_buy","can_play",
         "resume_end","resume_refresh","resume_buy","resume_sell","resume_play_or_magnetize","resume_activate")


def register():
    store.freeze(OUT/"protocol.json",dict(driver="901a679b9e27ce1c5d386747da9b7ac229b5d934e26cd0a599698c4852f6a883",assessment=sha(Path(__file__).with_name("evaluate_frozen_market37.py")),
        warm=sha(market.OUT/"transfer/protocol.json"),routed=sha(market.OUT.parent/"routed-market-ppo-v1/development/results.json"),
        native=market.order.study.repair.NEW,bank=sha(c.direct.pilot.DATA/"banks/train.json"),
        former_undo=sha(market.OUT.parent/"undo-diagnostic-v1/completed.json"),train=TRAIN,updates=END,dev=DEV,features=NAMES,
        evidence="On the already completed 1024 normal warm openings per seed, using action counts only, consecutive Freeze->Freeze pairs numbered 64756/12198. At least one three-Freeze run in a completed turn >=5 occurred on 1007/397 openings. The qualified trader cannot act when the investor proposes Freeze. Additional PPO restricted to already routed trades showed equal improvement of zero. An older -4 immediate-undo penalty on a different actor also penalized movement without learning the terminal value. This study retains early and isolated freezes, contains no general penalty, and gives a terminal-trained continuation choice at actual repeated freeze proposals.",
        deployment="T4..14 when END is legal, no option prompt is active, the last two actual learner actions in this recruit were Freeze, and the complete warm policy again freely proposes Freeze. At the first such offer per recruit choose KEEP (current operator for the full recruit), MARKET (on this and later third-freeze proposals in this recruit use the mature trader's highest legal ordinary market action), or END (close immediately at the current native frozen flag). Other actions including further buys, hero power, upgrades, first and second freezes on new offers, and the next recruit are unrestricted. If market proposes END, make it the single close alternative to KEEP. Real accepted actions, including forced singletons, reset the streak correctly. No remaining native quota is invented: actions_this_recruit is observed own history. Unlimited legal native filter, no removal or relabelling of normal Freeze. Feature and treatment selection never use source, hidden state, native RNG, rank or another rollout. In the fixed END arm the action remains a native legal END even if it coincides with MARKET.",
        training="Independent seed-specific 22->32 tanh->3 public heads. Zero final readout; independent hidden initialization. Each of 512 updates uses 32 new complete ordinary openings with two independently sampled siblings each. One categorical choice per eligible recruit, play to actual terminal. Original utility (4.5-rank+2.1*first)/4. Pair sibling returns only across the same opening; subtract other trajectory as action-independent baseline. Use both complete score sums divided by 64, not a per-decision product of unrelated actions. Entropy coefficient .002, AdamW lr .003 weight decay .0001, clip norm 1. Endpoints fixed. Prove warm parity, accepted streak, source identity, nonzero training gradient and genuine real alternatives before running. Abort for inadequate coverage if <=4 eligible origins or zero distinct non-END market alternatives in either seed's 64 earlier engineering openings. No outcome-dependent replacement or additional budget on failure.",
        screen="After both weight hashes lock: 2048 new normal common openings/seed/mode. Compare learned vs warm, fixed MARKET and fixed END. All six seed-specific mean rank gains >0, and equal gains >=.08 vs warm, >=.03 vs MARKET and END with positive 98.33% paired opening lower bounds. Each seed >=32 openings with an exercised non-KEEP and >=16 KEEP, >=32 genuinely paid via wallet and >=16 timely same higher-tier EIDs fielded; no fewer firsts, top4/eighth point guards 2pp vs warm. Report all four absolute rank counts, each action branch, time-to-decision and true native moves. Passing only opens further 40-source and timing development; never promotes on less freeze or fewer engine steps."))


class Head(torch.nn.Sequential):
    def __init__(self,seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+33761)
            super().__init__(torch.nn.Linear(len(NAMES),32),torch.nn.Tanh(),torch.nn.Linear(32,3))
        torch.nn.init.zeros_(self[-1].weight)
        torch.nn.init.zeros_(self[-1].bias)


WarmPolicy = market.MarketPolicy


class Policy(WarmPolicy):
    def __init__(self,*args,mode,net,draw,**kwargs):
        super().__init__(*args,**kwargs)
        self.mode, self.net = mode, net
        seed, key = args[3:5]
        self.stream = [np.random.default_rng([337201,seed,key,draw,h]) for h in range(32)]
        self.last_turn = np.full(32,-1)
        self.streak = np.zeros(32,int)
        self.steps = np.zeros(32,int)
        self.chosen = {}
        self.events = [[] for _ in range(32)]
        self.rewrites = [[] for _ in range(32)]

    def features(self,f,mask,j,h,alt):
        board = f[j,slice(*L.F["board"])].reshape(-1,L.MINION_F)
        hand = f[j,slice(*L.F["hand"])].reshape(-1,L.ITEM_F)
        shop = f[j,slice(*L.F["shop"])].reshape(-1,L.ITEM_F)
        return [float(f[j,0]),float(f[j,7]),float(f[j,10]),float(f[j,11]),float(mask[j,L.A_UPGRADE]),
                float(f[j,15]),float(self.fees[h] is not None),float(self.steps[h]/50.),float(f[j,5]),float(f[j,6]),
                float(board[:,0].sum()/7),float(hand[:,0].sum()/10),float(shop[:,0].sum()/7),
                float(np.log1p(float(10*board[:,1:3].sum()))/6.),float(mask[j,L.A_BUY:L.A_SELL].any()),
                float(mask[j,L.A_PLAY:L.A_MOVE].any()),float(alt==L.A_END),float(alt==L.A_REFRESH),
                float(L.A_BUY<=alt<L.A_SELL),float(L.A_SELL<=alt<L.A_ACTIVATE),
                float(L.A_PLAY<=alt<L.A_MOVE),float(L.A_ACTIVATE<=alt<L.A_CHOOSE)]

    def choose(self,x,distinct,h):
        if self.mode in ("warm","market","end"):
            return {"warm":0,"market":1,"end":2 if distinct else 1}[self.mode],None
        valid = torch.tensor([True,True,distinct])
        lp = self.net(torch.tensor(x,dtype=torch.float32)).masked_fill(~valid,-torch.inf).log_softmax(0)
        scores = lp.numpy()
        if self.mode=="sample":
            scores = scores+self.stream[h].gumbel(size=3)
        decision = int(scores.argmax())
        return decision,float(lp[decision])

    def forward(self,f,ids,mask,hero):
        out = super().forward(f,ids,mask,hero)
        lanes = np.asarray(self.slots)//8
        turns = (f[:,0]*20).round().int().numpy()
        ix = np.flatnonzero((self.proposed==L.A_FREEZE)&(self.last_turn[lanes]==turns)&(self.streak[lanes]>=2)&
                            (turns>=4)&(turns<=14)&mask[:,L.A_END].numpy()&~mask[:,L.A_CHOOSE:L.A_PLAY].any(1).numpy())
        ix = [j for j in ix if self.chosen.get((lanes[j],turns[j]))!=0]
        if not ix:
            return out
        scores = self.trader(f,ids,mask,hero).log_softmax(1)
        for j in ix:
            h,t = int(lanes[j]),int(turns[j])
            alt = int(MARKET[scores[j,MARKET].masked_fill(~mask[j,MARKET],-torch.inf).argmax()])
            if (h,t) not in self.chosen:
                x = self.features(f,mask,j,h,alt)
                choice,lp = self.choose(x,alt!=L.A_END,h)
                self.chosen[h,t] = choice
                self.events[h].append(dict(at=int(self.at[h]),turn=t,x=x,alternative=alt,choice=choice,lp=lp))
            choice = self.chosen[h,t]
            if choice:
                action = L.A_END if choice==2 or self.mode=="end" else alt
                if not mask[j,action]: raise ValueError("Illegal freeze recovery")
                self.rewrites[h].append([int(self.at[h]),t,action])
                self.proposed[j] = action
                out[j].zero_()
                out[j,action] = 1.
        return out

    def advance(self,orig,env,live,moves,obs):
        lanes = self.own//8
        turn = np.rint(obs["features"][self.own,0]*20).astype(int)
        new = self.last_turn[lanes]!=turn
        self.steps[lanes] = np.where(new,0,self.steps[lanes])+1
        self.streak[lanes] = np.where(moves[self.own]==L.A_FREEZE,np.where(new,0,self.streak[lanes])+1,0)
        self.last_turn[lanes] = turn
        return super().advance(orig,env,live,moves,obs)


def play(field,cat,actors,donor,head,s,key,mode,draw=0):
    created = []
    def make(*args,**kwargs):
        ctl = Policy(*args,**kwargs,mode=mode,net=head,draw=draw)
        created.append(ctl)
        return ctl
    with patch.object(market,"MarketPolicy",make):
        rows,cost = market.play(field,cat,actors,donor,"early1536",s,key)
    ctl, = created
    for h,g in enumerate(rows):
        events = ctl.events[h]
        if len({e["turn"] for e in events})!=len(events): raise ValueError("Multiple licenses for one recruit")
        for e in events:
            at = e["at"]
            if g["actions"][at-2:at]!=[L.A_FREEZE,L.A_FREEZE] or (e["choice"]==0 and g["actions"][at]!=L.A_FREEZE):
                raise ValueError("Wrong recorded action prefix at freeze trigger")
        for at,t,a in ctl.rewrites[h]:
            if g["actions"][at-2:at+1]!=[L.A_FREEZE,L.A_FREEZE,a] or a==L.A_FREEZE:
                raise ValueError("Recovery is not an executed legal alternative")
        g.update(freeze_events=events,freeze_changes=ctl.rewrites[h])
    return rows,cost


def optimize(net,opt,siblings):
    base.source_parity({str(i):[v] for i,v in enumerate(siblings)})
    ids = [[g["native_seed"] for g in arm] for arm in siblings]
    if ids[0]!=ids[1] or len(set(ids[0]))!=32: raise ValueError("Unmatched freeze siblings")
    xs, legal, choices, lp, adv = [],[],[],[],[]
    for side,games in enumerate(siblings):
        for h,g in enumerate(games):
            diff = base.UTILITY[g["placement"]-1]-base.UTILITY[siblings[1-side][h]["placement"]-1]
            for e in g["freeze_events"]:
                xs.append(e["x"]); legal.append([True,True,e["alternative"]!=L.A_END])
                choices.append(e["choice"]); lp.append(e["lp"]); adv.append(diff)
    if not xs: return dict(events=0,gradient=None)
    mask = torch.tensor(legal)
    logp = net(torch.tensor(xs,dtype=torch.float32)).masked_fill(~mask,-torch.inf).log_softmax(1)
    picked = logp.gather(1,torch.tensor(choices)[:,None]).squeeze(1)
    error = float((picked.detach()-torch.tensor(lp)).abs().max())
    if error>.001: raise ValueError("Action score changed before gradient")
    entropy = -(logp.exp()*logp.masked_fill(~mask,0)).sum()
    loss = -(picked@torch.stack(adv)+.002*entropy)/64
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    if not torch.isfinite(grad): raise ValueError("Nonfinite recovery gradient")
    opt.step()
    return dict(events=len(xs),choices=Counter(choices),distinct_end=int(mask[:,2].sum()),preupdate_error=error,
                nonzero_utility=sum(float(a)!=0 for a in adv),gradient=float(grad))


def index(s,i): return OUT/str(s)/f"update-{i:03}.json"


def restore(s,i):
    net = Head(s).eval()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    if i:
        ref = mix.read(index(s,i))["checkpoint"]
        path = Path(ref["path"])
        market.fit.offline.checked(path,ref["sha256"])
        state = torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["i"],state["next_key"],state["design"])!=(s,i,TRAIN[s]+128*(i+1),sha(OUT/"protocol.json")):
            raise ValueError("Wrong freeze learner recovery")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    return net,opt


def engineering(field,cat,actors,donor,s):
    dst = OUT/str(s)/"engineering.json"
    if dst.exists(): return mix.read(dst)
    head,opt = restore(s,0)
    count = Counter()
    for i,key in enumerate(market.KEYS[:2]):
        old = mix.read(market.OUT/str(s)/f"block-{i:03}.json")
        expected = market.archive(Path(old["path"]),old["sha256"])["early1536"]
        rows,_ = play(field,cat,actors,donor,head,s,key,"warm")
        for a,b in zip(rows,expected,strict=True):
            if any(a[k]!=b[k] for k in ("native_seed","actions","sources","first_fee","acquisitions","placement")):
                raise ValueError("Freeze recorder altered ordinary trajectories")
            count["matched"]+=1
            count["origins"]+=bool(a["freeze_events"])
            count["market_nonend_origins"]+=any(e["alternative"]!=L.A_END for e in a["freeze_events"])
    runs = [play(field,cat,actors,donor,head,s,TRAIN[s],"sample",j)[0] for j in range(2)]
    metrics = optimize(head,opt,runs)
    result = dict(parity=count,discarded_step=metrics,qualifies=count["origins"]>4 and count["market_nonend_origins"]>0 and
                  (metrics.get("gradient") or 0)>0)
    store.freeze(dst,result)
    return result


def run(mode):
    field,cat,_,_ = market.order.study.inputs()
    actors = {s:market.mid.actors(cat,s) for s in TRAIN}
    donors = {s:market.order.study.restore(cat,"ordinary",s,1536)[0].eval() for s in TRAIN}
    for s in TRAIN:
        if base.paused(): return
        if not engineering(field,cat,actors[s],donors[s],s)["qualifies"]:
            store.freeze(OUT/"insufficient.json",dict(seed=s,fixture=sha(OUT/str(s)/"engineering.json")))
            return
    if mode=="engineering" or (OUT/"locked.json").exists(): return
    nets = {}
    for i in range(1,END+1):
        for s in TRAIN:
            if base.paused(): return
            dst = index(s,i)
            if dst.exists(): continue
            if s not in nets: nets[s] = restore(s,i-1)
            head,opt = nets[s]
            key = TRAIN[s]+128*i
            pair = [play(field,cat,actors[s],donors[s],head,s,key,"sample",d) for d in range(2)]
            rows = [arm[0] for arm in pair]
            metrics = optimize(head,opt,rows)
            path = RUN/str(s)/f"update-{i:03}.json.gz"
            tape = c.gzip_write(path,rows)
            weight = path.with_suffix("").with_suffix(".pt")
            store.durable(weight,lambda fd:torch.save(dict(model=head.state_dict(),optimizer=opt.state_dict(),
                i=i,s=s,next_key=key+128,design=sha(OUT/"protocol.json")),fd))
            store.freeze(dst,dict(s=s,i=i,key=key,cost=[z[1] for z in pair],metrics=metrics,
                ranks=Counter(g["placement"] for arm in rows for g in arm),trace=dict(path=str(path),sha256=tape),
                checkpoint=dict(path=str(weight),sha256=sha(weight))))
            print(i,s,metrics,flush=True)
    store.freeze(OUT/"locked.json",{s:mix.read(index(s,END))["checkpoint"] for s in TRAIN})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","train"))
    mode = parser.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),market.order.native_support(),base.p.replay.recover.deferred_opponent_discover():
        register()
        store.freeze(OUT/"execution.json",dict(original=mix.read(OUT/"protocol.json")["driver"],coded=sha(Path(__file__)),
            reason="First 19001 training pair reached terminal and the in-memory update completed, but orjson rejected two NumPy float64 public features while writing the trajectory. No trajectory, optimizer checkpoint or update receipt was committed. Convert those same double values losslessly to Python float before native trace serialization; replay the same indexed pair from the original weights. First failed dispatch included 64 terminal traces and one discarded optimizer step. Endpoints, gates, source and decision rules retain their original values."))
        if mode!="register": run(mode)
