"""Measure whether repeated, fully autonomous continuations improve post-investment policy gradients."""
import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import collect_midgame_stopping37 as mid
import check_menu_purchase_currency37 as cash

base, exam, fit, order, mix, store, c, r = mid.base, mid.exam, mid.fit, mid.order, mid.mix, mid.store, mid.c, mid.r
np, torch, L = mid.np, mid.torch, mid.L
OUT = mid.OUT.parent / "postpayment-sibling-credit-v1"
RUN = mid.RUN.parent / OUT.name
SEEDS = (19001, 29003)
KEYS = tuple(1379735037 + 64*i for i in range(16))


def register():
    store.freeze(OUT / "protocol.json", dict(
        code=r.train.sha(Path(__file__)), summary_code=r.train.sha(Path(__file__).with_name("report_postpayment_credit37.py")),
        horizon=r.train.sha(mid.OUT.parent/"postpaid-target-policy-v1/horizon/results.json"),
        earlier_root_baseline=r.train.sha(mid.OUT.parent/"matched-return-ppo-v1/screen.json"),
        actors=mix.read(fit.OUT/"locked.json"), clones={s:mix.read(fit.offline.receipt(s,"bc",fit.offline.ACTOR))["checkpoint"] for s in SEEDS},
        rules=order.study.repair.NEW, source_bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        keys=KEYS, seeds=SEEDS, continuations=4,
        question="Earlier matched-return training coupled two entire sampled games and discarded the public value baseline. "
                 "Here identical natural greedy choices through each actor's first elective gold payment fix exactly where "
                 "control changes. Test whether IN ADDITION TO the public value function a leave-one-out estimate of the opening's "
                 "value residual yields more precise gradients for the entire remaining native recruit policy. All later action "
                 "families, timings and targets come from the original full-legal stochastic actor, including later investment. "
                 "No labels or forced fees. A positive test qualifies an optimizer experiment only.",
        collection="512 new ordinary training-bank openings per seed, shared across seeds. Per opening run one incumbent greedy "
                   "reference plus four full games with identical observed prefix through the first elective positive-price upgrade. "
                   "Verify native own gold_spent_total increased by the posted fee; a discrepancy stops with an error. Four independent "
                   "categorical action streams after payment, common underlying native opening/source draws, which need not generate "
                   "identical battles after decisions diverge. Include unsupported and unpaid openings as zero policy contributions. "
                   "Zero-action/unaltered games and losses remain. No future or rival state in the actor. Report every physical step.",
        estimate="Terminal U=(4.5-rank+2.1*first)/4. S=sum_t(e_action - pi_t), H=sum_t V_t*(e_action-pi_t) "
                 "on elective suffix decisions. Standard MC actor gradient G_i=U_i*S_i-H_i. Alternative G'_i=G_i-"
                 "S_i*mean_{j!=i}(U_j-V_first_j), with all four replicated values and independent policy noise. "
                 "This correction is independent of i's next action given its public history and fixed opening/random environment. "
                 "Compare trace of between-opening covariance of average G' vs average G on the same four rollouts. "
                 "Also compare 4*trace(mean G') to pooled single-rollout trace(G) for the cost of four complete executions. "
                 "Report both 245 individual logit biases and the 16 family-bias score sums; not all model parameters. "
                 "5000 normal-opening bootstrap draws, keep four siblings together, two-sided 95% intervals descriptive.",
        gate="Each seed >=48 independently paid roots, >=24 paid roots with discordant ranks, >=4 distinct paid roots with a sampled "
             "first. For both seeds and both gradient projections, ratio vs four-rollout standard <=0.90 with upper 95% <1; "
             "cost ratio vs independent single-rollout estimate <1 in each. No repeated analysis at interim or changes to the gate. "
             "If not feasible do not start this grouped post-payment optimizer. No promotion, validation or sealed sources."))


class Suffix(exam.MenuPolicy):
    def __init__(self, actor, head, seed, key, copy, prefix, origins):
        super().__init__(actor, head)
        self.copy = copy
        self.reference = prefix
        self.origins = origins
        self.rngs = [np.random.default_rng([144991,seed,key,copy+1,h]) for h in range(32)]
        self.at = np.zeros(32, dtype=int)
        self.fees = [None]*32
        self.prefix = [{} for _ in range(32)]
        self.scores = np.zeros((32,L.N_ACTIONS), dtype=np.float64)
        self.weighted = np.zeros_like(self.scores)
        self.initial_value = [None]*32
        self.counts = np.zeros(32,dtype=int)
        self.aligned = np.zeros(32,dtype=int)

    def bind(self, orig, env, seats, live):
        obs,self.own,moves = super().bind(orig,env,seats,live)
        return obs,self.own,moves

    def forward(self, f, ids, mask, hero):
        scores = super().forward(f,ids,mask,hero)
        lp = scores.log_softmax(1)
        actions = lp.argmax(1).numpy().copy()
        suffix = [j for j,slot in enumerate(self.slots) if self.copy >= 0 and self.fees[slot//8] is not None]
        if suffix:
            values = (self.clone.value(f[suffix]).softmax(1)@base.UTILITY).numpy()
            for j,v in zip(suffix, values, strict=True):
                h = self.slots[j]//8
                a = int((lp[j].numpy()+self.rngs[h].gumbel(size=L.N_ACTIONS)).argmax())
                grad = -lp[j].double().exp().numpy()
                grad[a] += 1.
                if not mask[j,a] or abs(grad.sum())>2e-6:
                    raise ValueError("Invalid categorical sample or score")
                actions[j] = a
                self.scores[h] += grad
                self.weighted[h] += float(v)*grad
                self.counts[h] += 1
                if self.initial_value[h] is None:
                    self.initial_value[h] = float(v)
        for j,slot in enumerate(self.slots):
            h = slot//8
            if self.fees[h] is not None:
                continue
            at = int(self.at[h])
            sig = fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
            if self.reference is None:
                self.prefix[h][at] = sig,int(actions[j])
            else:
                old,a = self.reference[h][at]
                if old != sig or not mask[j,a] or float(scores[j].max()-scores[j,a])>1e-4:
                    raise ValueError("Mismatched public greedy prefix")
                self.aligned[h] += actions[j]!=a
                actions[j] = a
        self.proposed = actions.copy()
        # base.play's evaluation path submits the supplied argmax. The probabilities for score gradients
        # above are those of the unmodified behavior distribution, before materializing the sampled action.
        return torch.zeros_like(scores).scatter_(1,torch.from_numpy(actions[:,None]),1.)

    def advance(self, orig, env, live, moves, obs):
        if self.slots and not np.array_equal(moves[self.slots],self.proposed):
            raise ValueError("Analyzed action did not execute")
        charged = []
        for slot in self.own:
            h = slot//8
            fee = round(10*float(obs["features"][slot,11]))
            if self.fees[h] is None and moves[slot]==L.A_UPGRADE and fee>0 and obs["action_mask"][slot].sum()>1:
                charged.append((h,cash.wallet(env,h,self.origins[h])))
                self.fees[h] = dict(at=int(self.at[h]), turn=round(20*float(obs["features"][slot,0])), fee=fee)
        self.at[self.own//8] += 1
        done,info = super().advance(orig,env,live,moves,obs)
        for h,before in charged:
            after = cash.wallet(env,h,self.origins[h])
            if before is None or after is None or after-before != self.fees[h]["fee"]:
                raise ValueError(f"Unverified first gold payment in lane {h}")
            self.fees[h]["gold_debited"] = after-before
        return done,info


def block(field,actors,s,i,key,fixture=None):
    dst=OUT/str(s)/("engineering.json" if fixture else f"block-{i:03}.json")
    if dst.exists(): return
    prefix = None
    origins = {}
    runs,costs = [],[]
    for copy in range(-1,4):
        ctl = Suffix(*actors,s,key,copy,prefix,origins)
        def observe(orig,env,seats,live):
            if not origins:
                origins.update({h:c.orjson.loads(env.save(h))["game"]["seed"] for h in range(32)})
            return ctl.bind(orig,env,seats,live)
        with ExitStack() as stack:
            stack.enter_context(patch.object(c,"observation",partial(observe,c.observation)))
            stack.enter_context(patch.object(c,"step",partial(ctl.advance,c.step)))
            rows,cost,_=base.play(order.study.engine,field,ctl,key,32,False,s)
        if copy==-1: prefix=ctl.prefix
        for h,row in enumerate(rows):
            event=ctl.fees[h]
            if row["native_seed"]!=origins[h]:
                raise ValueError("Original normal opening changed")
            if copy>=0:
                reference=runs[0][h]
                end=event["at"]+1 if event else len(reference["actions"])
                if (event!=reference["first_fee"] or row["actions"][:end]!=reference["actions"][:end] or
                    (not event and (row["placement"],row["actions"])!=(reference["placement"],reference["actions"]))):
                    raise ValueError("Unmatched terminal or actions before own natural payment")
            row.update(first_fee=event,accepted_suffix_decisions=int(ctl.counts[h]),v0=ctl.initial_value[h],
                       prefix_alignments=int(ctl.aligned[h]))
            if copy>=0: row.update(score=ctl.scores[h].tolist(),v_score=ctl.weighted[h].tolist())
        runs.append(rows)
        costs.append(cost)
    for group in zip(*runs,strict=True):
        sources={}
        for row in group:
            for t,seat,source in row["sources"]:
                if sources.setdefault((t,seat),source)!=source: raise ValueError("Opponent source schedule changed")
    if fixture:
        ref=mix.read(fixture)
        path=Path(ref["path"])
        fit.offline.checked(path,ref["sha256"])
        old=c.read_gz(path)["rows"]
        if len(old)!=32 or any(any(x[k]!=y[k] for k in ("actions","native_seed","sources","placement","upgrades"))
                                  for x,y in zip(old,runs[0],strict=True)):
            raise ValueError("Greedy reference failed to reproduce the existing fixture")
    path=RUN/str(s)/dst.with_suffix(".json.gz").name
    sha=c.gzip_write(path,dict(reference=runs[0],copies=runs[1:]))
    store.freeze(dst,dict(i=i,key=key,seed=s,design=r.train.sha(OUT/"protocol.json"),path=str(path),sha256=sha,cost=costs))
    print(s,i,"complete",flush=True)


def main(mode):
    register()
    if mode=="register": return
    from report_postpayment_credit37 import report
    field,cat,_,_=order.study.inputs()
    actors={s:mid.actors(cat,s) for s in SEEDS}
    for s in SEEDS:
        if base.paused(): return
        key=mid.prior.KEYS[0]
        fixture=mid.prior.OUT/"exact-inference"/str(s)/"natural"/f"{key}.json"
        block(field,actors[s],s,0,key,fixture)
    for i,key in enumerate(KEYS,1):
        for s in SEEDS:
            if base.paused(): return
            block(field,actors[s],s,i,key)
    report()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","run"))
    mode=parser.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
        main(mode)
