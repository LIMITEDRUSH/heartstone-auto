"""Compare locked critics with archived matched, paid-versus-buy native futures at the same decision."""
import argparse
from pathlib import Path

import train_native_iql37 as fit
import evaluate_early_investment_suffix37 as paired

order, data, mix, store, c, r, torch, np, L = fit.order, fit.dataset, fit.mix, fit.store, fit.c, fit.r, fit.torch, fit.np, fit.L
OUT = fit.OUT / "early-value-check"


def protocol():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),actors=r.train.sha(fit.OUT/"locked.json"),
        archived_design=r.train.sha(paired.OUT/"protocol.json"),archived_results=r.train.sha(paired.OUT/"results.json"),
        critics={s:{e:mix.read(fit.receipt(s,"critic",e))["checkpoint"] for e in (fit.WARM,fit.CRITIC)}
                 for s in data.SEEDS},
        question="At every eligible preassigned T2..5 tier-one actual pay vs buy root of the earlier evaluation, "
                 "compare min(twin Q) for both legal actions at the same observation. Primary logged future uses "
                 "the ordinary whole64 continuation, fixed before these data, shared across arms. Compare critic "
                 "after MC warm-up and after all implicit backups. Target is paired buy rank minus pay rank plus "
                 "2.1 times first-place indicator difference. Four times Q difference is on this utility scale. "
                 "Report signal range, share recommending pay, directional sorting and realized utility relative "
                 "to each constant action (and raw rank). Single noisy factual pair is not a true state value. "
                 "Different continuation from implicit improved policy, no fit, new future, held-source use or selection."))


def run():
    if (OUT/"results.json").exists():
        return
    field,cat,_,_ = order.study.inputs()
    keys = mix.read(paired.OUT/"lock.json")["conditional"]
    result = {}
    for seed in data.SEEDS:
        actor = order.restore(cat,seed,"whole",64)[0].actor.eval()
        models = {}
        for epoch in (fit.WARM,fit.CRITIC):
            m = fit.critic_model(seed,"cpu").eval()
            fit.restore(seed,"critic",epoch,m,None,"cpu")
            models[epoch] = m
        observed = []
        for key in keys:
            if fit.base.paused():
                return
            paths = [paired.OUT/"conditional"/str(seed)/"ordinary"/k/f"{key}.json.gz" for k in ("pay","buy")]
            pay,buy = (c.read_gz(p)["rows"] for p in paths)
            for left,right in zip(pay,buy,strict=True):
                paired.compare_prefix(left,right)
            env = order.study.engine.BatchEnv(32,seed=key,controlled=tuple(range(8)),
                    config=mix.dev.exam.fnd.store.old.full_rules(),threads=2)
            seats = mix.games.SourceSeats(env,field[0],key,field[1])
            live = np.ones(32,bool)
            cursor = np.zeros(32,int)
            predicted = {}
            for h,g in enumerate(pay):
                if c.orjson.loads(env.save(h))["game"]["seed"] != g["native_seed"]:
                    raise ValueError("Archive origin mismatch")
            for _ in range(4000):
                obs,own,moves = c.observation(env,seats,live)
                lanes = own//8
                act = np.array([pay[h]["actions"][cursor[h]] for h in lanes],int)
                if not obs["action_mask"][own,act].all():
                    raise ValueError("Replay action no longer legal")
                take = np.array([pay[h]["pivot"] is not None and pay[h]["pivot"]["index"] == cursor[h] for h in lanes],bool)
                ids = own[take]
                if len(ids):
                    f,card = fit.base.d.public(obs["features"][ids],obs["cards"][ids])
                    hero = obs["cards"][ids,L.C["hero"][0]:L.C["powers"][1]]
                    mask = obs["action_mask"][ids]
                    chosen = np.array([pay[h]["pivot"]["buy"] for h in lanes[take]])
                    if not (mask[:,L.A_UPGRADE].all() and mask[np.arange(len(ids)),chosen].all() and (f[:,11]>0).all()):
                        raise ValueError("Comparison absent from original menu")
                    st, ap = data.encode(actor,f,card,mask,hero,np.full(len(ids),L.A_UPGRADE))
                    st2, ab = data.encode(actor,f,card,mask,hero,chosen)
                    if not np.array_equal(st,st2):
                        raise ValueError("Action identity leaked into state")
                    st,ap,ab = (torch.from_numpy(v) for v in (st,ap,ab))
                    dqs = {}
                    with torch.no_grad():
                        for epoch,m in models.items():
                            dqs[str(epoch)] = (4*(torch.minimum(*m.q(st,ap))-torch.minimum(*m.q(st,ab)))).tolist()
                    for j,h in enumerate(lanes[take]):
                        predicted[h] = {e:v[j] for e,v in dqs.items()}
                moves[own] = act
                cursor[lanes] += 1
                stopped,info = c.step(env,live,moves,obs)
                for h in stopped:
                    g = pay[h]
                    if cursor[h]!=len(g["actions"]) or g["placement"]!=int(info["placement"][8*h]) or g["sources"]!=seats.exposures[h]:
                        raise ValueError("Indexed pay future did not reproduce")
                if not live.any():
                    break
            if live.any() or len(predicted)!=sum(g["pivot"] is not None for g in pay):
                raise ValueError("Incomplete frozen denominator")
            for h,q in predicted.items():
                a,b = pay[h],buy[h]
                observed.append(dict(key=key,native_seed=a["native_seed"],root_index=a["pivot"]["index"],
                    turn=a["pivot"]["turn"],fee=a["pivot"]["fee"],buy=a["pivot"]["buy"],pay_rank=a["placement"],
                    buy_rank=b["placement"],q_gain=q))
        store.freeze(OUT/f"{seed}-matched.json",observed)
        pr,br = (np.array([row[k] for row in observed]) for k in ("pay_rank","buy_rank"))
        utility = br-pr + 2.1*((pr==1).astype(int)-(br==1))
        rng = np.random.default_rng(seed+8017)
        samples = rng.integers(len(pr),size=(10000,len(pr)))
        def stat(y):
            return dict(estimate=float(y.mean()),ci95=np.quantile(y[samples].mean(1),[.025,.975]).tolist())
        summary = dict(assigned=32*len(keys), reached=len(pr), observed_utility=stat(utility),observed_rank=stat(br-pr))
        for epoch in models:
            v = np.array([z["q_gain"][str(epoch)] for z in observed])
            choose = v>0
            summary[str(epoch)] = dict(predicted_utility=stat(v),q10_median_q90=np.quantile(v,[.1,.5,.9]).tolist(),
                choose_paid=int(choose.sum()),delta_mse_vs_zero=stat(utility**2-(v-utility)**2),
                selected_raw_vs_buy=stat((br-pr)*choose),selected_raw_vs_pay=stat((pr-br)*~choose),
                selected_utility_vs_buy=stat(utility*choose),selected_utility_vs_pay=stat(-utility*~choose))
        result[str(seed)] = summary
    store.freeze(OUT/"results.json",result)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    protocol()
    if mode=="run":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),fit.base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
