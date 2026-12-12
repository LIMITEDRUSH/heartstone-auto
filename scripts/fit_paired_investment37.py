"""Learn a conditional rank difference from actual paired upgrade and refresh continuations."""
import argparse
import json
from pathlib import Path

import train_stratified_recruit37 as study


core, c, L, np, r, mix, store = study.core, study.c, study.L, study.np, study.r, study.mix, study.store
OUT = study.OUT.parent / "paired-investment-returns-v1"
N_FIT, END = 64, 128
FEATURES = ("turn", "fee", "gold", "tier", "cash_after_fee", "life", "armor", "live_seats",
            "board_size", "board_body", "largest_body", "hand_size", "minions_in_hand", "hand_body",
            "shop_minions", "cash_buy_minions", "affordable_after_fee", "best_buy_body", "best_buy_tier",
            "shop_spells", "pay_log_probability", "redraw_log_probability", "prior_paid", "prior_refreshes")
INTERACTIONS = (("cash_after_fee","board_body"), ("cash_after_fee","cash_buy_minions"),
                ("fee","tier"), ("turn","tier"), ("tier","board_body"), ("life","board_body"),
                ("turn","life"), ("cash_after_fee","best_buy_tier"), ("turn","best_buy_body"),
                ("hand_size","board_size"), ("board_size","best_buy_body"), ("fee","prior_paid"),
                ("fee","pay_log_probability"), ("fee","redraw_log_probability"))


def freeze_protocol():
    store.freeze(OUT / "protocol.json", dict(driver=r.train.sha(Path(__file__)), training=r.train.sha(study.OUT/"protocol.json"),
        disclosure="The first 32 update aggregates were previously inspected; all of them belong only to fitting. "
                   "No held conditional outcome comparisons were used to select features or the estimator.",
        fit_updates=[1, N_FIT], hold_updates=[N_FIT+1, END], seeds=list(study.KEYS),
        features=FEATURES, interactions=INTERACTIONS, ridge=32,
        question="Do directly paired continuation returns distinguish investments from redraws using the actual "
                 "predecision board, shop, funds, action history and scores? Previously the PPO integrated each "
                 "terminal with its own score-function gradient; here supervise a separate conditional mean rank "
                 "difference and evaluate its choices directly on later paired returns. The two actions share a "
                 "new future before stochastic continuations by the same current operator; later payment is allowed.",
        method="All originally eligible first forks; one observed rank difference (redraw minus pay) per root. "
               "Re-enact only the recorded opening prefix and verify whole public float/card/filter hashes and all "
               "opponent source draws at the decision. No state or action after the fork is a feature. Per seed "
               "fit one ridge on the first 64 updates, standardized train-only columns (minimum scale .10, "
               "clipped to +/-6); declared pair products of those columns. Intercept unpenalized. No label tuning.",
        hold="Lock both fits before evaluating updates 65..128. Compare the higher predicted choice (tie redraw) "
             "to always paying, always refreshing, and the live policy's higher probability among those two. "
             "Conditional improvement qualification requires every contrast positive in each seed, average gain "
             "over policy >=.05 and lower descriptive 95% grouped interval >0 for equal-seed gain over policy. "
             "Resample whole update batches within seed, conditional on this learning trajectory. Report rank, "
             "first/top4/eighth, eligible and all assigned roots. A pass licenses a new normal deployment trial "
             "only; this reads evolving stochastic operators and comparison is restricted to the first eligible "
             "pair. It does not replace other legal actions, label upgrades optimal, or admit to final testing."))


def features(f, mask, root):
    board = f[slice(*L.F["board"])].reshape(L.N_BOARD, L.MINION_F)
    hand = f[slice(*L.F["hand"])].reshape(L.N_HAND, L.ITEM_F)
    shop = f[slice(*L.F["shop"])].reshape(L.N_SHOP, L.ITEM_F)
    fee, gold = round(10*float(f[11])), round(10*float(f[7]))
    mins = shop[:, 1] > 0
    cost = np.rint(5*shop[:, 2])
    can = mask[L.A_BUY:L.A_SELL] & mins & (cost > 0) & (cost <= gold)
    body = np.maximum(0., board[:, 1:3]).sum(1)*10
    buy_body = np.maximum(0., shop[:, 10:12]).sum(1)*10
    # ITEM_F stores the printed minion tier inside its MINION_F suffix.
    tier_col = L.ITEM_F - L.MINION_F + 4
    pu, pr = root["probs"]
    return [round(20*float(f[0])), fee, gold, round(6*float(f[10])), gold-fee, 40*float(f[5]), 20*float(f[6]),
            round(8*float(f[3])), float(board[:, 0].sum()), np.log1p(body.sum()), np.log1p(body.max()),
            float(hand[:, 0].sum()), float(hand[:, 1].sum()), np.log1p(np.maximum(0.,10*hand[hand[:,1]>0, 10:12]).sum()),
            int(mins.sum()), int(can.sum()), int((can & (cost <= gold-fee)).sum()), np.log1p(buy_body[can].max(initial=0)),
            round(6*float(shop[can, tier_col].max(initial=0))), int(((shop[:, 0] > 0) & ~mins).sum()),
            np.log(pu), np.log(pr), sum(x[2] > 0 for x in root["paid"]), root["actions"].count(L.A_REFRESH)]


def collect(engine, field, seed, i):
    target = OUT / str(seed) / f"prefix-{i:03}.json.gz"
    if target.exists():
        return
    path = study.OUT / str(seed) / "stratified" / f"update-{i:03}.json"
    rec = mix.read(path)
    tape = path.with_suffix(".json.gz")
    r.train.old.expect_sha(tape, rec["tape"])
    panel = c.read_gz(tape)
    roots = {a["lane"]: a for a in panel["rows"] if a["group"] < 0}
    children = {(a["lane"], a["group"]): a for a in panel["rows"] if a["group"] >= 0}
    n, key = rec["origins"], rec["key"]
    if set(roots) != set(range(n)) or len(children) != 3*rec["forks"]:
        raise ValueError("Incomplete recorded root set")
    env = study.paths.new_env(engine, n, key)
    seats = mix.games.SourceSeats(env, field[0], key, field[1])
    filt = c.action_filter(core.p.filter_spec(), env.n_slots)
    live = np.asarray([bool(roots[j].get("split")) for j in range(n)])
    cursor = np.zeros(n, int)
    cases = []
    for j in range(n):
        if c.orjson.loads(env.save(j))["game"]["seed"] != roots[j]["native"]:
            raise ValueError("Different origin")
    for _ in range(4000):
        if not live.any():
            break
        obs, own, moves = c.observation(env, seats, live)
        if len(own):
            masks = filt.apply(obs["features"][own], obs["action_mask"][own], own)
            slots, actions = [], []
            for m, slot in enumerate(own):
                j = int(slot)//8
                root = roots[j]
                if cursor[j] == len(root["actions"]):
                    f, ids, mask = obs["features"][slot], obs["cards"][slot], masks[m]
                    if (root["public"] != [c.array_sha(v) for v in (f, ids, mask)]
                            or root["sources"] != seats.exposures[j] or not (mask[L.A_UPGRADE] and mask[L.A_REFRESH])):
                        raise ValueError("Different predecision observation, filter or opponent draws")
                    u, red = children[j, 0], children[j, 1]
                    if u["pivot_action"] != L.A_UPGRADE or red["pivot_action"] != L.A_REFRESH:
                        raise ValueError("Misassigned continuation")
                    x = [float(v) for v in features(f, mask, root)]
                    if len(x) != len(FEATURES) or not np.isfinite(x).all():
                        raise ValueError("Invalid predecision features")
                    cases.append(dict(lane=j, native=root["native"], x=x, u=u["rank"], r=red["rank"]))
                    live[j] = False
                    continue
                a = root["actions"][cursor[j]]
                if not masks[m, a]:
                    raise ValueError("Invalid opening prefix action")
                slots.append(slot); actions.append(a); cursor[j] += 1
            if slots:
                moves[slots] = actions
                filt.record(np.asarray(slots), np.asarray(actions))
        if live.any() and len(c.step(env, live, moves, obs)[0]):
            raise ValueError("Unexpected terminal before known eligible fork")
    if live.any() or len(cases) != rec["forks"]:
        raise ValueError("Incomplete prefix reconstruction")
    c.gzip_write(target, dict(seed=seed, i=i, n=n, source_tape=rec["tape"], cases=sorted(cases, key=lambda v:v["lane"])))


def dataset(seed, indices):
    rows, groups = [], []
    for i in indices:
        panel = c.read_gz(OUT / str(seed) / f"prefix-{i:03}.json.gz")
        rows.extend(panel["cases"])
        groups.extend([i]*len(panel["cases"]))
    if len({v["native"] for v in rows}) != len(rows):
        raise ValueError("Repeated original root")
    return (np.asarray([a["x"] for a in rows]), np.asarray([a["u"] for a in rows]),
            np.asarray([a["r"] for a in rows]), np.asarray(groups))


def design(x, mean, sd):
    z = np.clip((x-mean)/sd, -6, 6)
    return np.column_stack([np.ones(len(x)), z, *[z[:, FEATURES.index(a)]*z[:, FEATURES.index(b)] for a,b in INTERACTIONS]])


def fit(seed):
    x, u, red, _ = dataset(seed, range(1, N_FIT+1))
    mean, sd = x.mean(0), np.maximum(x.std(0), .1)
    z = design(x, mean, sd)
    penalty = np.eye(z.shape[1])*32
    penalty[0,0] = 0
    weights = np.linalg.solve(z.T@z + penalty, z.T@(red-u))
    return dict(n=len(x), mean=mean.tolist(), sd=sd.tolist(), weights=weights.tolist(), mean_difference=float((red-u).mean()))


def evaluate(models):
    seeds, samples = {}, []
    for seed in study.KEYS:
        x, u, red, groups = dataset(seed, range(N_FIT+1, END+1))
        model = models[str(seed)]
        pred = design(x, model["mean"], model["sd"])@model["weights"]
        behavior = x[:, FEATURES.index("pay_log_probability")] > x[:, FEATURES.index("redraw_log_probability")]
        selected = np.where(pred > 0,u,red)
        controls = dict(pay=u, redraw=red, policy=np.where(behavior,u,red))
        levels = np.arange(N_FIT+1, END+1)
        if set(groups) != set(levels):
            raise ValueError("Missing held update groups")
        rng = np.random.default_rng([seed, 17821])
        ix = rng.integers(0, len(levels), (6000,len(levels)))
        counts = np.bincount(groups-N_FIT-1, minlength=len(levels))
        den = counts[ix].sum(1)
        def absolute(y):
            return dict(rank=float(y.mean()), first=int((y==1).sum()), top4=int((y<=4).sum()), eighth=int((y==8).sum()))
        paired = {}
        for k,v in controls.items():
            sums = np.bincount(groups-N_FIT-1, weights=v-selected, minlength=len(levels))
            boot = sums[ix].sum(1)/den
            paired[k] = dict(gain=float((v-selected).mean()), interval=np.quantile(boot,[.025,.975]).tolist())
            if k=="policy":samples.append(boot)
        seeds[seed]=dict(assigned=len(levels)*study.N, eligible=len(x), selects_pay=int((pred>0).sum()),
                         actual_policy_prefers_pay=int(behavior.sum()), changed=int(((pred>0)!=behavior).sum()),
                         difference_mse=float(np.mean((pred-(red-u))**2)), constant_mse=float(np.mean((model["mean_difference"]-(red-u))**2)),
                         absolute={k:absolute(v) for k,v in dict(model=selected,**controls).items()}, paired=paired)
    gain=float(np.mean([v["paired"]["policy"]["gain"] for v in seeds.values()]))
    interval=np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist()
    passed=all(t["gain"]>0 for s in seeds.values() for t in s["paired"].values()) and gain>=.05 and interval[0]>0
    store.freeze(OUT/"results.json",dict(seeds=seeds,mean_gain_vs_policy=gain,interval=interval,qualifies=passed))


def main(mode):
    freeze_protocol()
    if mode=="register":
        return
    with mix.research.run_lock(OUT), core.p.replay.recover.deferred_opponent_discover():
        engine, bank, _, _, info = r.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        store.freeze(OUT/"inputs.json",dict(build=engine.build_info()["source_hash"],bank=info["replay_banks"]["warmstart"]))
        for start, end in ((1,N_FIT),(N_FIT+1,END)):
            if start>N_FIT and not (OUT/"models.json").exists():
                raise ValueError("Unfrozen fit")
            for i in range(start,end+1):
                for s in study.KEYS:
                    if core.paused() or not (study.OUT/str(s)/"stratified"/f"update-{i:03}.json").exists():
                        return
                    collect(engine,field,s,i)
            if end==N_FIT and not (OUT/"models.json").exists():
                store.freeze(OUT/"models.json",{s:fit(s) for s in study.KEYS})
        if not (OUT/"results.json").exists():
            evaluate(json.loads((OUT/"models.json").read_bytes()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    main(cli.parse_args().mode)
