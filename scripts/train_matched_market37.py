"""Train the same market operator on both sides of a real midgame investment decision."""
import argparse
from collections import Counter
from pathlib import Path

import matched_market_continuation37 as fork

market, routed, torch, np = fork.market, fork.routed, fork.torch, fork.np
base, mix, c, store, sha = fork.base, fork.mix, fork.c, market.store, market.r.train.sha
OUT, RUN = fork.OUT, fork.RUN
TRAIN = {19001:1909735037, 29003:1919735037}
KEYS = tuple(1929735037+64*i for i in range(144))
FIT = 96
END = 384
ROLES = ("balanced","ordinary")


def register():
    donor = mix.read(market.OUT.parent/"market-donor-continuation-v1/closed.json")
    if donor["update"]!=1920 or donor["qualifies"]:
        raise ValueError("Registered rationale requires the unproductive historical continuation")
    store.freeze(OUT/"protocol.json",dict(collector=sha(Path(fork.__file__)), trainer=sha(Path(__file__)),
        assessment=sha(Path(__file__).with_name("assess_matched_market37.py")),
        reusable_optimizer=sha(Path(routed.__file__)), original=sha(market.OUT/"protocol.json"),
        donor_result=donor, initial_timing=sha(market.OUT/"investment/results.json"),
        early_specific=sha(market.OUT.parent/"competing-purchase-value-v1/internal.json"),
        native=market.order.study.repair.NEW, bank=sha(c.direct.pilot.DATA/"banks/train.json"),
        train=TRAIN, assessment_keys=KEYS, fitting_blocks=FIT, updates=END, roles=ROLES,
        question="Can a policy profitably take some intermediate investments after first learning to operate the market from BOTH real cash choices? Continued restricted donor training failed at 1920 despite one seed fielding more higher-tier units. Fitting fee values with the existing unadapted continuer at the first competing buy (mostly T2) did not qualify. In prior stratified PPO all-policy learning targeted fee versus redraw with minimum old mass and probability-weighted descendants. Current sibling item training changes only which same-priced minion to buy/sell after an early fee. Here estimate a purchase-versus-fee choice with two freely acting later traders educated on both branches throughout all following recruits, and calibrate the fee only after freezing that operating skill.",
        decision="First ordinary, first-visit menu T5..10, any tier, even if already upgraded. The full warm composite actually proposes a minion purchase, or it proposes a positive fee and its best composed nonpayment would buy a minion. Both the purchase and cash upgrade must individually be legal but not jointly affordable. Training fork changes only this one action; neither side is forbidden from paying again or choosing any native action thereafter. Freeze original investor, prompt and revisit heads, 1536 warm trader before fork. No decision opportunity leaves entire root unchanged. Record exact public pre-action signature and all actual accepted prefixes. Matching infrastructure only applies before diverging in paired data. New deployment uses its own visible state with no source IDs, future, trajectories or shell decision.",
        practice="Each seed uses 384 updates, 32 new normal 185-library origins per update, two complete post-pivot sampled siblings each. Balanced always buys in one sibling and pays in the other. Ordinary executes the original warm choice in both and varies subsequent market noise. Independent training keys across seeds, same assigned natural origins and lane/copy action noise within seed across learning arms. Identical architecture, native opponent stream, initial 1536 weights and fresh AdamW treatment. From just after the matched economic choice train every delegated ordinary market decision with >=2 legal options, irrespective of price, tier or later fees. Preserve investor and later free choice; allow buying, selling, deploying, spell use, refreshing or ending. True outcomes from both paths. The original hand-picked root decision contributes no PPO action label. Record actual debit for every imposed pay even if it is the second fee.",
        optimizer="Use the same four-minibatch temperature-one conditional market PPO as the routed-market study, 1024 optimizer draws/update from 64 endpoints, correct its actor exposure denominator by dividing advantage by two; clipping homogeneous for positive scale. State-only public distributional critic, U=4.5-rank+2.1*first, CE .20, entropy .002, PPO clip .15, lr .00012 wd .0002, gradient clip 1. Both branches carry equal training weight, so the practice distribution is intentionally balanced and is not the final gate's state distribution. Save every complete optimizer, model, next normal root and deterministic action streams. No terminal filtering.",
        qualification="Verify 64 earlier warm endpoints per seed including all actual actions, source draws, gold debits, acquired instances, caps and rank. Each seed needs at least 16 real dual-legal cash choices, both branch debits verified, and at least one later trainable market decision in each branch. Recompute sampled likelihoods, observe a finite nonzero gradient and optimizer step in both learning arms. No reward-based fixture gate.",
        testing="Lock all four continuation weights before any posttraining calibration. Then for each seed and each of warm, balanced and ordinary: 3072 fresh normal fitting roots, both funding actions, each followed by that same frozen greedy continuer. Fit gate for each continuer separately to native paired U(pay)-U(buy) by the same public regularized model. 1536 new internal holdout roots after all six timing models lock. Compare the learned balanced package with the actual warm package and with the equally trained ordinary package including its own gate. Also directly compare balanced vs ordinary continuation with payment held fixed, and pay vs buy for the balanced model's retained pay and buy decisions. Use all roots, zero for absent opportunity in targeted contrasts. Primary contrasts require equal raw rank gains >=.10/.05/.05 for package vs warm, package vs matched and forced-pay continuation vs matched; two timing contrasts >0. Each seed point >0 on all five and each joint lower 99% shared-root paired percentile bound >0. Each seed >=32 actual chooses on either side, >=16 natural-to-pay AND >=16 natural-to-buy reversals, >=32 elective paid games, >=16 timely higher-tier same-EID plays, >=1 first and no fewer firsts versus warm, top4/eighth within 2pp. Report all arms including natural gating with each continuer. Only passing licenses new unforced normal transfer. Development on 185, never sealed or formal promotion."))


def index(s, role, i):
    return OUT/str(s)/role/f"update-{i:03}.json"


def restore(cat,s,role,i):
    warm = market.order.study.restore(cat,"ordinary",s,1536)[0].eval()
    net = routed.Trader(warm,"whole").eval()
    opt = torch.optim.AdamW(net.learner.parameters(),lr=.00012,weight_decay=.0002)
    if i:
        src = mix.read(index(s,role,i))["checkpoint"]
        path = Path(src["path"])
        market.fit.offline.checked(path,src["sha256"])
        ck = torch.load(path,map_location="cpu",weights_only=True)
        if (ck["seed"],ck["role"],ck["i"],ck["design"],ck["next_key"])!=(s,role,i,sha(OUT/"protocol.json"),TRAIN[s]+128*(i+1)):
            raise ValueError("Incompatible matched-market checkpoint")
        net.learner.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
    return net,opt


def practice(field,cat,actors,net,s,key,role):
    ref = None
    games, costs, tape = [],[],[]
    for sibling,branch in enumerate(("buy","pay") if role=="balanced" else ("natural","natural")):
        rows,cost,data,history = fork.play(field,cat,actors,net.warm,net.learner,s,key,branch,sibling,ref)
        ref = history
        games.append(rows)
        costs.append(cost)
        if data:
            data["lane"] += 32*sibling
            data["adv"] *= .5
            tape.append(data)
    fork.verify(*games)
    arrays = {k:torch.from_numpy(np.concatenate([d[k] for d in tape])) for k in tape[0]} if tape else {}
    return games,costs,arrays


def engineering(field,cat,actors,s):
    dest = OUT/str(s)/"engineering.json"
    if dest.exists():
        return mix.read(dest)
    net,opt = restore(cat,s,"balanced",0)
    counts, cost = Counter(), []
    for i,key in enumerate(market.KEYS[:2]):
        ix = mix.read(market.OUT/str(s)/f"block-{i:03}.json")
        old = market.archive(Path(ix["path"]),ix["sha256"])["early1536"]
        rows,used,_,_ = fork.play(field,cat,actors,net.warm,net.learner,s,key,"natural",evidence=True)
        cost.append(used)
        for a,b in zip(rows,old,strict=True):
            for k in ("actions","first_fee","acquisitions","cap_closes","sources","placement","native_seed"):
                if a[k]!=b[k]:
                    raise ValueError(f"Greedy warm trajectory changed before training: {s}/{key}/{k}")
            if a["node"]:
                counts["reached"] += 1
                counts["natural_fee"] += int(a["node"]["original"]==fork.L.A_UPGRADE)
    tested = {}
    for role in ROLES:
        net,opt = restore(cat,s,role,0)
        games,used,d = practice(field,cat,actors,net,s,market.KEYS[0],role)
        cost.extend(used)
        if not d:
            tested[role] = dict(gradient=0., eligible=[0,0])
            continue
        starting = {k:w.detach().clone() for k,w in net.learner.named_parameters()}
        check = routed.update(net,opt,d,market.KEYS[0])
        eligible = [sum(g["suffix_choices"] for g in rows) for rows in games]
        if check["gradient"]<=0 or not any(not torch.equal(w,starting[k]) for k,w in net.learner.named_parameters()):
            raise ValueError("Missing optimization credit")
        tested[role] = dict(**check,eligible=eligible)
    ok = counts["reached"]>=16 and all(min(v["eligible"])>0 and v["gradient"]>0 for v in tested.values())
    rec = dict(qualifies=ok, matched=64, counts=counts, discarded_updates=tested, engineering_cost=cost)
    store.freeze(dest,rec)
    return rec


def run(mode):
    field,cat,_,_ = market.order.study.inputs()
    actors = {s:market.mid.actors(cat,s) for s in TRAIN}
    checked = {s:engineering(field,cat,actors[s],s) for s in TRAIN}
    if not all(rec["qualifies"] for rec in checked.values()):
        store.freeze(OUT/"insufficient.json",dict(reason="Required independent pivot or trainable suffix coverage missing"))
        return
    if mode=="engineering" or (OUT/"locked.json").exists():
        return
    nets = {}
    for i in range(1,END+1):
        for s in TRAIN:
            key = TRAIN[s]+128*i
            for role in ROLES:
                if base.paused():
                    return
                dest = index(s,role,i)
                if dest.exists():
                    continue
                if (s,role) not in nets:
                    nets[s,role] = restore(cat,s,role,i-1)
                net,opt = nets[s,role]
                games,cost,data = practice(field,cat,actors[s],net,s,key,role)
                metrics = routed.update(net,opt,data,key) if data else dict(draws=0,skipped=True)
                del data
                tape = RUN/str(s)/role/f"update-{i:03}.json.gz"
                tape_sha = c.gzip_write(tape,games)
                path = tape.with_suffix("").with_suffix(".pt")
                store.durable(path,lambda fd:torch.save(dict(seed=s,role=role,i=i,design=sha(OUT/"protocol.json"),
                    next_key=key+128,model=net.learner.state_dict(),optimizer=opt.state_dict()),fd))
                store.freeze(dest,dict(seed=s,role=role,i=i,key=key,checkpoint=dict(path=str(path),sha256=sha(path)),
                    trajectory=dict(path=str(tape),sha256=tape_sha),cost=cost,metrics=metrics,
                    reached=sum(g["node"] is not None for g in games[0]),
                    actual_branch_fees=[sum(g["branch_fee"] is not None for g in rows) for rows in games],
                    ranks=[dict(Counter(g["placement"] for g in rows)) for rows in games]))
                print(s,role,i,metrics["draws"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}/{role}":mix.read(index(s,role,END))["checkpoint"] for s in TRAIN for role in ROLES})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","train"))
    mode = cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        register()
        if mode!="register":
            run(mode)
