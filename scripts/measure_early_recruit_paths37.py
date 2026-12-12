"""Test whether whole paths into T11 retain value across new native and opponent futures."""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import check_menu_purchase_currency37 as cash
import qualify_native_first_prefix37 as old
from describe_reverse_warbands37 import archive, digest, frozen, read


c, np, order, base, mix = old.c, old.np, old.order, old.base, old.mix
OUT, RUN = old.OUT.parent / "early-path-credit-v1", old.RUN.parent / "early-path-credit-v1"
SEEDS, FUTURES = (19001, 29003), 4
BLOCKS = tuple(i for i in range(1,65) if i%8)[:32]


def register():
    source = read(old.OUT / "pairs.json")
    frozen(OUT/"protocol.json", dict(
        code=digest(Path(__file__)), recovery_code=digest(Path(old.__file__)), native=old.study.repair.NEW,
        panel={str(s):{str(i):sorted(np.random.default_rng([s,i,179773]).choice(32,8,replace=False).tolist())
                       for i in BLOCKS} for s in SEEDS},
        tapes={f"{s}-{i}":source["tapes"][f"{s}-{i}"] for s in SEEDS for i in BLOCKS},
        operators={s:read(order.receipt(s,"whole",64))["checkpoint"] for s in SEEDS},
        bank=digest(c.direct.pilot.DATA/"banks/train.json"), actors=old.ROLES, turn=11, futures=FUTURES,
        prior=digest(old.OUT/"results.json"), reverse=digest(old.OUT.parent/"reverse-recruit-v1/development/results.json"),
        reason="Restarting in selected winning positions produced late winners but failed to teach how to reach "
               "them from normal openings. On existing case-selected paths the winner/sibling board gap grew "
               "mainly from T9 to T11. Ordinary single post-payment decisions compared across different subsequent "
               "policy draws also failed to give reliable local action order. Examine the complete path into T11 "
               "in an outcome-blind normal cohort, for a possible EARLY-policy learning objective.",
        collection="256 archived normal fitting openings per generator selected only by block/lane. Replay both "
                   "native-order training arms from the same opening, verify their original complete moves, source "
                   "draws and rank. Keep all earlier eliminations. Capture at first T11 learner decision before "
                   "T11 opponent draws. Track every historical elective pre-T11 cash upgrade via its exact gold "
                   "debit. Preserve native state privately and relink source exposures. Four new environmental "
                   "futures per reached state, paired across both branches; use the SAME seed-specific whole64 "
                   "continuer, sampled and greedy. Rekey both source and engine namespaces. All fitting data, "
                   "no new source identities. No new PPO update or acting-time access to future or hidden state.",
        scoring="Split renewed futures 0,1 vs 2,3; use lower mean sampled rank in one half to prefer a whole "
                "prefix, score it against even mixing in the other half, then reverse halves. Tie selects even "
                "mix. Primary population both live at T11 with >=1 actual elective gold upgrade on either "
                "prefix. Compare to selecting by single original full rank (original operators could differ "
                "after T11) and to selecting by T11 health + armor. Report all openings, both-live, and "
                "same hero with health+armor within 5 separately. Greedy held suffix scored descriptively. "
                "An identifiable state-value contrast includes all intervening shopping and combat luck; "
                "it does not identify any specific early action as better.",
        gate="For an early-policy learning trial only: >=96 primary roots and >=32 with a different actual "
             "payment turn sequence per generator; each sampled cross-half gain vs even mixing >=.15 rank "
             "with positive per-seed lower 97.5% update-block bootstrap bound. Renewed scoring must exceed "
             "single original rank choice on both point estimates with equal-seed gain >=.05 and strictly positive "
             "joint lower 97.5% bound. Both generators' rank gain on their same-hero/near-health paid subset "
             "must be positive with >=16 roots each. No success claim on selected winners, original terminal "
             "or state values alone. Do not change cutoff, statistics or future count after viewing results."))


@contextmanager
def count_steps(cost, originals=None, fees=None):
    step = c.step
    def track(env, live, moves, obs):
        cost["batch_advances"] += 1
        cost["physical_steps"] += int(live.sum())
        charges = []
        if originals is not None:
            for lane in np.flatnonzero(live & obs["ready"][::8] & (moves[::8] == old.L.A_UPGRADE)):
                slot = lane*8
                turn = round(20*float(obs["features"][slot,0]))
                price = round(10*float(obs["features"][slot,11]))
                if turn < old.TURN and price > 0 and obs["action_mask"][slot].sum() > 1:
                    charges.append((lane,turn,price,cash.wallet(env,lane,originals[lane])))
        done,info = step(env,live,moves,obs)
        for lane,turn,price,before in charges:
            after = cash.wallet(env,lane,originals[lane])
            if before is None or after is None or after-before != price:
                raise ValueError("Early native gold charge failed to reproduce")
            fees[lane].append([turn,price])
        return done,info
    with patch.object(c,"step",track):
        yield


def score(row):
    pref = lambda a,b: np.sign(float(b)-float(a))
    a,b = old.ROLES
    x,y = (np.asarray(row["results"][f"{role}-sample"],dtype=float) for role in old.ROLES)
    small,large = [float((y[part]-x[part]).mean()) for part in (slice(0,2),slice(2,4))]
    choice = (np.sign(small)*large + np.sign(large)*small)/4
    original = pref(*row["original_ranks"])*(small+large)/4
    health = row["health"]
    by_hp = -pref(*health)*(small+large)/4 if None not in health else None
    gx,gy = (np.asarray(row["results"][f"{role}-greedy"],dtype=float) for role in (a,b))
    greedy = (np.sign(small)*(gy[2:]-gx[2:]).mean()+np.sign(large)*(gy[:2]-gx[:2]).mean())/4
    return dict(gain=float(choice), vs_original=float(choice-original), health_gain=by_hp, greedy=float(greedy))


def summarize():
    by_seed, pooled, cost = {}, {}, Counter()
    for s in SEEDS:
        groups = {k:[[] for _ in BLOCKS] for k in ("all","live","paid_live","similar")}
        changed, ids = 0,set()
        for j,i in enumerate(BLOCKS):
            idx = read(OUT/str(s)/f"block-{i:03}.json")
            data = archive(Path(idx["path"]),idx["sha256"])
            cost.update(idx["cost"])
            for row in data:
                if row["root"] in ids:
                    raise ValueError("Repeated normal opening")
                ids.add(row["root"])
                stats = score(row)
                groups["all"][j].append(stats)
                if not all(row["reached"]):
                    continue
                groups["live"][j].append(stats)
                if not any(row["fees"]):
                    continue
                groups["paid_live"][j].append(stats)
                changed += [a[0] for a in row["fees"][0]] != [a[0] for a in row["fees"][1]]
                if row["heroes"][0] == row["heroes"][1] and abs(row["health"][0]-row["health"][1]) <= 5:
                    groups["similar"][j].append(stats)
        if len(ids)!=256:
            raise ValueError("Incomplete early-path cohort")
        results = {}
        boot_ix = np.random.default_rng([179781,s]).integers(len(BLOCKS),size=(20000,len(BLOCKS)))
        for name,blocks in groups.items():
            sizes = np.array([len(b) for b in blocks])
            den = sizes[boot_ix].sum(1)
            out = results[name] = dict(roots=int(sizes.sum()))
            for metric in ("gain","vs_original","greedy","health_gain"):
                if not sizes.sum() or any(v[metric] is None for b in blocks for v in b):
                    continue
                sums = np.array([sum(v[metric] for v in b) for b in blocks])
                boot = sums[boot_ix].sum(1)[den>0]/den[den>0]
                out[metric] = dict(mean=float(sums.sum()/sizes.sum()),ci=np.quantile(boot,[.0125,.9875]).tolist())
                if name=="paid_live" and metric=="vs_original":
                    pooled[s] = boot
        primary, similar = results["paid_live"], results["similar"]
        gate = primary["roots"]>=96 and changed>=32 and primary["gain"]["mean"]>=.15 and primary["gain"]["ci"][0]>0 and primary["vs_original"]["mean"]>0 and similar["roots"]>=16 and similar["gain"]["mean"]>0
        by_seed[s] = dict(cohorts=results,different_fee_turns=changed,eligible=bool(gate))
    joint = None
    if len(pooled)==2 and all(len(v)==20000 for v in pooled.values()):
        joint = dict(mean=float(np.mean([v["cohorts"]["paid_live"]["vs_original"]["mean"] for v in by_seed.values()])),
                     ci=np.quantile(np.mean(list(pooled.values()),axis=0),[.0125,.9875]).tolist())
    ok = all(x["eligible"] for x in by_seed.values()) and joint is not None and joint["mean"]>=.05 and joint["ci"][0]>0
    frozen(OUT/"results.json",dict(by_seed=by_seed,vs_original_joint=joint,qualifies=bool(ok),cost=dict(cost),sealed=0))


def run(first=False):
    if (OUT/"results.json").exists(): return
    design = read(OUT/"protocol.json")
    field,cat,_,_ = old.study.inputs()
    actors = {s:order.restore(cat,s,"whole",64)[0].eval() for s in SEEDS}
    original_key = old.forks.F.keyed
    def fresh(tag,*args):
        if tag in ("native-winner-prefix","native-winner-rng"):
            tag = "early-path-credit-"+tag
        return original_key(tag,*args)
    for i in BLOCKS:
        for s in SEEDS:
            if first and (i,s) != (BLOCKS[0],SEEDS[0]):
                return
            if base.paused(): return
            dst = OUT/str(s)/f"block-{i:03}.json"
            if dst.exists(): continue
            lanes = design["panel"][str(s)][str(i)]
            tapes = [archive(order.receipt(s,role,i).with_suffix(".json.gz"),sha)
                     for role,sha in zip(old.ROLES,design["tapes"][f"{s}-{i}"],strict=True)]
            roots = [tapes[0][h]["native_seed"] for h in lanes]
            if roots != [tapes[1][h]["native_seed"] for h in lanes]:
                raise ValueError("Historical generators used different openings")
            pairs = [dict(i=i,h=h,native=root) for h,root in zip(lanes,roots,strict=True)]
            origins,fee_tables,cost = [],[],Counter()
            for role in old.ROLES:
                fees = [[] for _ in roots]
                with count_steps(cost,roots,fees):
                    origins.append(old.capture(field,s,i,role,pairs,design))
                fee_tables.append(fees)
                cost["historical_replays"] += len(lanes)
            rows = []
            for k,h in enumerate(lanes):
                if base.paused(): return
                states = [lst[k] for lst in origins]
                with patch.object(old,"FUTURES",FUTURES), patch.object(old.forks.F,"keyed",fresh), count_steps(cost):
                    res = old.branches(field,actors[s],s,pairs[k],states)
                live = [p["reached"] for p in states]
                health = [p["health"]+p["armor"] if p["reached"] else None for p in states]
                heroes = [p["seal"]["native"]["game"]["players"][0]["hero"] if p["reached"] else None for p in states]
                costs = [v[k] for v in fee_tables]
                cost["renewed_terminal_games"] += sum(live)*FUTURES*2
                rows.append(dict(root=roots[k],lane=h,reached=live,health=health,heroes=heroes,fees=costs,
                    original_ranks=[t[h]["placement"] for t in tapes],results=res["results"],
                    original_sources=[t[h]["sources"] for t in tapes],future_sources=res["future_sources"],
                    state_hashes=[p.get("hash") for p in states]))
            path = RUN/str(s)/f"block-{i:03}.json.gz"
            sha = c.gzip_write(path,rows)
            frozen(dst,dict(path=str(path),sha256=sha,cost=dict(cost),roots=len(roots)))
            print(s,i,flush=True)
    summarize()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","first","run"))
    mode=parser.parse_args().mode
    register()
    if mode!="register":
        old.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run(first=mode=="first")
