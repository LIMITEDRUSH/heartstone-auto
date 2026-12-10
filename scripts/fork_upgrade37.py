"""Evaluate frozen 6M policies in matched immediate-upgrade and two-turn recruitment branches."""
import argparse
from collections import Counter
from itertools import product
import sys
import time

import fork_upgrade37_capture as c
import fork_upgrade37_recruit as helper
from train_stage_a import run_lock

np, torch, json, orjson = c.np, c.torch, c.json, c.orjson


def protocol(engine):
    old = c.direct.audit.read(c.direct.PROTOCOL)
    info = engine.build_info()
    if engine.game_version() != old["build"] or info["source_hash"] != old["native"]:
        raise ValueError("Wrong engine")
    files = [c.Path(__file__), c.Path(c.__file__), c.Path(helper.__file__)]
    for module in (c.direct, c.direct.pilot, c.direct.exam, sys.modules[c.RecordedSeats.__module__],
                   sys.modules[c.action_filter.__module__], sys.modules["bgagent.filters"]):
        files.append(c.Path(module.__file__))
    plan = dict(build=old["build"], native=info["source_hash"], diagnostic_seed=c.START,
                halls_per_policy=c.HALLS, fixed_policy_decisions=6_000_000, seeds=list(c.MODELS),
                initial_hall_seed_rule="one native batch of 48 lanes, same base seed and logical lanes for both policies",
                policy_sha256={str(s):c.direct.get_weight("direct",s,6_000_000)[1] for s in c.MODELS},
                engine_rules=c.storage.old.full_rules(), opponent_validation=old["fields"]["validation"],
                windows=list(c.WINDOWS), decision_selection="one state per window in each on-policy hall, first priority "
                "to any native-policy preferred upgrade, then nearest turn to the hall-rotated target within that "
                "window, nearest decision to 0/3/7 rotated by hall group, earliest index as final tie break. "
                "T1-3 any price; T4-5 paid; T6-8 paid; T4-8 free. Empty cells omitted.",
                arms=["up/unassisted","stay/unassisted","up/assisted","stay/assisted"],
                first_action="single press on the native upgrade button vs top non-upgrade action of the same "
                "unmodified forward pass; either arm can upgrade freely at every subsequent decision",
                continuation="three paired futures per state; 0 retains every original byte and opponent stream. "
                "1 and 2 change only the native xoshiro state and future keyed opponent draws, identically in all "
                "four arms. Current shop, offers, previous draws, native lobby identity and all filter counters held.",
                recruitment_assist="fixed visible-only heuristic for remaining decisions on fork turn and next turn, "
                "then original frozen policy. Preserves later voluntary Upgrade. No assistance on forced first action.",
                payoff="native terminal placement, reward 1-2*(placement-1)/7; zero intermediate reward; no gradients",
                inference=f"greedy CUDA BF16 in zero-dropout eval mode, {c.INFERENCE}-row padded forward for fixed shape",
                primary_contrasts="by policy, state-averaged paired up-minus-stay under native and assisted continuation; "
                "difference of those contrasts. Cluster resampling by original simulation hall; fixed replay bank.",
                source_sha256={p.name:c.storage.FINGERPRINT(p) for p in files})
    c.storage.freeze(c.REPORT/"protocol.json",plan)
    c.storage.freeze(c.LOCAL/"protocol.json",plan)
    return c.storage.FINGERPRINT(c.REPORT/"protocol.json")


def derive_seed(domain, hall, future):
    key = f"upgrade-forks-v1/{domain}/{c.START}/{hall}/{future}".encode()
    return int.from_bytes(c.hashlib.blake2b(key,digest_size=8).digest(),"little")


def rerandomized_data(stored, meta, future):
    seal = dict(stored)
    seal["sampler_rng"] = json.loads(seal.pop("sampler_rng_json"))
    if c.lane_hash(seal) != meta["state_sha256"]:
        raise ValueError("Captured state, external sampler or filter differs")
    if future:
        native = dict(seal["native"])
        game = dict(native["game"])
        # Only these four RNG words may change in the native predecision state. Preserve game.seed.
        base = derive_seed("native",meta["hall"],future)
        mix = c.direct.audit.splitmix64
        game["rng"] = {"s":[mix((base+i*0x9e3779b97f4a7c15)&((1<<64)-1)) for i in range(4)]}
        native["game"] = game
        seal["native"] = native
        seal["sampler_seed"] = derive_seed("opponents",meta["hall"],future)
    return seal


def install(env, lane, seal, seats, filt):
    if not (env.episode_index(lane) == 0 and seal["native"]["index"] == 0):
        raise ValueError("Expected first episodes")
    env.load(lane, orjson.dumps(seal["native"]).decode())
    if type(seats) is not c.MappedSeats or seats.original_halls[lane] != seal["logical_hall"]:
        raise ValueError("Wrong replay seat mapping")
    # The PCG exposed by the base class is unused by keyed draws. It is nevertheless restored and checked.
    seats.rng.bit_generator.state = seal["sampler_rng"]
    for s, d in enumerate(seal["sampler_done"]):
        if d is not None:
            seats.done[lane*c.WIDTH+s] = tuple(d)
    for field, values in seal["filter"].items():
        getattr(filt,field)[lane*c.WIDTH:(lane+1)*c.WIDTH] = values
    restored = c.seal_lane(env,lane,filt,seats)
    actual, expected = c.lane_hash(restored), c.lane_hash(seal)
    if actual != expected:
        raise ValueError(f"Native and external state failed round-trip on lane {lane}: {actual} vs {expected}")
    return actual


def continuations(engine, model, catalog, bank, public, archive, states, smoke=False):
    configs = [(s, future, immediate, assist) for s in states
               for future,immediate,assist in product(range(3),("up","stay"),(False,True))]
    if smoke:
        configs += [configs[0]]
    n = len(configs)
    env = c.fresh(engine,n)
    prepared = [rerandomized_data(archive[m["state_id"]],m,f) for m,f,_,_ in configs]
    seats = c.MappedSeats(env,bank,[s["logical_hall"] for s in prepared],[s["sampler_seed"] for s in prepared])
    filt = c.action_filter(model, env.n_slots)
    results, ledgers, traces = [], [], []
    for i, ((m,future,immediate,assist), seal) in enumerate(zip(configs,prepared)):
        digest = install(env,i,seal,seats,filt)
        results.append(dict(**m, future=future, immediate=immediate, assist=assist,
                            fork_sha256=digest, opponent_draw_seed=seal["sampler_seed"],
                            rng_sha256=c.sha(c.canonical(seal["native"]["game"]["rng"])),
                            root_action=3 if immediate=="up" else m["best_non_upgrade_action"]))
        ledgers.append(helper.RecruitTrace(catalog,m["turn"],m["root"]["tier"]))
        traces.append([])
    del prepared
    live = np.ones(n,bool)
    for _ in range(4000):
        obs, own, actions = c.observation(env,seats,live)
        mask, scores = c.policy_scores(model,obs,own,filt)
        greedy = scores.argmax(1)
        for j,slot in enumerate(own):
            i = int(slot)//c.WIDTH
            row = results[i]
            f, cards = obs["features"][slot], obs["cards"][slot]
            turn, preferred = round(float(f[0])*20), int(greedy[j])
            elapsed = turn-row["turn"]
            chosen = preferred
            if not traces[i]:
                if (preferred != row["preferred_action"] or not mask[j,3]
                        or c.array_sha(scores[j]) != row["score_sha256"]
                        or c.array_sha(mask[j]) != row["filtered_mask_sha256"]
                        or c.array_sha(obs["action_mask"][slot]) != row["native_mask_sha256"]
                        or elapsed != 0 or helper.visible_snapshot(f,cards,catalog)!=row["root"]):
                    raise ValueError(f"Cloned root policy logits, observation or masks changed for {row['state_id']}")
                chosen = row["root_action"]
            elif row["assist"] and elapsed in (0,1):
                chosen = helper.assisted_action(f,cards,mask[j],preferred,catalog)
            if not mask[j,chosen]:
                raise ValueError("Assisted or model action outside effective mask")
            if traces[i] and chosen == 3 and "next_upgrade" not in row:
                row["next_upgrade"] = {"action_index_after_split":len(traces[i]),"turn":turn}
            if elapsed <= 2:
                p = None
                if elapsed in (0,1) and helper.needs_entity_snapshot(chosen):
                    p = orjson.loads(env.save(i))["game"]["players"][0]
                ledgers[i].observe(f,cards,obs["action_mask"][slot],chosen,preferred,player=p)
            actions[slot] = chosen
            traces[i].append(int(chosen))
        filt.record(own,actions[own])
        stopped,info = c.step(env,live,actions,obs)
        for i in stopped:
            row = results[i]
            placement = int(info["placement"][i*c.WIDTH])
            row.update(placement=placement, final_reward=1-2*(placement-1)/7,
                       actions=len(traces[i]), learner_actions=traces[i],
                       action_trace_sha256=c.sha(c.canonical(traces[i])),
                       illegal_actions=0, trace=ledgers[i].finish())
            if row["future"]==0 and not row["assist"] and row["root_action"]==row["preferred_action"]:
                source = public["source_games"][row["hall"]]
                reference = source["actions"][row["action_index"]:]
                if traces[i] != reference or placement != source["placement"]:
                    raise ValueError(f"Natural arm failed to replay its source: {row['state_id']}; "
                                     f"placement {placement}/{source['placement']}, "
                                     f"first differing choice {next((j for j,(a,b) in enumerate(zip(traces[i],reference)) if a!=b),None)}")
                row["natural_trace_reproduced"] = True
            else:
                row["natural_trace_reproduced"] = False
        if not live.any():
            break
    if live.any():
        raise ValueError("Unfinished branch")
    if smoke:
        repeat = results.pop()
        if repeat != results[0]:
            raise ValueError("Duplicate branch differs")
    return results


def run(smoke_only):
    c.LOCAL.mkdir(exist_ok=True,parents=True)
    with run_lock(c.LOCAL):
        torch.set_num_threads(2)
        engine = c.direct.run.exam.full_environment()
        plan_hash = protocol(engine)
        bank = c.direct.pilot.validation_bank(engine,c.direct.audit.read(c.direct.PROTOCOL))
        catalog = helper.RecruitCatalog(orjson.loads(engine.catalog_json()))
        start_time = time.monotonic()
        for seed in c.MODELS:
            path, model_sha = c.direct.get_weight("direct",seed,6_000_000)
            model = c.load_policy(path,"cuda").eval()
            public, archive = c.collect(seed,engine,model,bank,catalog,helper)
            if public["capture_source_sha256"] != c.storage.FINGERPRINT(c.Path(c.__file__)):
                raise ValueError("Capture implementation differs from the source behind archived states")
            states = public["states"]
            smoke = c.REPORT/f"smoke-{seed}.json"
            if not smoke.exists():
                sample = next((m for m in states if m["preferred_upgrade"]), states[0])
                rows = continuations(engine,model,catalog,bank,public,archive,[sample],smoke=True)
                c.storage.freeze(smoke,dict(protocol_sha256=plan_hash,state_id=sample["state_id"],
                    matched_futures=3, verified_arms=12, duplicate_identical=True,
                    natural_action_suffix_and_rank_identical=sum(r["natural_trace_reproduced"] for r in rows)==1))
            if smoke_only:
                continue
            for start in range(0,len(states),c.STATES_PER_SHARD):
                first = time.monotonic()
                selected = states[start:start+c.STATES_PER_SHARD]
                folder = c.REPORT/"raw"
                raw = folder / f"{seed}-{start:04d}.json.gz"
                receipt = folder / f"{seed}-{start:04d}.receipt.json"
                ids = [s["state_id"] for s in selected]
                checks = dict(seed=seed,start=start,state_ids=ids,rows=len(selected)*12,
                              protocol_sha256=plan_hash,policy_sha256=model_sha)
                if receipt.exists():
                    seen = c.direct.audit.read(receipt)
                    if seen != dict(**checks,sha256=c.storage.FINGERPRINT(raw)):
                        raise ValueError("Committed raw shard changed")
                    continue
                rows = continuations(engine,model,catalog,bank,public,archive,selected)
                if (len(rows)!=checks["rows"] or sum(r["natural_trace_reproduced"] for r in rows)!=len(selected)
                        or any(len({r["fork_sha256"] for r in rows if r["state_id"]==sid and r["future"]==f})!=1
                               for sid in ids for f in range(3))):
                    raise ValueError("Incomplete or unpaired continuations")
                digest = c.gzip_write(raw,rows)
                c.storage.freeze(receipt,dict(**checks,sha256=digest))
                print(f"Verified seed {seed}: {start+len(selected)}/{len(states)} states, "
                      f"{len(rows)} complete continuations in {time.monotonic()-first:.1f}s",flush=True)
            del model
            torch.cuda.empty_cache()
        print(f"Completed requested diagnostics in {time.monotonic()-start_time:.1f} seconds",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke-only",action="store_true")
    run(cli.parse_args().smoke_only)
