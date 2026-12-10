"""Check the three study environments and summarize committed training encounter samples."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import numpy as np

import scale_stage2_cold as run
from build_firestone_season15_bank import save
from cold_start_rollouts import FirstEpisode
from diagnose_recorded_games import load_exam
from optimize_recorded_boards import RecordedSeats
from stage5_pilot_encounters import EncounterAudit, TURNS

LOCAL = run.old.stage1.S15
REPORT = run.old.ROOT / "results/curriculum-37.2/stage5-pilot"
ARM_BANKS = {"A": None, "B": "firestone-258741/train.json", "C": "firestone-dec05/combined-training/train.json"}
SMOKE_SEED = 1_225_100_000


def describe(audits):
    rows = [r for record in audits for r in record["lane_turns"]]
    terminals = [e for record in audits for e in record["terminals"]]
    summaries = {}
    for t in TURNS:
        turn = [r for r in rows if r["turn"] == t]
        fights = [r["fight"] for r in turn if r["fight"]]
        offers = [i for r in turn for i in r["injections"]]
        values = [f["attack_health"] for f in fights if f["attack_health"] is not None]
        by_kind = {}
        for kind in sorted({f["attribution"] for f in fights}):
            measured = [f["attack_health"] for f in fights if f["attribution"] == kind
                        and f["attack_health"] is not None]
            by_kind[kind] = dict(measured=len(measured), median=median(measured) if measured else None)
        distinct = [len({i["source"] for i in r["injections"]}) for r in turn if r["injections"]]
        seven = [len({i["source"] for i in r["injections"]}) for r in turn if len(r["injections"]) == 7]
        summaries[str(t)] = dict(reached=sum(r["reached"] for r in turn), actual_combats=len(fights),
            actual_measurable=len(values), median_opponent_attack_health=median(values) if values else None,
            attributions=dict(Counter(f["attribution"] for f in fights)),
            actual_recording_sources=len({f["source"] for f in fights if f["source"]}),
            source_uses=dict(sorted(Counter(f["source"] for f in fights if f["source"]).items())),
            distinct_sources_injected=len({i["source"] for i in offers}), injected_seat_turns=len(offers),
            number_injected_per_lane=dict(Counter(len(r["injections"]) for r in turn)),
            mean_distinct_sources_per_injected_lobby=mean(distinct) if distinct else None,
            seven_seat_lobbies=len(seven), mean_distinct_in_complete_seven_draws=mean(seven) if seven else None,
            fallback_draws=sum(i["sample_turn"]!=t for i in offers), missing_fights=sum(r["fight"] is None for r in turn))
        if len(audits) > 1:
            summaries[str(t)]["opponent_strength_by_attribution"] = by_kind
    return dict(sampled_updates=len(audits), games=len(terminals), terminal_evidence=dict(Counter(t["terminal_evidence"] for t in terminals)),
                placement_histogram=dict(sorted(Counter(t["placement"] for t in terminals).items())),
                terminal_guard_unobserved=sum(t["terminal_evidence"]=="unretained_reset" for t in terminals),
                observed_lobbies_with_combat_truncation=sum(bool((t["last_observed_guards"] or {}).get("truncated_combats")) for t in terminals),
                observed_turn_cap=sum(bool((t["last_observed_guards"] or {}).get("turn_cap")) for t in terminals),
                observed_engine_stops=sum(bool((t["last_observed_guards"] or {}).get("stopped")) for t in terminals),
                by_turn=summaries)


def exercise(engine, controls, rows, bank, instrumented):
    core = engine.BatchEnv(8, seed=SMOKE_SEED, controlled=controls, config=run.old.full_rules(), threads=4)
    cold = FirstEpisode(core, SimpleNamespace(n_games=8))
    env = EncounterAudit(cold, SMOKE_SEED, rows) if instrumented else cold
    seats = RecordedSeats(env, tuple(range(1, 8)), bank, SMOKE_SEED) if bank else None
    if instrumented:
        env.seats = seats
    digest = hashlib.sha256()
    places = [0] * 8
    decisions = 0
    for tick in range(4000):
        obs = env.observe()
        if seats and seats.prepare(obs):
            obs = env.observe()
        actions = np.zeros(env.n_slots, dtype=np.int64)
        ready = np.flatnonzero(obs["ready"])
        for slot in ready:
            lane, seat = env.slot(int(slot))
            if seat == 0:
                actions[slot] = env.game(lane).bot_action(0)
        if seats:
            idx = np.flatnonzero(obs["ready"] & seats.mask)
            actions[idx] = seats.actions(obs, idx)
        if not obs["action_mask"][ready, actions[ready]].all():
            raise ValueError("Smoke action outside mask")
        for array in (obs["ready"], obs["action_mask"][ready], obs["features"][ready], obs["cards"][ready], actions):
            digest.update(array.tobytes())
        decisions += int(obs["ready"][::len(controls)].sum())
        rewards, done, info = env.step(actions)
        for array in (rewards, done, info["placement"], info["rejected"]):
            digest.update(array.tobytes())
        for lane in np.flatnonzero(done[::len(controls)]):
            places[int(lane)] = int(info["placement"][lane * len(controls)])
        if seats:
            seats.end_finished(done)
        if not env.active.any():
            break
    if not all(places):
        raise ValueError("Incomplete structural smoke")
    audit = env.finish() if instrumented else None
    if audit and [e["placement"] for e in audit["terminals"]] != places:
        raise ValueError("Observed and returned terminal places disagree")
    return audit, dict(trajectory_sha256=digest.hexdigest(), placement=places,
                       learner_decisions=decisions, env_steps=tick + 1)


def smoke():
    engine = run.exam.full_environment()
    arms, traces = {}, {}
    for arm, rel in ARM_BANKS.items():
        controls = tuple(range(8)) if rel else (0,)
        rows = bank = None
        if rel:
            path = LOCAL / rel
            rows = json.loads(path.read_bytes())["rows"]
            bank, info = load_exam(path, json.loads(engine.catalog_json()))
            if info["rejected"] or len(rows) != info["unique_boards"]:
                raise ValueError("Smoke bank is incomplete")
        audit, observed = exercise(engine, controls, rows, bank, True)
        _, reference = exercise(engine, controls, rows, bank, False)
        if observed != reference:
            raise ValueError("Audit changed simultaneous training trajectories")
        traces[arm] = observed
        arms[arm] = describe([audit])
        if any(t["attributions"].get("unresolved_seat") for t in arms[arm]["by_turn"].values()):
            raise ValueError("Live opponent source missing")
    version = engine.build_info()["source_hash"]
    save(REPORT / "training-encounter-smoke.json", dict(seed=SMOKE_SEED,
         scope="Eight CPU script-controlled learner lobbies per arm. No policy updates.", build=version, arms=arms))
    save(REPORT / "training-encounter-observer-parity.json", dict(seed=SMOKE_SEED, lanes_per_arm=8,
         source_hash=version, test="Independent fresh instrumented and plain native FirstEpisode trajectories with same CPU script learner and real RecordedSeats. Digest includes ready, live masks/features/cards, actions, reward, done, rank, rejected for every step including active replay seats.", arms=traces))
    print({arm: v["learner_decisions"] for arm, v in traces.items()})


def report(check_first=None):
    root=LOCAL/"runs/stage5-firestone-pilot-v1"
    count=check_first or 30
    if not 1<=count<=30:
        raise ValueError("Choose a count between one and thirty updates")
    arms={}
    hashes={}
    ranges=run.old.get_json(REPORT/"training-protocol.json")
    inputs=run.old.get_json(REPORT/"pilot-inputs.json")
    training_seeds={int(k): v for k,v in ranges["base_seeds"].items()}
    for arm in ARM_BANKS:
        by_turn={}
        if ARM_BANKS[arm]:
            bank=LOCAL/ARM_BANKS[arm]
            hashes[arm]=run.FINGERPRINT(bank)
            if hashes[arm]!=inputs["banks"][arm]["sha256"]:
                raise ValueError("Encounter provenance differs from frozen training bank")
            for row in json.loads(bank.read_bytes())["rows"]:
                by_turn.setdefault(row["turn"],[]).append(row)
        arms[arm]={}
        for seed in run.SEEDS:
            updates=sorted((root/arm/f"seed-{seed}"/"updates").glob("*.json"))
            if check_first:
                updates=updates[:count]
            if len(updates)!=count:
                raise ValueError(f"Expected {count} completed updates per branch")
            records=[json.loads(p.read_bytes()) for p in updates]
            audits=[u["encounters"] for u in records]
            if len({a["cohort_seed"] for a in audits})!=count or any(a["sampled_lanes"]!=8 for a in audits):
                raise ValueError("Incorrect training sample denominator")
            if [a["cohort_seed"] for a in audits]!=[training_seeds[seed]+ranges["seed_stride_per_iteration"]*i for i in range(count)]:
                raise ValueError("Unexpected training seed sequence")
            raw_draw_strengths={t:[] for t in TURNS}
            for u,a in zip(records,audits,strict=True):
                if (u["seed"]!=a["cohort_seed"] or sum(u["rank_counts"])!=u["games"] or
                        not set(range(8))=={x["lane"] for x in a["terminals"]}):
                    raise ValueError("Observer not linked to its rollout")
                hist=Counter(e["placement"] for e in a["terminals"])
                if any(v>u["rank_counts"][p-1] for p,v in hist.items()):
                    raise ValueError("Audited terminal labels exceed update histogram")
                for r in a["lane_turns"]:
                    if not by_turn and r["injections"]:
                        raise ValueError("Unexpected recorded source in scripted arm")
                    if len({i["seat"] for i in r["injections"]})!=len(r["injections"]):
                        raise ValueError("Repeated injection in one sampled seat turn")
                    for i in r["injections"]:
                        turn=r["turn"]
                        sample_turn=min(by_turn,key=lambda t:(abs(t-turn),-t))
                        # Independent re-derivation from the production seed/seat/turn convention.
                        key=f"{a['cohort_seed']}/{r['lane']}/0/{i['seat']}/{turn}/board".encode()
                        pos=int.from_bytes(hashlib.blake2b(key,digest_size=8).digest(),"little")%len(by_turn[sample_turn])
                        source=by_turn[sample_turn][pos]
                        if (i["sample_turn"],i["entry"],i["source"])!=(sample_turn,pos,source["source_game"]):
                            raise ValueError("Recorded injection source differs from independent keyed draw")
                        f=r["fight"]
                        if f and not f["ghost"] and f["opponent"]==i["seat"]:
                            if (f["source"], f["sample_turn"],f["attribution"])!=(i["source"],sample_turn,"injection"):
                                raise ValueError("Combat linked to wrong injected opponent")
                            expected=sum(m["atk"]+m["hp"] for m in source["minions"])
                            raw_draw_strengths[turn].append((expected, f["attack_health"]))
            entry=describe(audits)
            entry["total_rollout_games"]=sum(u["games"] for u in records)
            entry["all_injected_seat_turns"]=sum(u["injected_seat_turns"] for u in records)
            entry["all_learner_actions_collected"]=sum(u["collected"] for u in records)
            entry["all_effective_decisions"]=sum(u["used"] for u in records)
            entry["training_windows"]={}
            for label, block in (("updates_01_to_10",audits[:10]),("updates_21_to_30",audits[-10:])):
                window=describe(block)
                entry["training_windows"][label]=dict(games=window["games"], placement_histogram=window["placement_histogram"],
                    by_turn={k:{field:v[field] for field in ("reached","actual_combats","median_opponent_attack_health",
                                                              "actual_recording_sources","missing_fights")}
                             for k,v in window["by_turn"].items()})
            for turn, pairs in raw_draw_strengths.items():
                if not by_turn:
                    continue
                line=entry["by_turn"][str(turn)]
                if len(pairs)!=line["attributions"].get("injection",0):
                    raise ValueError("A directly attributed encounter lacks an injected source")
                pool=by_turn[turn]
                line["library_rows"]=len(pool)
                line["library_source_games"]=len({r["source_game"] for r in pool})
                line["library_median_attack_health"]=median(sum(m["atk"]+m["hp"] for m in r["minions"]) for r in pool)
                line["paired_draw_and_actual_strength"]=dict(n=len(pairs),
                    drawn_median=median(x for x,_ in pairs) if pairs else None,
                    actual_median=median(y for _,y in pairs) if pairs else None,
                    equal=sum(x==y for x,y in pairs),actual_larger=sum(x<y for x,y in pairs),
                    actual_smaller=sum(x>y for x,y in pairs))
            arms[arm][str(seed)]=entry
    if check_first:
        verified=sum(t["injected_seat_turns"] for arm in arms.values() for seed in arm.values() for t in seed["by_turn"].values())
        print(f"First {count} updates of all six branches verified; {verified} source-bearing draws joined.")
        return
    save(REPORT/"training-encounters.json",dict(scope="First eight lanes of the first sampled cohort in each training update. Native scout record for actual post-pairing strength, with terminal replay only on a cloned native game step. A ghost's current draw is never assigned as its provenance. Some sources repeat between lobbies and updates. These are changing stochastic training policies, not endpoint validation scores.",
        positions="Seat zero always learns. A uses native opponents. B/C use all seven recorded seats. The number available to receive injections falls after deaths.",training_bank_sha256=hashes,arms=arms))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task",choices=("smoke","report"))
    cli.add_argument("--check-first",type=int,help="Validate the first N committed updates without publishing outcomes")
    args=cli.parse_args()
    if args.task=="smoke":
        smoke()
    else:
        report(args.check_first)
