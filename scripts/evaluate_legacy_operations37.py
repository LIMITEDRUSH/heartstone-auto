"""Qualify a frozen historical policy on new ordinary 37.2 training-field lobbies."""
import argparse
from pathlib import Path
import time

import legacy_operation_policy37 as adapter
import continue_public_standing_ppo37 as standing

d, r, np, torch, L = adapter.data, adapter.r, adapter.np, adapter.torch, adapter.L
c, mix, store = d.c, d.mix, d.store
OUT = mix.research.OUT / "legacy-operation-transfer-v1"
KEYS = tuple(187_819_000 + i*64 for i in range(8))
N = 32
SEEDS = (19001, 29003)
ROLES = ("historical", "19001-parent", "29003-parent", "19001-economic", "29003-economic",
         "19001-suffix", "29003-suffix")
COUNTERS = ("decisions", "delegated", "unaddressable_fallback", "unaddressable_prefix",
            "public_nonempty_card_occurrences", "public_unknown_card_occurrences")


@torch.inference_mode()
def fixture(engine, model):
    env = mix.dev.exam.fnd.env_at(engine, 1, KEYS[0]-12345)
    raw = c.orjson.loads(env.save(0))["game"]
    def public(state):
        game = engine.Game.from_json(c.orjson.dumps(state).decode())
        f, ids = game.observe(0)
        return np.frombuffer(f,"<f4")[None], np.frombuffer(ids,"<i4")[None]
    f, ids = public(raw)
    other = c.orjson.loads(env.save(0))["game"]
    other["rng"] = c.orjson.loads(mix.dev.exam.fnd.env_at(engine,1,KEYS[0]-8888).save(0))["game"]["rng"]
    other["players"][1]["gold"] += 4
    other["players"][1]["shop"] = []
    if any(not np.array_equal(a,b) for a,b in zip(public(other),(f,ids),strict=True)):
        raise ValueError("Opponent private state or future stream changed the observer")
    ff, ii = model.inputs(f,ids)
    if ff[:,3227:].any() or ii[:,124:].any():
        raise ValueError("Unexpected private or fabricated obs2 extension")
    synthetic = np.zeros_like(f)
    for j,(zone,w,prefix) in enumerate((("board",34,0),("shop",43,9),("opp_board",34,0))):
        i = L.F[zone][0]+prefix
        synthetic[0,i+19:i+22] = [10+j,20+j,30+j]
        synthetic[0,i+31:i+34] = [40+j,50+j,60+j]
    projected,_ = model.inputs(synthetic,ids)
    if sorted(projected[projected>0].tolist()) != [10,11,12,30,31,32,40,41,42]:
        raise ValueError("Keyword, tribe or mission fields were displaced")
    all_ids = np.arange(len(model.mapping))
    shifted = (model.mapping>0)&(model.mapping!=all_ids)
    unknown = (model.mapping==0)&(all_ids>0)
    historical,_ = adapter.historical_tables()
    if not unknown.any() or not all(historical[value]==engine.card_info(i)[0]
            for i,value in enumerate(model.mapping) if value):
        raise ValueError("Canonical card identity mismatch")
    # Compare two greedy autoregressive actions and hidden states against the
    # release's single-seat reference with lane 1 active and lane 0 untouched.
    actor = adapter.Actor(model,2)
    legal = np.zeros((1,L.N_ACTIONS),bool)
    legal[:,[0,3,8,9,30,31,46,47,50,80,130,132]] = True
    logits = np.where(legal,0.,-np.inf)
    hidden = model.net.initial_state()
    as_tensor = lambda x: torch.as_tensor(x,device=model.net.device)
    picked = []
    for _ in range(2):
        ref, _, hidden = model.net.step(as_tensor(ff[0]),as_tensor(ii[0]),as_tensor(legal[0,:196]),hidden)
        action = int(actor(f,ids,logits,np.array([1])).argmax(1)[0])
        if action!=ref or any(not torch.allclose(a[1:2],b,atol=5e-5,rtol=1e-5) or
                              a[0].any() for a,b in zip(actor.hidden,hidden,strict=True)):
            raise ValueError("Recurrent actor differs from upstream single-seat inference")
        picked.append(action)
    legal[:]=False
    legal[0,210]=True
    fallback=int(actor(f,ids,np.where(legal,0.,-np.inf),np.array([1])).argmax(1)[0])
    if fallback!=210 or actor.telemetry[1,2]!=1:
        raise ValueError("Unexpected out-of-codec fallback")
    return dict(legacy_roles=196, aligned_cards=int((model.mapping>0).sum()), new_only=int(unknown.sum()),
                changed_numeric_ids=int(shifted.sum()), hidden_invariance=True, recurrent_parity=picked,
                outside_codec_fallback=fallback, parameters=sum(p.numel() for p in model.net.parameters()))


def results(blocks):
    abs_stats={k:mix.dev.score(sum(b,[])) for k,b in blocks.items()}
    gains={}
    for label in ("historical","19001-suffix","29003-suffix"):
        compare_to=[role for role in ROLES if role.endswith(("-parent","-economic"))]
        gains[label]={key:r.compare.interval(r.compare.compare(blocks[label], blocks[key], False)) for key in compare_to}
    direct=gains["historical"]
    direct_ok=(all(direct[f"{s}-economic"]["estimate"][0]>=.20 and
                   direct[f"{s}-economic"]["interval"][0][0]>0 and direct[f"{s}-parent"]["estimate"][0]>0 for s in SEEDS)
               and abs_stats["historical"]["paid_then_buy_and_play_or_magnetize"]>=16 and abs_stats["historical"]["first"]>=1)
    suffix_ok=all(gains[f"{s}-suffix"][f"{s}-economic"]["estimate"][0]>=.10 and
                  gains[f"{s}-suffix"][f"{s}-parent"]["estimate"][0]>0 and
                  abs_stats[f"{s}-suffix"]["paid_then_buy_and_play_or_magnetize"]>=16 for s in SEEDS)
    counters={key:dict(zip(COUNTERS,np.asarray([v["transfer"] for v in sum(bs,[])]).sum(0).tolist(),strict=True))
              for key,bs in blocks.items() if key=="historical" or key.endswith("suffix")}
    return dict(absolute=abs_stats,paired=gains,columns=["rank_gain","first","top4","eighth"],
                coverage=counters,direct_qualifies_as_training_donor=bool(direct_ok),
                suffix_qualifies_as_training_donor=bool(suffix_ok),independent_training_seeds=0,
                scope="Eight blocks on one fixed training source bank, 256 simulated paired origins. No validation or sealed set.")


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        torch.set_num_threads(1)
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(sha={p.name:r.train.sha(p) for p in (
            Path(__file__),Path(adapter.__file__),Path(mix.games.__file__),Path(standing.__file__))},
            upstream="https://github.com/asd-HS/hearthstone-bg-agent",source_version=adapter.REV,
            model="https://huggingface.co/asd-HS/hearthstone-bg-agent",revision=adapter.HF_REV,
            weight=adapter.DIGEST,iteration=750,historical_engine="c807e9aa1a6746ee",
            native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],
            shared_reference=head,parents={s:h for s,(_,h) in parents.items()},
            economics={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in SEEDS},
            keys=KEYS,count=N,roles=ROLES,
            question="Does a pretrained independent recurrent actor published before the 37.2 source collection transfer operating skill to 37.2, directly or after an economic policy made its first autonomous positive-price upgrade? It is a new external initialization and exact legacy observation is not available.",
            projection="Current allowed v1 observation only. Preserve canonical historical card names and their printed historical static table. New-only cards map to historical zero ID; retain public dynamic numbers. Drop new Resilient keyword and two mission features from each minion/item, leaving all old tribe bits at original offsets. Historical obs2-only extension zero. Same trainer filters and action quotas; legacy head greedily selects source then target among allowed actions 0..195, forced native sole or lowest valid action if no historical index exists. No hidden opponent, RNG or result input. No search or imitation. Float32 public legacy input, release weights as shipped.",
            suffix="Both normal Gen24 economic actors until first actual paid upgrade, then the common historical policy controls every remaining decision. Before handoff teacher-force supported actions through the historical recurrence; skip an out-of-codec prefix action, log incidence. Greedy direct role uses the external weight once total, not once as each seed. Record full terminal actions, prices, source draws and codec OOV and fallback counts.",
            analysis="Prespecified fixed 256 ordinary origins in eight blocks for all seven roles, no optional stopping. Root paired bootstrap 10000; source-bank conditional, exploratory. Direct qualifies for two new downstream training seeds if gain >=.20 and lower bound >0 over each Gen24, positive over both original parents, >=16 paid then buy/play games and at least one first. Suffix qualifies if both suffixes gain >=.10 over own Gen24 and >0 over own original, >=16 paid then buy/play for each. Neither single common donor nor this field substitutes for two independent training seeds or formal confirmation."))
        if mode=="register":return
        model=adapter.Model(engine,"cuda" if mode=="run" else "cpu")
        fixture_file=OUT/"engineering.json"
        if not fixture_file.exists():
            store.freeze(fixture_file,fixture(engine,model))
        if mode=="engineering":return
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        shared=c.load_policy(head["path"],"cuda")
        control={}
        for s,(p,h) in parents.items():
            r.train.old.expect_sha(p,h)
            control[s]=c.load_policy(p,"cuda")
        experts=d.controls.experts(catalog,raw)
        blocks={role:[] for role in ROLES}
        for key in KEYS:
            for role in ROLES:
                if (mix.research.RUN/"pause.requested").exists():return
                path=OUT/"normal"/role/f"{key}.json.gz"
                if not path.exists():
                    started=time.perf_counter()
                    s=int(role[:5]) if role!="historical" else None
                    net=control[s] if role.endswith("parent") else shared
                    actor=None
                    if role=="historical" or role.endswith("suffix"):
                        actor=adapter.Actor(model,N,None if s is None else experts[s])
                    score=experts[s] if role.endswith("economic") else actor
                    with standing.deferred_opponent_discover() as delayed:
                        *_,rows=mix.games.rollout(engine,field[0],net,key,N,score,trace=True,source_order=field[1])
                    for i,row in enumerate(rows):
                        if not row["sources"]:raise ValueError("Missing opponent source association")
                        if actor:
                            if actor.paid[i]!=any(u["price"]>0 for u in row["upgrades"]) or actor.telemetry[i,0]!=len(row["actions"]):
                                raise ValueError("Actor and native action history diverged")
                            row["transfer"]=actor.telemetry[i].tolist()
                    c.gzip_write(path,rows)
                    print(role,key,len(rows),round(time.perf_counter()-started,2),len(delayed),flush=True)
                blocks[role].append(c.read_gz(path))
        store.freeze(OUT/"normal/results.json",results(blocks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","run"))
    main(parser.parse_args().mode)
