"""Separate an observed native paid upgrade, a sensible purchase, and the downstream operator."""
import argparse
from pathlib import Path

import train_compact_native37 as core


np, torch, mix, L, c, r, store = core.np, core.torch, core.mix, core.L, core.c, core.r, core.store
OUT = core.OUT.parent / "compact-payment-probe-v1"
KEYS = tuple(241_735_000+64*b for b in range(8))
ROLES = ("natural","pay-latest","hold-latest","pay-initial","hold-initial")
N = 32


def scores(actor, f, ids, masks):
    ff,ii=core.d.public(f,ids)
    hero=ids[:,L.C["hero"][0]:L.C["powers"][1]].astype(np.int32)
    with torch.inference_mode():
        return actor(*(torch.from_numpy(v) for v in (ff,ii,masks,hero))).numpy()


def play(engine,field,latest,initial,key,role,natural=None):
    env=engine.BatchEnv(N,seed=key,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=2)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    filt=c.action_filter(core.p.filter_spec(),env.n_slots)
    assigned=np.random.default_rng([key,719]).permutation(np.arange(N))%2
    live=np.ones(N,bool)
    rows=[dict(native_seed=c.orjson.loads(env.save(i))["game"]["seed"],cohort=("pay" if g==0 else "buy"),
               root=None,actions=[],upgrades=[],end_turn=[],restricted_choices=0) for i,g in enumerate(assigned)]
    physical=0
    for step in range(1,4001):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            lanes=own//8
            f,ids=obs["features"][own],obs["cards"][own]
            masks=filt.apply(f,obs["action_mask"][own],own)
            logits=scores(latest,f,ids,masks)
            if role.endswith("initial"):
                switched=np.array([rows[i]["root"] is not None for i in lanes])
                if switched.any():
                    logits[switched]=scores(initial,f[switched],ids[switched],masks[switched])
            chose=logits.argmax(1)
            nonpay=logits.copy()
            nonpay[:,L.A_UPGRADE]=-np.inf
            second=nonpay.argmax(1)
            for j,lane in enumerate(lanes):
                row=rows[lane];k=len(row["actions"]);x=f[j];mask=masks[j]
                turn,tier,price,gold=[int(round(scale*float(x[z]))) for scale,z in ((20,0),(6,10),(10,11),(10,7))]
                proposed=int(chose[j]);alternative=int(second[j])
                opened=False
                allow_open=True
                prefix_action=None
                if natural is not None and row["root"] is None:
                    original=natural[lane]
                    if original["native_seed"]!=row["native_seed"] or k>=len(original["actions"]):
                        raise ValueError("Shadow prefix did not restore the original opening")
                    target=original["root"]
                    allow_open=target is not None and target["index"]==k
                    if not allow_open:
                        prefix_action=original["actions"][k]
                if (allow_open and row["root"] is None and 4<=turn<=8 and x[L.F["pending"][0]]>0 and
                    0<price<=gold and mask[L.A_UPGRADE] and L.A_BUY<=alternative<L.A_SELL and
                    proposed==(L.A_UPGRADE if row["cohort"]=="pay" else alternative)):
                    slot=alternative-L.A_BUY
                    item=x[slice(*L.F["shop"])].reshape(8,L.ITEM_F)[slot]
                    cost=int(round(5*float(item[2])))
                    if item[0]>0 and item[1]>0 and 0<cost<=gold and mask[alternative]:
                        row["root"]=dict(index=k,turn=turn,tier=tier,gold=gold,fee=price,
                            ordinary=proposed,purchase=alternative,purchase_cost=cost,
                            offered_card=int(ids[j,L.C["shop"][0]+slot]),both_affordable=(cost+price<=gold),
                            visible=[c.array_sha(t) for t in (x,ids[j],mask)])
                        opened=True
                if natural is not None and allow_open and row["root"] is None:
                    raise ValueError("Frozen opportunity missing from the shared prefix")
                if natural is not None and opened and row["root"]!=natural[lane]["root"]:
                    raise ValueError("Frozen root input or proposed comparison differs")
                root=row["root"]
                a=proposed if prefix_action is None else prefix_action
                if opened and role!="natural":
                    a=L.A_UPGRADE if role.startswith("pay") else root["purchase"]
                elif (root is not None and role.startswith("hold") and root["turn"]==turn and
                      proposed==L.A_UPGRADE and price>0):
                    if mask.sum()<2 or not mask[alternative]:
                        raise ValueError("No legal action for the deferred investment")
                    a=alternative
                    row["restricted_choices"]+=1
                if not mask[a]:
                    raise ValueError("Intervention outside filtered native action set")
                if a==L.A_UPGRADE:
                    row["upgrades"].append(dict(decision=k,turn=turn,from_tier=tier,price=price))
                if a==L.A_END:
                    board=x[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
                    row["end_turn"].append(dict(turn=turn,tier=tier,size=int(board[:,0].sum()),
                        total_atk_hp=int(round(10*board[:,1:3].sum()))))
                chose[j]=a;row["actions"].append(a)
            moves[own]=chose;filt.record(own,chose)
        physical+=int(live.sum())
        stopped,info=c.step(env,live,moves,obs)
        for i in stopped:
            rows[i].update(placement=int(info["placement"][i*8]),sources=seats.exposures[i])
        if not live.any():
            if not all(g["sources"] and g["placement"] in range(1,9) for g in rows):
                raise ValueError("Missing sourced terminal")
            return dict(rows=rows,physical_steps=physical,batches=step)
    raise ValueError("Native trial guard reached")


def summary(runs):
    core.source_parity(runs)
    arms={k:sum(v,[]) for k,v in runs.items()}
    natural=arms["natural"]
    if len(natural)!=256 or len({g["native_seed"] for g in natural})!=256:
        raise ValueError("Wrong normal start denominator")
    for role,games in arms.items():
        for ref,g in zip(natural,games,strict=True):
            z=ref["root"]
            if (g["native_seed"],g["root"],g["cohort"])!=(ref["native_seed"],z,ref["cohort"]):
                raise ValueError("Treatment changed prospective root")
            end=z["index"] if z else len(ref["actions"])
            if g["actions"][:end]!=ref["actions"][:end]:
                raise ValueError("Preassignment prefix changed")
            if not z:
                if g["actions"]!=ref["actions"] or g["placement"]!=ref["placement"]:
                    raise ValueError("Unexposed episode changed")
            elif role!="natural":
                if g["actions"][end]!=(L.A_UPGRADE if role.startswith("pay") else z["purchase"]):
                    raise ValueError("Wrong shared first action")
                if role.startswith("hold") and any(u["price"]>0 and u["turn"]==z["turn"] and
                                                    u["decision"]>=end for u in g["upgrades"]):
                    raise ValueError("Paid investment during lockout")
    contrasts={"pay_vs_hold_latest":("pay-latest","hold-latest"),
               "pay_vs_hold_initial":("pay-initial","hold-initial"),
               "latest_vs_initial_after_pay":("pay-latest","pay-initial"),
               "latest_vs_initial_after_buy":("hold-latest","hold-initial")}
    result={}
    for cohort in ("pay","buy"):
        assigned=[j for j,g in enumerate(natural) if g["cohort"]==cohort]
        ix=[j for j in assigned if natural[j]["root"]]
        estimates={}
        for label,(cand,ctrl) in contrasts.items():
            def paired(indices):
                a=[[arms[cand][j] for j in indices]];b=[[arms[ctrl][j] for j in indices]]
                return r.compare.interval(r.compare.compare(a,b,False)) if indices else None
            estimates[label]=dict(exposed=paired(ix),all_assigned=paired(assigned))
        result[cohort]=dict(assigned=len(assigned),eligible=len(ix),
            enough_for_directional_read=len(ix)>=32,
            eligible_origins=[natural[j]["native_seed"] for j in ix],
            economically_exclusive=sum(not natural[j]["root"]["both_affordable"] for j in ix),
            by_arm={k:mix.dev.score([v[j] for j in ix]) for k,v in arms.items()} if ix else {},
            forced_upgrades={k:(len(ix) if k.startswith("pay-") else 0) for k in arms},
            subsequent_voluntary_paid={k:sum(u["price"]>0 and u["decision"]>v[j]["root"]["index"]
                for j in ix for u in v[j]["upgrades"]) for k,v in arms.items()},
            contrasts=estimates)
    return result


def register_original(checkpoints):
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)), start=KEYS, block=N,
        ckpt=checkpoints,cohorts=["natural-pay","natural-minion-buy"],arms=ROLES,
        initial=mix.read(core.OUT/"student-lock.json"),model_evaluation=r.train.sha(core.OUT/"online/screen-064.json"),
        question="Development diagnosis at fixed update 64: for genuinely reached opportunities where a legal cash-paid shop minion and a positive-cost upgrade compete, does paying beat holding when the current policy prefers each? Does the trained controller improve continuation after the identical forced choice?",
        design="Eight fresh blocks of 32 ordinary native starts per seed, all seven unscaled training-bank opponents, same draws by root across all arms. Assign exactly 16 pay-seeking and 16 buy-seeking origins per block before play. Take first T4..8 ordinary decision where upgrade is legal at positive fee, the best nonupgrade is a legal minion buy with positive posted gold price within current gold, and the greedy policy matches its preassigned action type. Keep nonexclusive affordability and identify it. No search, replay outcome or value screening. One root per hall; report all assigned and all eligible, including never reached. 5 arms share the ordinary prefix. Pay or buy starts identically under both continuations; hold excludes subsequent positive-cost upgrades through current turn, free and passive progression preserved. Normal role always acts freely. Initial vs latest continuation switches after the intervention and acts through terminal. Opportunity qualification and divergence are decided only from current owner-visible information.",
        inference="Report each training seed and naturally preferred action separately. Primary index = mean hold rank minus pay rank under the current controller on every eligible root. Postpay controller gain = initial minus latest rank. Raw ranks, first/top4/eighth and paired origin-resampled descriptive 95% intervals. At least 32 exposed roots per stratum/seed for a directional reading. Fixed-bank conditional diagnostic, not novel human sources, hard labels, population CIs or a formal promotion. Original/matched study and sealed gates unchanged."))
def common_prefix(reference,other):
    for a,b in zip(reference,other,strict=True):
        z=a["root"]
        end=z["index"] if z else len(a["actions"])
        if a["native_seed"]!=b["native_seed"] or b["root"]!=z or a["actions"][:end]!=b["actions"][:end]:
            return False
        if not z and (a["actions"]!=b["actions"] or a["placement"]!=b["placement"]):
            return False
    return True


def main(mode):
    checkpoints={s:mix.read(core.OUT/str(s)/"online-064.json")["checkpoint"] for s in core.KEYS}
    if not (OUT/"protocol.json").exists():
        register_original(checkpoints)
    old=mix.read(OUT/"protocol.json")
    if old["ckpt"]!={str(s):v for s,v in checkpoints.items()} or tuple(old["start"])!=KEYS:
        raise ValueError("Original keys or fixed endpoint changed")
    store.freeze(OUT/"common-prefix-protocol.json",dict(driver=r.train.sha(Path(__file__)),
        original=r.train.sha(OUT/"protocol.json"),original_code="e07daf35",
        trigger="The first 40 blocks stopped at prefix checking before outcomes were aggregated. In native block 241735256 lane 22, an unexposed trajectory accepted hand action 110 vs 102 at offset 228 when other batch lanes diverged. The potential root was absent in all roles. Source of numerical or scheduling difference not established.",
        repair="Record the unmodified policy first. Until each prospective intervention, submit that exact previously accepted prefix; if the origin has no eligible decision, keep its complete unmodified action sequence. Recompute and require equal current owner observation, card IDs, mask hashes, natural and alternate proposal at every actual root; no downstream observation is a policy input. Reuse existing tapes only if their entire shared prefix/root and every unexposed outcome already match. For failed tapes replay all 32 lanes of the role and save separately, retaining originals. All 256 origins and fees/arms/metrics unchanged. Log reused and recomputed tape hashes."))
    if mode=="register":
        return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),core.p.replay.recover.deferred_opponent_discover():
        engine,bank,cat,_,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        store.freeze(OUT/"field.json",dict(bank=ref["replay_banks"]["warmstart"],native=engine.build_info()["source_hash"],
                     filter=core.p.FILTER))
        results={};provenance={}
        for s in core.KEYS:
            latest,_=core.restore(cat,s,64);initial,_=core.restore(cat,s,0)
            fixture=OUT/f"fixture-{s}.json"
            if not fixture.exists():
                refrows=core.play(engine,field,latest,KEYS[0]-64,N,False,s)[0]
                tested=play(engine,field,latest,initial,KEYS[0]-64,"natural")["rows"]
                fields=("native_seed","actions","upgrades","end_turn","placement","sources")
                if any(any(x[k]!=y[k] for k in fields) for x,y in zip(refrows,tested,strict=True)):
                    raise ValueError("Natural actor not equivalent to frozen deployment")
                store.freeze(fixture,dict(key=KEYS[0]-64,identical_full_games=N,fields=fields))
            runs={role:[] for role in ROLES}
            for key in KEYS:
                natural=None
                for role in ROLES:
                    if core.paused():
                        return
                    path=OUT/str(s)/role/f"{key}.json.gz"
                    version="original-v1" if s==19001 else "shared-prefix"
                    if path.exists():
                        rows=c.read_gz(path)["rows"]
                        if natural is not None and not common_prefix(natural,rows):
                            original_hash=r.train.sha(path)
                            path=OUT/"common-prefix-repair"/str(s)/role/path.name
                            version="recomputed_from_"+original_hash
                    else:
                        version="shared-prefix"
                    if not path.exists():
                        c.gzip_write(path,play(engine,field,latest,initial,key,role,natural))
                    rows=c.read_gz(path)["rows"]
                    if natural is not None and not common_prefix(natural,rows):
                        raise ValueError("Exact common prefix repair failed")
                    provenance[f"{s}/{key}/{role}"]=dict(path=path.relative_to(OUT).as_posix(),
                                                         sha256=r.train.sha(path),version=version)
                    runs[role].append(rows)
                    if role=="natural":
                        natural=rows
            results[s]=summary(runs)
        store.freeze(OUT/"tapes.json",provenance)
        store.freeze(OUT/"results.json",dict(by_seed=results,scheduled_physical_games=2*len(ROLES)*N*len(KEYS),
                     extra_recovery_games=N*sum(v["version"].startswith("recomputed_from_") for v in provenance.values()),
                     fixture_games=4*N,
                     tapes=r.train.sha(OUT/"tapes.json"),
                     scope="Current compact operator at update 64; descriptive development intervention."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    main(cli.parse_args().mode)
