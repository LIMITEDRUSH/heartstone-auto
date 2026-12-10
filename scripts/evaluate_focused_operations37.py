"""Paired train-field development evaluation of autonomous focused-operations checkpoints."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

import evaluate_firestone_human_route37 as native
import evaluate_post_triple37 as prior
import report_post_triple37 as analysis
from evaluate_triple_upgrade37 import REWARD, own_minions


c, fnd, routes, L, np = prior.c, prior.fnd, prior.routes, prior.L, prior.np
BASE = prior.OUT.parents[1]/"focused-operations-ab-v1"
OUT = BASE/"development"
RUNS = Path.home()/".local/share/heartstone-37.2/runs/focused-operations-ab-v1"
SEEDS = (19001, 29003)
COLD = {19001:2_120_000_000, 29003:2_121_000_000}
FOCUSED = {19001:2_110_000_000, 29003:2_111_000_000}
FAMILIES = ("post_upgrade", "post_triple", "protected_transition")
MILESTONES = (500_000, 1_000_000, 2_000_000)
POLICIES = ("parent","A","B")
COLD_COUNT, PER_FAMILY, BATCH = 256, 16, 32
sha = routes.store.FINGERPRINT


def infer(model, obs, own, filt, device):
    return (c.policy_scores if device=="cuda" else native.cpu_scores)(model, obs, own, filt)


def weights(arm, seed, added, parents):
    if arm=="parent":
        return parents[seed]
    total = 6_000_000 + added
    folder = RUNS/arm/f"seed-{seed}"
    wt, local = folder/f"policy-{total}.pt", folder/f"milestone-{total}.json"
    public = BASE/f"{arm}-{seed}-{added}.json"
    evidence = routes.read(local)
    if (evidence["arm"] != arm or evidence["seed"] != seed or evidence["added_ppo"] != added
            or evidence["cumulative_ppo"] != total or evidence["parent_sha256"] != parents[seed][1]
            or evidence["policy_sha256"] != sha(wt) or evidence["optimizer_steps"] <= 0):
        raise ValueError(f"Milestone identity/weights mismatch: {arm}/{seed}/{added}")
    released = routes.read(public)
    import train_focused_operations37 as trainer
    spec = routes.read(BASE/"training-protocol.json")
    if (released != evidence or trainer.old.hash_json([spec,arm,seed]) != evidence["identity"]
            or evidence["exported_policy_bias"] != 0):
        raise ValueError("Milestone public and local receipts disagree")
    return wt, evidence["policy_sha256"]


def root_hashes(f, cards, effective, raw):
    return dict(feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
                effective_mask_sha256=c.array_sha(effective), native_mask_sha256=c.array_sha(raw))


def cold_capture(engine, bank, model, seed, *, count=COLD_COUNT, start=None):
    base = COLD[seed] if start is None else start
    env = fnd.env_at(engine, count, base)
    seats = c.MappedSeats(env, bank, list(range(count)), [base]*count)
    filt = c.action_filter(model, env.n_slots)
    obs, own, _ = c.observation(env, seats, np.ones(count, bool))
    if list(own) != list(np.arange(count)*c.WIDTH):
        raise ValueError("Cold-start capture requires every original first learner decision")
    effective = filt.apply(obs["features"][own], obs["action_mask"][own], own)
    roots, archive = [], {}
    for hall,slot in enumerate(own):
        sample, digest = fnd.snapshot_payload(env, hall, filt, seats)
        g = sample["native"]["game"]
        if sample["native"]["index"] or any(p["previous_warband"] for p in g["players"]):
            raise ValueError("Cold development capture did not start in a new native lobby")
        ident = f"cold.{seed}.{hall:03}"
        root = dict(id=ident, family="normal", seed=seed, hall=hall, native_seed=g["seed"], turn=g["turn"],
                    state_sha256=digest, **root_hashes(obs["features"][slot],obs["cards"][slot],effective[hall],
                                                       obs["action_mask"][slot]))
        archive[ident] = sample
        roots.append(root)
    expected = c.direct.audit.episode_seeds(base,count,count)
    if {r["native_seed"] for r in roots} != expected:
        raise ValueError("Wrong native lobby IDs on cold development schedule")
    return dict(items=roots, states=archive, all_native_seeds=sorted(expected), availability={"normal":count})


def golden_candidates(p):
    return {(m["eid"],m["card"]) for m in own_minions(p) if m["golden"]}


def triples_before(env,lane,card,idx):
    p = c.orjson.loads(env.save(lane))["game"]["players"][0]
    slot = p["shop"][idx]
    m = slot["item"].get("Minion")
    if (not m or m["golden"] or m["card"]+1 != card or
            sum(not unit["golden"] and unit["card"]==card-1 for unit in own_minions(p))!=2):
        return None
    return golden_candidates(p)


def make_row(root, arm, weight):
    return dict(id=root["id"], family=root["family"], seed=root["seed"], native_seed=root["native_seed"],
                root_sha256=root["state_sha256"], policy=arm, policy_sha256=weight, legal_actions=0,
                illegal=0, rejected=0, first_action=None, upgrades=[], triples=[], rewards_played=[],
                post_upgrade=Counter(), post_triple=Counter(), opening=Counter(), end_turn=[],
                original_offer_bought=[], original_offer_fielded=[], original_golden_fielded=[],turns=[])


def tally(metrics, kind, cost):
    metrics["decisions"] += 1
    metrics[kind] += 1
    if kind in ("minion_buy","spell_buy"):
        metrics["buy_price_total"] += cost


def rollout(engine, model, bank, catalog, metas, archive, arm, weight, device):
    seals = [fnd.fork.rerandomized_data(archive[m["id"]],m,0) for m in metas]
    env = fnd.env_at(engine,len(metas),2_127_000_000)
    seats = c.MappedSeats(env,bank,[s["logical_hall"] for s in seals],[s["sampler_seed"] for s in seals])
    filt = c.action_filter(model,env.n_slots)
    rows, traces = [make_row(m,arm,weight) for m in metas],[[] for _ in metas]
    for lane, (r, s) in enumerate(zip(rows,seals,strict=True)):
        if fnd.fork.install(env,lane,s,seats,filt)!=r["root_sha256"]:
            raise ValueError("Initial external/native state checksum differs before rollout")
    live = np.ones(len(metas),bool)
    last_up = [m["context"]["upgrade"]["turn"] if m["family"]=="post_upgrade" else None for m in metas]
    last_triple = [m["context"]["triple"]["buy_turn"] if m["family"]=="post_triple" else None for m in metas]
    anchor_offers = [{v["shop_sid"]:v["shop_eid"] for v in m["context"]["options"]}
                     if m["family"]=="post_upgrade" else {} for m in metas]
    for _ in range(4000):
        obs, own, actions = c.observation(env,seats,live)
        masks,scores = infer(model,obs,own,filt,device)
        selected = scores.argmax(1)
        actions[own] = selected
        pending_triples = []
        anchor_actions = []
        for j,slot in enumerate(own):
            lane = int(slot)//c.WIDTH
            r, meta, a = rows[lane], metas[lane], int(selected[j])
            f,cards = obs["features"][slot],obs["cards"][slot]
            native_mask = obs["action_mask"][slot]
            if not masks[j,a] or not native_mask[a]:
                raise ValueError("Autonomous action outside effective/native support")
            turn,tier,gold,price = (prior.recruit._int(f[i], n) for i,n in ((0,20),(10,6),(7,10),(11,10)))
            decision = len(traces[lane])
            if not decision:
                actual = root_hashes(f,cards,masks[j],native_mask)
                if any(v!=meta[k] for k,v in actual.items()):
                    raise ValueError(f"Original learner observation or support changed at {meta['id']}")
                r["first_action"] = dict(action=a, turn=turn, tier=tier, gold=gold, upgrade_price=price,
                                         upgrade_legal=bool(masks[j,L.A_UPGRADE]))
            traces[lane].append(a)
            r["turns"].append(turn)
            r["legal_actions"] += 1
            cost,kind = 0,"other"
            if a==L.A_UPGRADE:
                kind = "upgrade"
                r["upgrades"].append(dict(decision=decision,turn=turn,from_tier=tier,price=price))
            elif L.A_BUY<=a<L.A_SELL:
                i = a-L.A_BUY
                shop = prior.recruit._rows(f,"shop")[i]
                kind = "minion_buy" if shop[1] else "spell_buy"
                cost = prior.recruit._int(shop[2],5)
                card = int(prior.recruit._cards(cards,"shop")[i])
                if anchor_offers[lane] and kind=="minion_buy" and turn<=meta["turn"]+1:
                    p = c.orjson.loads(env.save(lane))["game"]["players"][0]
                    src = p["shop"][i]
                    eid = anchor_offers[lane].get(src["sid"])
                    if eid is not None and eid==src["item"]["Minion"]["eid"]:
                        anchor_actions.append((lane,"original_offer_bought",eid,turn,decision))
                if kind=="minion_buy" and card and catalog.cards[card]["golden_id"]:
                    # Any third-copy event requires two visible owned copies in normal hand/board.
                    size = sum(np.count_nonzero(prior.recruit._cards(cards,z)==card) for z in ("board","hand"))
                    if size >= 2:
                        old = triples_before(env,lane,card,i)
                        if old is not None:
                            expected = catalog.by_id[catalog.cards[card]["golden_id"]]["cid"]
                            pending_triples.append((lane,turn,decision,card,expected,old))
            elif L.A_PLAY<=a<L.A_MAGNETIZE:
                i = (a-L.A_PLAY)//L.N_POS
                h = prior.recruit._rows(f,"hand")[i]
                card = int(prior.recruit._cards(cards,"hand")[i])
                kind = "minion_play" if h[1] else "spell_play"
                if card and catalog.cards[card]["id"]==REWARD:
                    r["rewards_played"].append(dict(turn=turn,decision=decision))
                if turn<=meta["turn"]+1 and kind=="minion_play" and (r["original_offer_bought"] or meta["family"]=="post_triple"):
                    p = c.orjson.loads(env.save(lane))["game"]["players"][0]
                    item = p["hand"][p.get("hand_page",0)*L.N_HAND+i]["item"]
                    eid = item.get("Minion",{}).get("eid")
                    if any(x["eid"]==eid for x in r["original_offer_bought"]):
                        anchor_actions.append((lane,"original_offer_fielded",eid,turn,decision))
                    if meta["family"]=="post_triple" and meta["context"]["triple"]["golden_eid"]==eid:
                        anchor_actions.append((lane,"original_golden_fielded",eid,turn,decision))
            elif L.A_MAGNETIZE<=a<L.A_MOVE:
                kind = "magnetize"
            elif L.A_SELL<=a<L.A_ACTIVATE:
                kind = "sell"
            elif a==L.A_REFRESH:
                kind = "refresh"
            elif a==L.A_FREEZE:
                kind = "freeze"
            elif a==L.A_END:
                kind = "end"
                n = int(np.count_nonzero(prior.recruit._cards(cards,"board")))
                board = prior.recruit._rows(f,"board")
                stats = sum(prior.recruit._int(v,10) for unit in board for v in unit[1:3])
                r["end_turn"].append(dict(turn=turn,tier=tier,gold=gold,board_size=n,board_atk_hp=stats))
            if turn <= meta["turn"]+1:
                tally(r["opening"],kind,cost)
            for window, start in (("post_upgrade",last_up[lane]),("post_triple",last_triple[lane])):
                if start is not None and start<=turn<=start+1:
                    tally(r[window],kind,cost)
            if a==L.A_UPGRADE:
                last_up[lane] = turn
        filt.record(own,actions[own])
        done,info = c.step(env,live,actions,obs)
        for lane,kind,eid,turn,d in anchor_actions:
            if lane in done:
                raise ValueError("Operation action unexpectedly shared terminal boundary")
            p = c.orjson.loads(env.save(lane))["game"]["players"][0]
            present = ({h["item"]["Minion"]["eid"] for h in p["hand"] if "Minion" in h["item"]}
                       if kind=="original_offer_bought" else {m["eid"] for m in p["board"]})
            if eid in present:
                rows[lane][kind].append(dict(turn=turn,decision=d,eid=eid))
        for lane,turn,d,card,expected,old in pending_triples:
            if lane in done:
                raise ValueError("Third-copy buy unexpectedly shared a terminal boundary")
            p = c.orjson.loads(env.save(lane))["game"]["players"][0]
            fresh = sorted(e for e,k in golden_candidates(p)-old if k==expected)
            if fresh:
                rows[lane]["triples"].append(dict(decision=d,turn=turn,card=catalog.cards[card]["id"],golden_eids=fresh))
                last_triple[lane] = turn
        for lane in done:
            rows[lane].update(placement=int(info["placement"][lane*c.WIDTH]),actions=traces[lane],
                              trace_sha256=c.sha(c.canonical(traces[lane])))
        if not live.any():
            return rows
    raise ValueError("Incomplete native terminal coverage")


def capture_focused(engine,bank,model,catalog,seed):
    import build_focused_operations37 as build
    tracks = {"upgrade_early":48,"upgrade_deep":56,"triple":96,"transition":64}
    result = build.capture(seed,engine,model,bank,catalog,start=FOCUSED[seed],tracks=tracks,infer=c.policy_scores)
    selected = []
    for family in FAMILIES:
        group = sorted((m for m in result["items"] if m["family"]==family),
                       key=lambda m:fnd.keyed("focused-eval-select-v1",seed,m["native_seed"]))
        if family=="post_upgrade":
            early = [m for m in group if m["track"]=="upgrade_early"][:PER_FAMILY//2]
            deep = [m for m in group if m["track"]=="upgrade_deep"][:PER_FAMILY//2]
            ids = {m["id"] for m in early+deep}
            group = early+deep+[m for m in group if m["id"] not in ids]
        selected.extend(group[:PER_FAMILY])
    picks, metas = {}, []
    for m in selected:
        ident = f"dev.{m['native_seed']}.{m['id']}"
        picks[ident] = result["states"][m["id"]]
        metas.append(dict(m,id=ident,turn=m["root"]["turn"]))
    return dict(items=metas, states=picks, all_native_seeds=result["all_native_seeds"],
                availability=dict(Counter(m["family"] for m in result["items"])), tracks=tracks)


def protocol(foundation):
    import build_focused_operations37 as build
    src = (Path(__file__),Path(build.__file__),Path(prior.__file__),Path(c.__file__),Path(fnd.__file__),
           Path(fnd.fork.__file__),Path(native.__file__),Path(analysis.__file__))
    spec = dict(build=foundation["build"],native=foundation["native"],parent=foundation["weights"],
                bank=foundation["replay_banks"]["warmstart"],milestones=MILESTONES,
                cold=COLD,focus=FOCUSED,cold_per_seed=COLD_COUNT,per_family_per_seed=PER_FAMILY,
                focused_tracks={"upgrade_early":48,"upgrade_deep":56,"triple":96,"transition":64},
                families=FAMILIES,comparison_seeds=SEEDS,policy="unassisted deterministic greedy, original action filter",
                setup="Frozen parent produces separate native families on fresh starts. No manipulation after capture. "
                      "Fixed original RNG, keyed opponent draws, sampler bookkeeping and filter history shared by all policies.",
                capture="One native root per simulated lobby; fixed original first cold decision and disjoint maneuver "
                        "captures. Select roots by native seed hash. Split post-Upgrade capacity equally on early/deep "
                        "where available, fill from remaining observed opportunities.",
                inference="All assigned roots to native terminal, one original future per lobby. Root-paired rank, top4, "
                          "eighth and family behavior. Bootstrap by paired original lobby at fixed seed/family strata. "
                          "Main result is final 2M B-A normal starts; 0.2 places is a reference for practical size. "
                          "Earlier checkpoints, the maneuver families and behavioral outcomes are descriptive diagnostic "
                          "comparisons. Checkpoints and sampling do not adapt to observed results.",
                source_sha256={p.name:sha(p) for p in src})
    p = OUT/"protocol.json"
    routes.store.freeze(p,spec)
    return sha(p)


def root_files(scope,seed):
    return OUT/"roots"/f"{scope}-{seed}.json", OUT/"roots"/f"{scope}-{seed}.json.gz"


def obtain(scope,seed,engine,bank,model,catalog,digest,*,create):
    mp,ap = root_files(scope,seed)
    if not mp.exists() and create:
        result = (cold_capture(engine,bank,model,seed) if scope=="normal" else
                  capture_focused(engine,bank,model,catalog,seed))
        archive = result.pop("states")
        roots = result["items"]
        if (len({m["id"] for m in roots})!=len(roots) or len({m["native_seed"] for m in roots})!=len(roots)
                or set(archive)!={m["id"] for m in roots} or any(m["seed"]!=seed for m in roots)):
            raise ValueError("Duplicate or unpaired maneuver roots")
        expected = (COLD_COUNT if scope=="normal" else sum(result["tracks"].values()))
        base = COLD[seed] if scope=="normal" else FOCUSED[seed]
        if (set(result["all_native_seeds"])!=c.direct.audit.episode_seeds(base,expected,expected)
                or any(m["native_seed"] not in result["all_native_seeds"] for m in roots)):
            raise ValueError("Development field does not match reserved first-episode seeds")
        mp.parent.mkdir(parents=True,exist_ok=True)
        digest_archive = c.gzip_write(ap,archive)
        routes.store.freeze(mp,dict(**result,seed=seed,scope=scope,protocol_sha256=digest,archive_sha256=digest_archive))
    m = routes.read(mp)
    if m["scope"]!=scope or m["seed"]!=seed or m["protocol_sha256"]!=digest or m["archive_sha256"]!=sha(ap):
        raise ValueError("Development roots differ from preceding protocol or archive")
    return m,c.read_gz(ap)


def audit_field(manifests):
    import train_focused_operations37 as train
    groups = {k:set(m["all_native_seeds"]) for k,m in manifests.items()}
    for k,ids in groups.items():
        if any(ids & others for kk,others in groups.items() if k!=kk):
            raise ValueError("Overlapping development capture fields")
        if any(train.scheduled(n) for n in ids):
            raise ValueError("A development source lobby falls inside the scheduled PPO capture domain")
    bank_file = BASE/"root-bank/manifest.json"
    if bank_file.exists():
        train_manifest = routes.read(bank_file)
        def flattened(v):
            if isinstance(v,dict):
                return set().union(*(flattened(x) for x in v.values()))
            return set(v)
        ids = flattened(train_manifest["all_native_seeds"])
        if not ids or any(ids & g for g in groups.values()):
            raise ValueError("Training maneuver capture field overlaps development")
        return dict(train_root_bank_manifest_sha256=sha(bank_file), train_native_seeds=len(ids),
                    development_native_seeds=sum(map(len,groups.values())), overlap=0,
                    planned_ppo_source_seed_overlap=0, schedule_verifier_sha256=sha(Path(train.__file__)))
    return None


def evaluate_arm(engine,bank,catalog,model,metas,archive,scope,seed,arm,added,weight,digest):
    label = "parent" if arm=="parent" else f"{arm}-{added}"
    rows = []
    for offset in range(0,len(metas),BATCH):
        items = metas[offset:offset+BATCH]
        path = OUT/"raw"/scope/str(seed)/label/f"{offset:03}.json.gz"
        receipt = dict(protocol_sha256=digest,policy_sha256=weight,seed=seed,policy=arm,
                       scope=scope,roots=[m["id"] for m in items],rows=len(items))
        raw = routes.replay_shard(path,receipt,lambda:rollout(engine,model,bank,catalog,items,archive,arm,weight,"cuda"))
        for m,r in zip(items,raw,strict=True):
            if (m["id"]!=r["id"] or m["state_sha256"]!=r["root_sha256"] or r["native_seed"]!=m["native_seed"]
                    or r["policy_sha256"]!=weight or r["policy"]!=arm or not 1<=r["placement"]<=8
                    or r["family"]!=m["family"] or r["seed"]!=seed or r["illegal"] or r["rejected"]
                    or len(r["actions"])!=r["legal_actions"] or len(r["turns"])!=r["legal_actions"]
                    or r["trace_sha256"]!=c.sha(c.canonical(r["actions"]))):
                raise ValueError("Paired root or terminal receipt mismatched")
        rows.extend(raw)
    return rows


def behavior(rows):
    counts = Counter()
    summaries = defaultdict(Counter)
    for r in rows:
        n = len(r["upgrades"])
        counts["games"] += 1
        counts["games_autonomous_upgrade"] += n>0
        counts["autonomous_upgrades"] += n
        counts["games_paid_upgrade"] += any(v["price"]>0 for v in r["upgrades"])
        counts["games_free_upgrade"] += any(v["price"]==0 for v in r["upgrades"])
        counts["games_tier3_upgrade"] += any(v["from_tier"]>=2 for v in r["upgrades"])
        counts["games_first_action_upgrade"] += r["first_action"]["action"]==L.A_UPGRADE
        counts["games_first_action_upgrade_legal"] += r["first_action"]["upgrade_legal"]
        counts["games_verified_third_copy_buy"] += bool(r["triples"])
        counts["games_played_triple_reward"] += bool(r["rewards_played"])
        counts["verified_third_copy_buys"] += len(r["triples"])
        counts["games_upgraded_and_verified_third_buy"] += bool(n and r["triples"])
        for k in ("original_offer_bought","original_offer_fielded","original_golden_fielded"):
            counts["games_"+k] += bool(r[k])
        for which in ("opening","post_upgrade","post_triple"):
            summaries[which].update(r[which])
        for when in (0,1):
            e = next((x for x in r["end_turn"] if x["turn"]==r["first_action"]["turn"]+when),None)
            if e:
                label = "end_root_turn" if when==0 else "end_following_turn"
                summaries[label].update(dict(observed=1,board_size=e["board_size"],gold=e["gold"],board_atk_hp=e["board_atk_hp"]))
    return dict(counts=counts,totals=summaries)


def summarize(rows,scope):
    groups = ["normal"] if scope=="normal" else list(FAMILIES)
    table = {(r["seed"],r["family"],r["id"],r["policy"]):r for r in rows}
    if len(table)!=len(rows):
        raise ValueError("Duplicate response from an original lobby")
    cells = {f"{s}.{g}":sorted({i for (ss,gg,i,a) in table if (ss,gg)==(s,g)})
             for s,g in product(SEEDS,groups)}
    if scope=="normal" and any(len(ids)!=COLD_COUNT for ids in cells.values()):
        raise ValueError("Missing prespecified normal-start lobbies")
    result = dict(cells={k:len(v) for k,v in cells.items()},missing_cells=[k for k,v in cells.items() if not v],arms={},comparisons={})
    for arm in POLICIES:
        by_cell = {}
        for s,g in product(SEEDS,groups):
            cell = f"{s}.{g}"
            rr = [table[s,g,i,arm] for i in cells[cell]]
            if not rr:
                by_cell[cell] = None
                continue
            p = np.array([r["placement"] for r in rr])
            by_cell[cell] = dict(n=len(rr),placement=float(p.mean()),top4=float((p<=4).mean()),
                                 eighth=float((p==8).mean()),behavior=behavior(rr))
        result["arms"][arm] = by_cell
    for a,b in (("B","A"),("B","parent"),("A","parent")):
        contrast = f"{a}-minus-{b}"
        metrics = {}
        for label,fn in (("place_improvement",lambda r:-r["placement"]),("top4_rate",lambda r:int(r["placement"]<=4)),
                         ("eighth_rate",lambda r:int(r["placement"]==8)),
                         ("autonomous_upgrade_game_rate",lambda r:int(bool(r["upgrades"]))),
                         ("verified_triple_buy_game_rate",lambda r:int(bool(r["triples"])))):
            vals = {(s,g):[fn(table[s,g,i,a])-fn(table[s,g,i,b]) for i in cells[f"{s}.{g}"]]
                    for s,g in product(SEEDS,groups)}
            def stat(keys, tag):
                vv = [vals[k] for k in keys if vals[k]]
                return analysis.stratified(vv,f"focused-eval.{scope}.{contrast}.{label}.{tag}") if vv else None
            metrics[label] = dict(pooled=stat(vals,"pooled"),
                                  by_seed={str(s):stat([(s,g) for g in groups],s) for s in SEEDS},
                                  by_family={g:stat([(s,g) for s in SEEDS],g) for g in groups},
                                  by_seed_family={f"{s}.{g}":stat([(s,g)],f"{s}.{g}") for s,g in vals})
        result["comparisons"][contrast] = metrics
    return result


def run(mode,added,device):
    routes.torch.set_num_threads(1)
    engine,bank,catalog,parents,foundation = prior.inputs()
    if mode=="smoke":
        model = c.load_policy(parents[SEEDS[0]][0],device)
        start = perf_counter()
        small = cold_capture(engine,bank,model,SEEDS[0],count=2,start=2_126_000_000)
        rows = rollout(engine,model,bank,catalog,small["items"],small["states"],"parent",parents[SEEDS[0]][1],device)
        print(dict(native_terminal=[r["placement"] for r in rows],legal=[r["legal_actions"] for r in rows],
                   elapsed_seconds=round(perf_counter()-start,2)),flush=True)
        return
    if device!="cuda" or (mode=="checkpoint" and added not in MILESTONES):
        raise ValueError("Scientific evaluation requires fixed CUDA inference and a registered checkpoint")
    digest = protocol(foundation)
    manifests,archives = {},{}
    for seed in SEEDS:
        parent_model = c.load_policy(parents[seed][0],device) if mode=="prepare" else None
        for scope in ("normal","focused"):
            manifests[seed,scope],archives[seed,scope] = obtain(scope,seed,engine,bank,parent_model,catalog,digest,create=mode=="prepare")
        del parent_model
    overlap = audit_field(manifests)
    if mode=="prepare":
        print("Development roots", {str(k):len(m["items"]) for k,m in manifests.items()},flush=True)
        return
    if mode=="checkpoint" and overlap is None:
        raise ValueError("Frozen focused-training bank manifest required for development overlap audit")
    all_rows = defaultdict(list)
    policies = ("parent",) if mode=="parent" else POLICIES
    for seed,arm in product(SEEDS,policies):
        path,weight = weights(arm,seed,added,parents)
        model = c.load_policy(path,device)
        for scope in ("normal","focused"):
            rows = evaluate_arm(engine,bank,catalog,model,manifests[seed,scope]["items"],archives[seed,scope],
                                scope,seed,arm,added,weight,digest)
            all_rows[scope].extend(rows)
            print(f"{scope} seed {seed} arm {arm}: {len(rows)} terminal lobbies",flush=True)
        del model
    if mode=="checkpoint":
        report = dict(protocol_sha256=digest, added_ppo=added, seed_overlap=overlap,
                      checkpoints={f"{arm}-{seed}":weights(arm,seed,added,parents)[1] for arm,seed in product(POLICIES,SEEDS)},
                      manifests={f"{seed}-{scope}":sha(root_files(scope,seed)[0]) for seed,scope in manifests},
                      **{scope:summarize(rows,scope) for scope,rows in all_rows.items()})
        routes.store.freeze(OUT/f"checkpoint-{added}.json",report)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("smoke","prepare","parent","checkpoint"))
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--added",type=int,choices=MILESTONES)
    args = cli.parse_args()
    run(args.mode,args.added,args.device)
