"""Train a multi-turn economy on the actual Blood Gem stats retained on one's own native warband."""
import argparse
import math
from pathlib import Path
from unittest.mock import patch

import measure_early_scaling37 as evidence

fit, train, base, study = evidence.fit, evidence.train, evidence.base, evidence.study
c, np, torch, mix, L, r, store = fit.c, fit.np, fit.torch, fit.mix, fit.L, fit.r, fit.store
OUT = fit.OUT.parent / "gem-economy-v1"
RUN = fit.RUN.parent / OUT.name
START, PRACTICE, END = 96, 64, 128
SEEDS = {19001: 731_735_037, 29003: 741_735_037}
TURNS = (8, 10, 12)
ROLES = ("rank", "practice")


class Economy(torch.nn.Module):
    def __init__(self, original, cat):
        super().__init__()
        self.original = original
        kinds = torch.zeros(max(cat.cards) + 1, 3)
        for code, card in cat.cards.items():
            word = card["id"].removesuffix("_G")
            kinds[code] = torch.tensor([word in evidence.PRODUCERS["gem"], word in evidence.OUTLETS["gem"],
                                        word.startswith("BG20_GEM")])
        self.register_buffer("kinds", kinds)
        self.weights = torch.nn.Sequential(torch.nn.Linear(19, 32), torch.nn.SiLU(), torch.nn.Linear(32, 12))
        torch.nn.init.zeros_(self.weights[-1].weight)
        torch.nn.init.zeros_(self.weights[-1].bias)

    # Reuse the existing order potential and its exact card and printed embeddings.
    @property
    def unit(self):
        return self.original.unit

    @property
    def printed(self):
        return self.original.printed

    @property
    def card(self):
        return self.original.card

    def value(self, f):
        return self.original.value(f[:, :-1])

    def forward(self, f, ids, mask, hero):
        latent, visible = f[:, -1], f[:, :-1]
        z = self.original(visible, ids, mask, hero)
        def tags(zone):
            a, b = L.C[zone]
            return self.kinds[ids[:, a-L.C["board"][0]:b-L.C["board"][0]].long()]
        board, hand, shop, options = (tags(k) for k in ("board","hand","shop","choice"))
        stats = visible[:, slice(*L.F["board"])].reshape(-1, L.N_BOARD, L.MINION_F)
        body = stats[:, :, 1:3].sum(2)
        occupied = stats[:, :, 0] > 0
        useful_hand = hand.any(2).any(1) & occupied.all(1)
        globals_ = visible[:, [0,5,6,7,10,11,31,32]]
        context = torch.cat((globals_, board.sum(1), hand.sum(1), shop.sum(1),
                             occupied.sum(1, keepdim=True)/7, body.sum(1, keepdim=True)), 1)
        weight = 4 * torch.tanh(self.weights(torch.asinh(context)) / 4)
        def dot(rows, w):
            return (rows * w[:, None, :]).sum(2)
        acquire = weight[:, :3] + latent[:, None]
        use = weight[:, 3:6] + latent[:, None]
        keep = weight[:, 6:9] - .65*latent[:, None]
        strength = body.masked_fill(~occupied, 1e5)
        weakest = (strength == strength.min(1,keepdim=True).values) & occupied
        make_room = ((weight[:,9] + .85*latent)*useful_hand)[:,None] * weakest
        sale = dot(board, keep) + make_room
        active = ((board*weight[:,10,None,None]).sum(2) + latent[:,None]*board.any(2))
        choose = dot(options, acquire)
        have_gem = hand[:, :, 2].any(1)
        # The parent's target selection still scores each concrete legal target.
        # Adding a shared logit only to legal option responses can compete with cancel.
        choose = choose + (weight[:,11] * have_gem)[:, None]
        delta = torch.zeros_like(z)
        delta[:, L.A_BUY:L.A_SELL] = dot(shop, acquire)
        delta[:, L.A_SELL:L.A_ACTIVATE] = sale
        delta[:, L.A_ACTIVATE:L.A_CHOOSE] = active
        delta[:, L.A_CHOOSE:L.A_PLAY] = choose
        delta[:, L.A_PLAY:L.A_MAGNETIZE] = dot(hand, use).repeat_interleave(L.N_POS, dim=1)
        return (z + delta).masked_fill(~mask, -1e9)


def receipt(seed, role, i):
    return OUT / str(seed) / role / f"update-{i:03}.json"


def restore(cat, seed, role, i):
    model, opt = fit.restore(cat, seed, START)
    torch.manual_seed(seed + 73641)
    model.actor.actor = Economy(model.actor.actor, cat)
    opt.add_param_group(dict(params=model.actor.actor.weights.parameters(), lr=.0007))
    if i:
        ref = mix.read(receipt(seed, role, i))["checkpoint"]
        path = Path(ref["path"])
        r.train.old.expect_sha(path, ref["sha256"])
        z = torch.load(path, map_location="cpu", weights_only=True)
        if (z["seed"], z["role"], z["i"], z["next"], z["native"]) != (
                seed, role, i, SEEDS[seed]+128*(i+1), study.repair.NEW):
            raise ValueError("Wrong gem-policy recovery")
        model.load_state_dict(z["model"])
        opt.load_state_dict(z["opt"])
    return model, opt


def play(field, model, seed, key, mode, training_bias=True):
    observe, project = c.observation, base.d.public
    lanes = np.empty(0, int)
    shift = np.zeros(32, np.float32)
    if mode == "sample" and training_bias:
        shift = np.random.default_rng([seed, key, 37403]).permutation(np.repeat([0., 2.5], 16)).astype(np.float32)
    marks = [{} for _ in range(32)]
    def marked(env, seats, live):
        nonlocal lanes
        obs, own, moves = observe(env, seats, live)
        lanes = own // 8
        turns = (20*obs["features"][own, 0]).round().astype(int)
        for j in np.flatnonzero(np.isin(turns, TURNS)):
            h, t = int(lanes[j]), int(turns[j])
            if str(t) in marks[h]:
                continue
            p = c.orjson.loads(env.save(h))["game"]["players"][0]
            b, v = p["board"], p["stats"]
            if not np.allclose(obs["features"][own[j],31:33]*5, [v["gem_atk"], v["gem_hp"]], atol=.001):
                raise ValueError("Owner bonus fields differ from deployment observation")
            assigned = sum(m["gem_atk"] + m["gem_hp"] for m in b)
            bonus = v["gem_atk"] + v["gem_hp"]
            marks[h][str(t)] = dict(assigned=assigned, gems=sum(m["gems"] for m in b), extra=bonus,
                body=sum(m["atk"]+m["hp"] for m in b), tier=p["tier"],
                score=min(1., math.log1p(max(0,assigned))/math.log(65))*min(1.,max(0,bonus)/2))
        return obs, own, moves
    def public(f, ids):
        ff, ii = project(f, ids)
        return np.column_stack((ff, shift[lanes])), ii
    with patch.object(c,"observation",marked), patch.object(base.d,"public",public):
        rows, cost, data = fit.play(field, model, seed, key, mode)
    for row, mark, exposure in zip(rows, marks, shift, strict=True):
        row.update(gem_landmarks=mark, gem_exploration=float(exposure))
    return rows, cost, data


def rewards(rows):
    return np.array([[g["gem_landmarks"].get(str(t), {}).get("score", 0.) for t in TURNS] for g in rows])


def reinforce(data, rows):
    # Independent other lanes at the same preassigned exploration strength provide a baseline.
    score = rewards(rows)
    delta = np.zeros_like(score)
    shifts = np.array([g["gem_exploration"] for g in rows])
    for value in np.unique(shifts):
        take = shifts == value
        values = score[take]
        delta[take] = values - (values.sum(0) - values)/(len(values)-1)
    turns, lanes = data["turn"].numpy(), data["lane"].numpy()
    remaining = np.array(TURNS)[None, :] - turns[:, None]
    reward = .50 * np.sum(delta[lanes]*(remaining > 0)*(.94 ** np.maximum(remaining-1, 0)), axis=1)/len(TURNS)
    data["adv"] += torch.from_numpy(reward.astype(np.float32))
    return float(np.abs(reward).mean())


def protocol():
    ev = evidence.OUT / "results.json"
    if not mix.read(ev)["available"]["gem"]:
        raise ValueError("Real affordable source and outlet evidence did not qualify")
    store.freeze(OUT / "protocol.json",dict(code=r.train.sha(Path(__file__)), evidence=r.train.sha(ev),
        original=r.train.sha(fit.OUT / "protocol.json"), native=study.repair.NEW, seeds=SEEDS,
        starts={s:mix.read(fit.receipt(s,START))["checkpoint"] for s in SEEDS},
        practice_updates=PRACTICE, total_updates=END, origins_per_update=32, roles=ROLES,
        task="In the first 512 ordinary sequential-payment starts per seed, natural affordable producer and later "
        "outlet combinations were routinely available. Test practicing the construction AND conversion of persistent "
        "Blood Gem bonuses. Gem payload on the living board has an actual native counter; Tavern-spell beneficiaries "
        "lack an equivalent generic provenance counter. This run selects gems on measurement grounds.",
        control="Both arms start at the same prespecified sequential-payment update 96, retain normal source seats, "
        "all native prices/choices, optimizer and upstream gradient. Same contextual learnable acquisition/play/sale/"
        "activation/response scores and opening seeds. Both use an independently randomized 0 or +2.5 persistent "
        "gem exploration logit on half the openings in the first 64 updates. The same ordinary payment sampler in "
        "both arms retains the existing coherent early-payment exploration. Both gem exploration and bonus credit "
        "are removed after update 64. Neutral exploration for greedy deployment at all times.",
        reward="Both receive raw native rank utility with the existing first-place premium. PRACTICE alone, for the "
        "first 64 updates, adds centered training-only score from the first owned native decision on T8,10,12. "
        "score=min(1,log(1+own living board gem attack+health)/log(65))*min(1,own permanent gem extra/2). Dead "
        "or absent landmarks score zero. Earlier turns only, .94 per preceding turn, total normalized weight .50. "
        "Leave-one-other-origin-out mean in each preassigned gem shift stratum. Full underlying rank labels and "
        "ordinary public critic target unchanged. Both arms then 64 raw-rank updates. No gem count or private "
        "snapshot enters deployed action scoring. Real cost, real shop and real living board, no injected cards.",
        tests="Before fitting each seed reproduce inherited neutral greedy trace/placements/sources on 32 normal "
        "starts. Both arms match stochastic probabilities/actions at initialization. Two blocks of 32 need at "
        "least four real joint bonus-and-assigned-gem openings per seed and nonzero differentiable economic head.",
        screen="At update 64 report mechanism descriptively without selecting weight. Lock 128 per arm/seed. On "
        "256 shared fresh ordinary training-library openings compare practice, matched rank, inherited 96. Both "
        "seeds must beat both controls in raw rank, equal gain vs rank >=.10 lower paired 95% >0, >=16 actual "
        "higher-tier bought & fielded after autonomous payment each, minimum one first per seed, increased achieved "
        "gem score per origin vs rank in both, top4/eighth no worse by >.02 vs rank each. No claim of optimal "
        "payment or formal promotion. Preassign keys 751735037+64*j for j=0..7. No sealed data."))


def fixture(field, cat):
    dst = OUT / "engineering.json"
    if dst.exists():
        return mix.read(dst)["passed"]
    verified = {}
    for seed in SEEDS:
        model, _ = restore(cat,seed,"rank",0)
        twin, _ = restore(cat,seed,"practice",0)
        started, _ = fit.restore(cat,seed,START)
        key = SEEDS[seed] + 48
        prior = fit.play(field,started,seed,key,"learned")[0]
        same = play(field,model,seed,key,"learned")[0]
        if any(any(g[k] != h[k] for k in ("native_seed","actions","sources","placement")) for g,h in zip(prior,same,strict=True)):
            raise ValueError("Skill scaffold changed initial neutral policy")
        rows = []
        gradients = []
        for b in (key, key+32):
            group, _, data = play(field,model,seed,b,"sample")
            if b == key:
                copied, _, other = play(field,twin,seed,b,"sample")
                if group != copied or not torch.equal(data["lp"],other["lp"]):
                    raise ValueError("The two practice arms differ before optimization")
            rows.extend(group)
            ix = torch.where((data["action"]>=L.A_BUY)&(data["action"]<L.A_SELL))[0][:256]
            model.zero_grad(set_to_none=True)
            logits = model(*(data[k][ix] for k in ("f","ids","mask","hero"))).log_softmax(1)
            logits[torch.arange(len(ix)),data["action"][ix]].mean().backward()
            gradients.append(float(model.actor.actor.weights[-1].weight.grad.norm()))
        joint = int((rewards(rows).max(1)>0).sum())
        if not all(np.isfinite(gradients)) or not max(gradients)>0:
            raise ValueError("No gradient reaches public economic head")
        verified[seed]=dict(initial_greedy=32, matched_stochastic=32, sampled=64, joint=joint, gradients=gradients)
    passed = all(v["joint"]>=4 for v in verified.values())
    store.freeze(dst, dict(seeds=verified,passed=passed))
    return passed


def run():
    field, cat, _, _ = study.inputs()
    if not fixture(field,cat):
        store.freeze(OUT/"retired.json",dict(reason="Insufficient naturally realized gem practice in qualification"))
        return
    models = {}
    for i in range(1, END+1):
        for seed in SEEDS:
            for role in ROLES:
                if base.paused():
                    return
                dest = receipt(seed,role,i)
                if dest.exists():
                    continue
                if (seed,role) not in models:
                    models[seed,role] = restore(cat,seed,role,i-1)
                model, opt = models[seed,role]
                key = SEEDS[seed] + i*128
                rows, cost, data = play(field, model, seed, key, "sample", training_bias=i<=PRACTICE)
                extra = reinforce(data,rows) if role=="practice" and i<=PRACTICE else 0.
                metrics = base.update(model,opt,data,key,32)
                del data
                path = RUN/str(seed)/role/f"update-{i:03}.pt"
                store.durable(path,lambda fd:torch.save(dict(seed=seed,i=i,role=role,native=study.repair.NEW,
                    next=key+128,model=model.state_dict(),opt=opt.state_dict()),fd))
                tape = path.with_suffix(".json.gz")
                digest = c.gzip_write(tape,rows)
                store.freeze(dest,dict(i=i,seed=seed,role=role,key=key,cost=cost,metrics=metrics,extra=extra,
                    achieved=rewards(rows).mean(0).tolist(), absolute=mix.dev.score(rows),
                    tape=dict(path=str(tape),sha256=digest),checkpoint=dict(path=str(path),sha256=r.train.sha(path))))
                print(seed,role,i,metrics["decisions"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(receipt(s,role,END))["checkpoint"] for s in SEEDS for role in ROLES})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","train"))
    mode=cli.parse_args().mode
    protocol()
    if mode=="train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
            run()
