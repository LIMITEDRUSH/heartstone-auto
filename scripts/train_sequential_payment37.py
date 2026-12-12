"""Learn several early investment decisions and the subsequent economy jointly from real terminal outcomes."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import train_native_order37 as train

base, study, mix, c, r, store = train.base, train.study, train.mix, train.c, train.r, train.store
np, torch, L = train.np, train.torch, train.L
OUT = train.OUT.parent / "sequential-payment-v1"
RUN = train.RUN.parent / OUT.name
START, END = 64, 256


class PaymentPolicy(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.gate = torch.nn.Sequential(torch.nn.Linear(L.F["board"][0] + 12, 32), torch.nn.Tanh(),
                                        torch.nn.Linear(32, 1))
        torch.nn.init.zeros_(self.gate[-1].weight)
        torch.nn.init.zeros_(self.gate[-1].bias)
        self.decoder = "sample"

    def inputs(self, f, mask):
        board = f[:, slice(*L.F["board"])].reshape(-1, L.N_BOARD, L.MINION_F)
        hand = f[:, slice(*L.F["hand"])].reshape(-1, L.N_HAND, L.ITEM_F)
        shop = f[:, slice(*L.F["shop"])].reshape(-1, L.N_SHOP, L.ITEM_F)
        left = f[:, 7] - f[:, 11]
        affordable = mask[:, L.A_BUY:L.A_SELL] & (shop[:, :, 1] > 0)
        reserve = affordable & (shop[:, :, 2] > 0) & (shop[:, :, 2] * 5 <= left[:, None] * 10 + .001)
        average = board[:, :, 1:3].sum((1, 2)) / board[:, :, 0].sum(1).clamp_min(1)
        status = torch.stack((board[:, :, 0].sum(1) / 7, board[:, :, 1:3].sum((1, 2)) / 10, average,
            hand[:, :, 0].sum(1) / 10, (hand[:, :, 1] > 0).sum(1) / 10, affordable.sum(1) / 8,
            reserve.sum(1) / 8, left, left * f[:, 10], f[:, 0] * f[:, 10],
            (shop[:, :, 10:12].sum(2) * affordable).max(1).values, (board[:, :, 1:3].sum(2)).max(1).values), 1)
        return torch.asinh(torch.cat((f[:, :L.F["board"][0]], status), 1))

    def forward(self, f, ids, mask, hero):
        visible = f[:, :-2]
        original = self.actor(visible, ids, mask, hero)
        idx = torch.where(f[:, -2] > 0)[0]
        if not len(idx):
            return original
        z = original[idx]
        logits = self.gate(self.inputs(visible[idx], mask[idx])).squeeze(1)
        # Initialize hierarchical greedy to the inherited choice in every eligible state.
        sign = (z.argmax(1) == L.A_UPGRADE).float() * 2 - 1
        p = .08 + .84 * (logits + .20 * sign + f[idx, -1]).sigmoid()
        nonpay = z.clone()
        nonpay[:, L.A_UPGRADE] = -1e9
        if self.decoder == "sample":
            gate = nonpay.log_softmax(1) + torch.log1p(-p)[:, None]
            gate[:, L.A_UPGRADE] = p.log()
        elif self.decoder in ("learned", "always", "decline", "base"):
            take = p > .5 if self.decoder == "learned" else (
                sign > 0 if self.decoder == "base" else torch.full_like(p, self.decoder == "always", dtype=torch.bool))
            chosen = torch.where(take, L.A_UPGRADE, nonpay.argmax(1))
            gate = torch.full_like(z, -1e9)
            gate[torch.arange(len(idx)), chosen] = 0
        else:
            raise ValueError("Unknown deployment decoder")
        return torch.index_copy(original, 0, idx, gate)

    def value(self, f):
        return self.actor.value(f[:, :-2])


def receipt(seed, i):
    return OUT / str(seed) / f"update-{i:03}.json"


def restore(cat, seed, i):
    start, opt = train.restore(cat, seed, "whole", START)
    torch.manual_seed(seed + 3746)
    model = PaymentPolicy(start)
    opt.add_param_group(dict(params=model.gate.parameters(), lr=.0008))
    if i > START:
        ck = mix.read(receipt(seed, i))["checkpoint"]
        file = Path(ck["path"])
        r.train.old.expect_sha(file, ck["sha256"])
        z = torch.load(file, map_location="cpu", weights_only=True)
        if (z["seed"], z["i"], z["next_key"], z["native"]) != (seed, i, train.KEYS[seed] + 128*(i+1), study.repair.NEW):
            raise ValueError("Sequential investment restore mismatch")
        model.load_state_dict(z["model"])
        opt.load_state_dict(z["opt"])
    return model, opt


def play(field, model, s, key, mode):
    training = mode == "sample"
    model.decoder = mode
    last, cursor = np.full(32, -1, int), np.zeros(32, int)
    latent = np.zeros(32, dtype=np.float32)
    if training:
        latent = np.random.default_rng([s, key, 7259]).permutation(np.repeat([-1.6, 0., 1.6], [8,16,8])).astype(np.float32)
    events = [[] for _ in range(32)]
    observe, project, native_step = c.observation, base.d.public, c.step
    own = eligible = turns = None
    def tracked(env, seats, live):
        nonlocal own, eligible, turns
        obs, own, moves = observe(env, seats, live)
        f, mask = obs["features"][own], obs["action_mask"][own]
        turns = (20 * f[:, 0]).round().astype(int)
        lanes = own // 8
        eligible = ((turns >= 2) & (turns <= 9) & (turns != last[lanes]) & (f[:, L.F["pending"][0]] > 0)
                    & (f[:, 11] > 0) & mask[:, L.A_UPGRADE] & (mask.sum(1) >= 2))
        last[lanes[eligible]] = turns[eligible]
        return obs, own, moves
    def public(f, ids):
        ff, ii = project(f, ids)
        return np.column_stack((ff, eligible.astype(np.float32), latent[own // 8])), ii
    def checked(env, live, moves, obs):
        for j in np.flatnonzero(eligible):
            slot = int(own[j])
            h = slot // 8
            f = obs["features"][slot]
            events[h].append(dict(index=int(cursor[h]), turn=int(turns[j]), tier=round(float(f[10]) * 6),
                gold=round(float(f[7]) * 10), fee=round(float(f[11]) * 10), action=int(moves[slot])))
        result = native_step(env, live, moves, obs)
        cursor[own // 8] += 1
        return result
    with ExitStack() as stack:
        for obj, name, func in ((c, "observation", tracked), (base.d, "public", public), (c, "step", checked)):
            stack.enter_context(patch.object(obj, name, func))
        rows, cost, data = base.play(study.engine, field, model, key, 32, training, s)
    for h, row in enumerate(rows):
        row.update(gate_events=events[h], training_shift=float(latent[h]))
        if any(row["actions"][e["index"]] != e["action"] for e in events[h]) or len({e["turn"] for e in events[h]}) != len(events[h]):
            raise ValueError("Payment head decisions mismatch native action history")
        paid_indices = {u["decision"] for u in row["upgrades"] if u["price"] > 0}
        if any((e["action"] == L.A_UPGRADE) != (e["index"] in paid_indices) for e in events[h]):
            raise ValueError("Early paid choice was not a genuine positive-price native upgrade")
    return rows, cost, data


def coverage(rows):
    return dict(origins=len(rows), real_gate_menus=sum(len(g["gate_events"]) for g in rows),
        early_actual_payments=sum(e["action"] == L.A_UPGRADE for g in rows for e in g["gate_events"]),
        early_nonpayments=sum(e["action"] != L.A_UPGRADE for g in rows for e in g["gate_events"]),
        tier4_by8=sum(any(b["turn"] <= 8 and b["tier"] >= 4 for b in g["end_turn"]) for g in rows),
        tier5_by10=sum(any(b["turn"] <= 10 and b["tier"] >= 5 for b in g["end_turn"]) for g in rows))


def protocol():
    early = mix.read(train.OUT.parent / "early-investment-suffix-v1/evaluation/results.json")
    if early["conditional"]["continuation_qualifies"]:
        raise ValueError("This design is for failure of single-pivot suffix learning")
    store.freeze(OUT / "protocol.json", dict(driver=r.train.sha(Path(__file__)), native=study.repair.NEW,
        evidence=r.train.sha(train.OUT.parent / "early-investment-suffix-v1/evaluation/results.json"),
        source_field=r.train.sha(c.direct.pilot.DATA / "banks/train.json"),
        baseline={s: mix.read(train.receipt(s, "whole", START))["checkpoint"] for s in train.KEYS},
        start=START, endpoint=END, comparison="ongoing whole native-action PPO, exact same opening keys and budgeted halls",
        hypothesis="At original native PPO updates 1..64, only 2/1967 and 146/1968 T10 ends had reached tier five; "
        "95 of 99 T10 recorded opponent boards were at least tier five. T8 board body was much closer than T10/12. "
        "This is a coverage gap, not a human timing label. Single imposed early tier-one purchases followed by suffix-only "
        "training failed on paired raw ranks. Its intervention decision itself was never reinforced. Here both spending "
        "and holding are sampled and reinforced with full future returns, across multiple consecutive recruitment rounds. "
        "Both director and economic continuation get real policy gradients. No synthetic money, teacher or target tier.",
        design="First regular positive-price affordable upgrade menu in each T2..9. A binary learned owner-state gate "
        "allocates probability between upgrade and the normalized live actor distribution on ALL other legal actions. "
        "Else use ordinary whole-order actor, including any later upgrades. Gold, actual board/shop/hand and prices, "
        "remaining genuine item affordability enter the gate. All legal actions available. New head starts at zero "
        "plus signed .20 inherited greedy margin. During collection only, a pregenerated per-hall +/-1.6 or zero "
        "log-odds shift shared over turns creates multi-investment and multi-hold paths (8/16/8 halls), "
        "p=.08+.84*sigmoid(logit). Shift zero at deployment; hierarchical greedy threshold .5. "
        "Genuine selected native fee and per-turn accepted alternative logged. The exploration shift and initialization "
        "do not demonstrate learned timing. No pay bonus or blocked alternatives. No hidden enemy information.",
        learning="Inherit each native whole-64 weights and AdamW moments. Additional 192x32 normal games per seed with "
        "the same environment, utility, actor learning rate, 2-pass clipped PPO, KL guard and sampler sequence as ongoing "
        "ordinary whole-65..256. Gate lr .0008. At engineering start verify unchanged initial greedy whole trajectories "
        "and that in 64 separate sampled openings per seed at least 6 reach tier four by T8 and 2 reach tier five by T10. "
        "If not, retire the unqualified exploration rather than optimize another low-coverage run. Always track all origins.",
        evaluation="At locked absolute update 256 compare 192 fixed ordinary starts per seed against both original parents "
        "(canonical and native), own matched whole-256 and whole-64. Also decode the trained economic continuation with "
        "always-pay, always-decline, or its own ungated ordinary decoder at those menus, holding all other weights fixed. "
        "Require positive raw rank gains per seed vs all four parents, whole64 and whole256, >=.20 equal-seed over respective "
        "canonical parents, >=1 first and >=16 exact linkable higher-tier deployments after autonomous payment in each "
        "seed. Learned should beat always-pay and always-decline per seed, and joint lower 95% >0 vs its ordinary decoder "
        "before claiming this gate adds timing skill. These preliminary conditions do not replace the formal 40 and 39 "
        "source gates. No sealed data. Record income, tier trajectory, raw rank/first/top4/eighth and operating behavior."))


def engineer(field, cat):
    path = OUT / "engineering.json"
    if path.exists():
        return mix.read(path)["qualified"]
    results = {}
    for s in train.KEYS:
        gate, _ = restore(cat, s, START)
        ordinary = train.restore(cat, s, "whole", START)[0]
        key = train.KEYS[s] + 128 * START + 48
        normal = base.play(study.engine, field, ordinary, key, 32, False, s)[0]
        initial = play(field, gate, s, key, "learned")[0]
        for a, b in zip(normal, initial, strict=True):
            if any(a[k] != b[k] for k in ("actions", "placement", "sources", "native_seed")):
                raise ValueError("New payment head changed initialized greedy deployment")
        groups = []
        for probe in (key, key + 32):
            rows, _, data = play(field, gate, s, probe, "sample")
            groups.extend(rows)
            if len(data["f"]) != len(data["lp"]) or int((data["f"][:, -2] > 0).sum()) != sum(len(g["gate_events"]) for g in rows):
                raise ValueError("Branch menu dropped from policy optimization")
            idx = torch.where(data["f"][:, -2] > 0)[0][:64]
            gate.zero_grad(set_to_none=True)
            gate(*(data[k][idx] for k in ("f","ids","mask","hero")))[:, L.A_UPGRADE].mean().backward()
            if not torch.isfinite(gate.gate[-1].weight.grad).all() or gate.gate[-1].weight.grad.norm() <= 0:
                raise ValueError("Estimated early choices cannot update the funding head")
        metrics = coverage(groups)
        results[s] = dict(greedy_reproduced=32, coverage=metrics,
                          qualifies=metrics["tier4_by8"] >= 6 and metrics["tier5_by10"] >= 2)
    qualified = all(z["qualifies"] for z in results.values())
    store.freeze(path, dict(seeds=results, qualified=qualified))
    return qualified


def run():
    field, cat, _, _ = study.inputs()
    if not engineer(field, cat):
        store.freeze(OUT / "retired.json", dict(reason="early-tier exploration did not establish predeclared support"))
        return
    models = {}
    for i in range(START + 1, END + 1):
        for s in train.KEYS:
            if base.paused():
                return
            dest = receipt(s, i)
            if dest.exists():
                continue
            if s not in models:
                models[s] = restore(cat, s, i - 1)
            model, opt = models[s]
            key = train.KEYS[s] + 128*i
            rows, cost, data = play(field, model, s, key, "sample")
            metrics = base.update(model, opt, data, key, 32)
            del data
            path = RUN / str(s) / f"update-{i:03}.pt"
            store.durable(path, lambda fd: torch.save(dict(seed=s, i=i, native=study.repair.NEW, next_key=key+128,
                model=model.state_dict(), opt=opt.state_dict()), fd))
            tape = path.with_suffix(".json.gz")
            digest = c.gzip_write(tape, rows)
            store.freeze(dest, dict(i=i, seed=s, key=key, costs=cost, coverage=coverage(rows), absolute=mix.dev.score(rows),
                tape=dict(path=str(tape), sha256=digest), checkpoint=dict(path=str(path), sha256=r.train.sha(path)), **metrics))
            print(s, i, metrics["decisions"], coverage(rows), flush=True)
    store.freeze(OUT / "locked.json", {s: mix.read(receipt(s, END))["checkpoint"] for s in train.KEYS})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "train"))
    args = cli.parse_args()
    protocol()
    if args.mode == "train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
            run()
