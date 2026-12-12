"""Test transfer of an experienced trader from the first ordinary market in a full-native policy."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import measure_postpayment_credit37 as credit
from describe_reverse_warbands37 import archive


mid, exam, base, fit, order = credit.mid, credit.exam, credit.base, credit.fit, credit.order
np, torch, L, mix, store, r, c = credit.np, credit.torch, credit.L, credit.mix, credit.store, credit.r, credit.c
OUT = mid.OUT.parent / "normal-market-operator-v1"
RUN = mid.RUN.parent / OUT.name
KEYS = tuple(1579735037 + 64*i for i in range(32))
ROLES = ("incumbent", "early768", "late1536", "early1536")
SEEDS = (19001, 29003)
MARKET = tuple([L.A_END, L.A_REFRESH] + list(range(L.A_BUY, L.A_CHOOSE)) + list(range(L.A_PLAY, L.A_MOVE)))
REGISTERED_IMPLEMENTATION = "a66dfdb41e2bf708ce13ac1afe702195971cc75eb3256cb93a4b43be18d61b9a"


def register():
    store.freeze(OUT / "protocol.json", dict(
        code=REGISTERED_IMPLEMENTATION, engine=order.study.repair.NEW, keys=KEYS, roles=ROLES, seeds=SEEDS,
        heads=mix.read(fit.OUT / "locked.json"), clones=mix.read(fit.OUT / "protocol.json")["base"],
        operators={i: mix.read(order.study.OUT / f"runs/ordinary/lock-{i:04}.json") for i in (768, 1536)},
        previous=mix.read(mid.OUT.parent / "mature-paid-continuation-v1/results.json")["equal"],
        bank=r.train.sha(c.direct.pilot.DATA / "banks/train.json"), legal=order.NATIVE_FILTER, market=MARKET,
        reason="Historical ordinary 1536 checkpoints improved mean placement over 384 in both seeds, but the first "
               "seed did not pay and the second usually paid from tier two. Complete historically restricted 1536 "
               "control only AFTER an incumbent payment failed its teacher test. Here ask whether the acquired "
               "ordinary trading skill is useful earlier, while the established full-native policy still judges "
               "investment, special prompts and repeat visits under its own current public observation.",
        policy="Every elective decision first obtains the incumbent's actual greedy native action, with its full "
               "trained current-turn menu history. If END is legal, no choice response is on screen, this is a "
               "first visit to that exact menu, and the incumbent proposes a market action, use the mature "
               "learner's highest scored currently legal market action. Market includes END, paid or free refresh, "
               "buy, sell, activate, play and magnetize. For every other decision retain the incumbent. No historical "
               "move/cancel/freeze filters or caps are applied. The incumbent judges even elective paid and free "
               "upgrades on the actual reached state. No condition commands a payment. late1536 uses the identical "
               "router only following that opening's first elective verified native gold debit. Greedy inference "
               "at the incumbent's original variable batch size. No search, training, scenario changes or labels.",
        screen="1024 common unseen normal 185-source openings shared by all four roles and both seeds, including "
               "unpaid games. All 3 early1536 raw-rank contrasts: versus incumbent >=.10 rank, versus early768 >=.05, "
               "versus late1536 >=.05, joint gains with lower 98.33% paired opening percentile bounds >0; all seed "
               "points >0. Per seed >=32 paid, >=16 same higher-tier unit fielded by next turn, >=64 actual changes "
               "before first payment, >=1 first and no fewer firsts vs incumbent, top4 and eighth point guards 2pp "
               "vs incumbent. Only consider learning from this whole-game initialization after this gate. Conditional "
               "development evidence, no 40 or 39 sources, deployment promotion or teacher labels. Lock all weights "
               "before any new panel; retain early elimination and unexercised options. Matched late1536 isolates "
               "starting earlier including histories it changes. Same-seed early768 controls training maturity."))
    store.freeze(OUT / "execution.json", dict(code=r.train.sha(Path(__file__)), protocol=r.train.sha(OUT/"protocol.json"),
        evidence=r.train.sha(credit.OUT.parent/"postpayment-ppo-v1/recovery/diagnosis.json"),
        reason="Before any new market panel was dispatched, a separate native study reproduced float32 near-tie "
               "differences at identical visible states when another lane changed the inference batch. Preserve "
               "the original variable-batch incumbent's actual log-softmax argmax on its ordinary root. For the "
               "late arm before genuine payment, verify its entire visible menu byte hash and reuse that action "
               "only on an equal input, valid move and <=2e-6 log-score difference. All other policy choices, "
               "budgets, roots and criteria as registered. Verify all prefixes per block before its receipt."))


class MarketPolicy(credit.Suffix):
    def __init__(self, actors, trader, role, seed, key, reference):
        super().__init__(*actors, seed, key, -1, None, {})
        self.trader, self.role = trader, role
        self.eligible = np.zeros(32, dtype=int)
        self.changes = [[] for _ in range(32)]
        self.reference = reference
        self.captured = [{} for _ in range(32)]
        self.tie_alignments = [0]*32

    def bind(self, original, env, seats, live):
        if not self.origins:
            self.origins.update({h: c.orjson.loads(env.save(h))["game"]["seed"] for h in range(32)})
        return super().bind(original, env, seats, live)

    def forward(self, f, ids, mask, hero):
        scores = exam.MenuPolicy.forward(self, f, ids, mask, hero)
        logp = scores.log_softmax(1)
        original = logp.argmax(1)
        selected = original.clone()
        if self.role != "incumbent":
            candidates = mask[:, MARKET]
            normal = mask[:, L.A_END] & ~mask[:, L.A_CHOOSE:L.A_PLAY].any(1)
            can_route = normal & torch.isin(original, torch.tensor(MARKET))
            for j in torch.where(can_route)[0].tolist():
                h = self.slots[j] // 8
                if self.previous[j] or (self.role == "late1536" and self.fees[h] is None):
                    can_route[j] = False
            if can_route.any():
                trader_scores = self.trader(f, ids, mask, hero).log_softmax(1)
                offers = trader_scores[:, MARKET].masked_fill(~candidates, -torch.inf)
                best = torch.tensor(MARKET)[offers[can_route].argmax(1)]
                selected[can_route] = best
            for j in torch.where(can_route)[0].tolist():
                h = self.slots[j] // 8
                self.eligible[h] += 1
                if selected[j] != original[j]:
                    self.changes[h].append(dict(at=int(self.at[h]), turn=round(20*float(f[j, 0])),
                                                prior=int(original[j]), chosen=int(selected[j]),
                                                post_fee=self.fees[h] is not None))
        if self.role in ("incumbent", "late1536"):
            for j, slot in enumerate(self.slots):
                h = slot//8
                if self.fees[h] is not None:
                    continue
                sig = fit.signature(f[j].numpy(), ids[j].numpy(), np.packbits(mask[j].numpy()), hero[j].numpy()).hex()
                step = str(self.at[h])
                if self.role == "incumbent":
                    self.captured[h][step] = [sig, int(selected[j])]
                    continue
                expected_sig, action = self.reference[h]["pre_fee_menus"][step]
                if expected_sig != sig or not mask[j, action]:
                    raise ValueError("Delayed operator reached a different pre-payment menu")
                if int(selected[j]) != action:
                    if abs(float(logp[j, selected[j]]-logp[j, action])) > 2e-6:
                        raise ValueError("Delayed operator altered a decisive pre-payment choice")
                    self.tie_alignments[h] += 1
                    selected[j] = action
        if not mask.gather(1, selected[:, None]).all():
            raise ValueError("Economic component chose an illegal action")
        self.proposed = selected.numpy().copy()
        return torch.zeros_like(scores).scatter_(1, selected[:, None], 1.)


def play(field, cat, actors, trader, role, seed, key, reference=None):
    ctl = MarketPolicy(actors, trader, role, seed, key, reference)
    with ExitStack() as stack:
        units = stack.enter_context(exam.assess.pay.track_deployments(cat))
        caps = stack.enter_context(exam.assess.assess.count_native_caps())
        stack.enter_context(patch.object(c, "observation", partial(ctl.bind, c.observation)))
        stack.enter_context(patch.object(c, "step", partial(ctl.advance, c.step)))
        rows, cost, _ = base.play(order.study.engine, field, ctl, key, 32, False, seed)
    for h, row in enumerate(rows):
        row.update(first_fee=ctl.fees[h], offers=int(ctl.eligible[h]), changes=ctl.changes[h],
                   acquisitions=list(units[h].values()), cap_closes=caps[h], tie_alignments=ctl.tie_alignments[h])
        if role == "incumbent":
            row["pre_fee_menus"] = ctl.captured[h]
    return rows, cost


def check_fixture(field, cat, actors, seed):
    dst = OUT / str(seed) / "prefix-engineering.json"
    if dst.exists():
        return
    key = mid.prior.KEYS[0]
    ref = mix.read(mid.prior.OUT / "exact-inference" / str(seed) / "natural" / f"{key}.json")
    expected = archive(Path(ref["path"]), ref["sha256"])["rows"]
    rows, use = play(field, cat, actors, actors[0], "sham", seed, key)
    for a, b in zip(rows, expected, strict=True):
        if a["changes"] or any(a[k] != b[k] for k in ("native_seed", "actions", "sources", "upgrades", "placement", "acquisitions", "cap_closes")):
            raise ValueError("Same-operator decomposition changed incumbent trajectory")
    visited = sum(g["offers"] for g in rows)
    if visited < 32:
        raise ValueError("Market decomposition fixture did not exercise routing")
    native, native_cost = play(field, cat, actors, None, "incumbent", seed, key)
    for actual, old in zip(native, expected, strict=True):
        if any(actual[k] != old[k] for k in ("native_seed", "actions", "sources", "placement", "acquisitions", "cap_closes")):
            raise ValueError("Canonical normal operator differs from incumbent")
    donor = order.study.restore(cat, "ordinary", seed, 1536)[0].eval()
    delayed, late_cost = play(field, cat, actors, donor, "late1536", seed, key, native)
    verify_delay(native, delayed)
    store.freeze(dst, dict(execution=r.train.sha(OUT/"execution.json"), reference=ref, matched_normal_games=len(rows),
                           actual_routed=visited, paid=sum(bool(g["first_fee"]) for g in native),
                           cost=dict(sham=use, incumbent=native_cost, late=late_cost)))


def verify_delay(original, delayed):
    for a, b in zip(original, delayed, strict=True):
        if a["first_fee"] != b["first_fee"] or a["native_seed"] != b["native_seed"]:
            raise ValueError("Delayed control changed payment opportunity")
        fee = a["first_fee"]
        stop = fee["at"]+1 if fee else None
        if a["actions"][:stop] != b["actions"][:stop] or (not fee and a["placement"] != b["placement"]):
            raise ValueError("Delayed control changed common prefix")


def interval(gain):
    rng = np.random.default_rng(1574509)
    samples = np.concatenate([gain[rng.integers(len(gain), size=(250, len(gain)))].mean(1) for _ in range(80)])
    return dict(mean=float(gain.mean()), ci=np.quantile(samples, [0.025/3, 1-0.025/3]).tolist())


def report():
    absolute, paired, gates, costs = {}, {}, {}, Counter()
    effects = {role: [] for role in ROLES[:-1]}
    identity = None
    for seed in SEEDS:
        panels = {role: [] for role in ROLES}
        for i, key in enumerate(KEYS):
            ref = mix.read(OUT / str(seed) / f"block-{i:03}.json")
            if ref["key"] != key:
                raise ValueError("Unexpected market assignment")
            data = archive(Path(ref["path"]), ref["sha256"])
            for role in ROLES:
                panels[role].append(data[role])
                costs.update(ref["cost"][role])
            verify_delay(data["incumbent"], data["late1536"])
        base.source_parity(panels)
        ranks = {}
        for role, blocks in panels.items():
            rows = sum(blocks, [])
            roots = [g["native_seed"] for g in rows]
            if len(set(roots)) != 1024 or (identity is not None and identity != roots):
                raise ValueError("Unmatched market normal openings")
            identity = roots
            stats = exam.assess.summarize(blocks)
            linked = sum(any(e["board"] and e["board"][1] <= e["paid"]["turn"]+1 and e["printed"] > e["paid"]["tier"]
                             for e in g["acquisitions"]) for g in rows)
            absolute[f"{seed}/{role}"] = dict(stats, higher_linked=linked, wallet_paid=sum(bool(g["first_fee"]) for g in rows),
                changed=sum(bool(g["changes"]) for g in rows),changed_pre_fee=sum(any(not v["post_fee"] for v in g["changes"]) for g in rows))
            ranks[role] = np.array([g["placement"] for g in rows])
        now, warm = (absolute[f"{seed}/{role}"] for role in ("early1536", "incumbent"))
        for role in effects:
            delta = ranks[role]-ranks["early1536"]
            effects[role].append(delta)
            paired[f"{seed}/vs-{role}"] = interval(delta)
        gates[seed] = dict(coverage=now["wallet_paid"] >= 32 and now["higher_linked"] >= 16 and now["changed_pre_fee"] >= 64,
                           first=now["first"] >= max(1, warm["first"]), top4=now["top4"] >= warm["top4"]-.02*1024,
                           eighth=now["eighth"] <= warm["eighth"]+.02*1024,
                           points=all(v[-1].mean() > 0 for v in effects.values()))
    equal = {role: interval(np.mean(v, axis=0)) for role, v in effects.items()}
    ok = all(all(row.values()) for row in gates.values()) and all(
        v["mean"] >= (.10 if role == "incumbent" else .05) and v["ci"][0] > 0 for role, v in equal.items())
    store.freeze(OUT / "results.json", dict(design=r.train.sha(OUT / "protocol.json"), absolute=absolute, paired=paired,
                                            equal=equal, gates=gates, qualifies=bool(ok), resources=dict(costs), sealed=0))


def run(mode):
    field, cat, _, _ = order.study.inputs()
    actors = {s: mid.actors(cat, s) for s in SEEDS}
    for seed in SEEDS:
        if base.paused():
            return
        check_fixture(field, cat, actors[seed], seed)
    if mode == "engineering" or (OUT / "results.json").exists():
        return
    donors = {(s, n): order.study.restore(cat, "ordinary", s, n)[0].eval() for s in SEEDS for n in (768,1536)}
    for i, key in enumerate(KEYS):
        for seed in SEEDS:
            if base.paused():
                return
            dst = OUT / str(seed) / f"block-{i:03}.json"
            if dst.exists():
                continue
            rows, costs = {}, {}
            for role in ROLES:
                n = 768 if role == "early768" else 1536
                rows[role], costs[role] = play(field, cat, actors[seed], donors[seed, n], role, seed, key, rows.get("incumbent"))
            verify_delay(rows["incumbent"], rows["late1536"])
            file = RUN / str(seed) / f"block-{i:03}.json.gz"
            sha = c.gzip_write(file, rows)
            store.freeze(dst, dict(key=key, path=str(file), sha256=sha, cost=costs))
            print(seed, i, flush=True)
    report()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "engineering", "run"))
    mode = cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), order.native_support():
        register()
        if mode != "register":
            run(mode)
