"""Measure every admissible first investment at five intermediate turns of the same ordinary opening."""
import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import check_menu_investment37 as prior

exam, fit, order, base, mix, c, store, r = prior.exam, prior.fit, prior.order, prior.base, prior.mix, prior.c, prior.store, prior.r
L, torch, np = prior.L, prior.torch, prior.np
OUT = fit.OUT.parent / "midgame-stopping-v1"
RUN = fit.RUN.parent / OUT.name
TURNS = tuple(range(4, 9))
SEEDS = tuple(fit.SEEDS)
BLOCKS = range(1, 129)


def feature_row(f, mask, chosen):
    shop = f[slice(*L.F["shop"])].reshape(L.N_SHOP, L.ITEM_F)
    item = shop[chosen - L.A_BUY]
    fee, gold, price = round(10 * float(f[11])), round(10 * float(f[7])), round(5 * float(item[2]))
    if not mask[L.A_UPGRADE] or fee <= 0 or item[1] <= 0 or price <= 0:
        return None
    board = f[slice(*L.F["board"])].reshape(L.N_BOARD, L.MINION_F)
    hand = f[slice(*L.F["hand"])].reshape(-1, L.ITEM_F)
    bodies = (board[:, 1] + board[:, 2]) * board[:, 0]
    strength = float(np.arcsinh(bodies.sum()))
    return [1., round(float(f[0]) * 20) / 10, float(f[10]), fee / 10, (gold-fee) / 10,
            price / 5, float(fee + price <= gold), float(board[:, 0].sum()) / 7,
            float(hand[:, 0].sum()) / 10, strength, float(np.arcsinh(bodies.max())),
            float(np.arcsinh(item[10] + item[11])), float(mask[L.A_BUY:L.A_SELL].sum()) / L.N_SHOP,
            float(np.arcsinh(fee / (1 + max(0., float(bodies.sum())))))]


class TimingPolicy(exam.MenuPolicy):
    def __init__(self, clone, head, choice, reference):
        super().__init__(clone, head)
        self.choice = choice
        self.reference = reference
        self.at = np.zeros(32, np.int32)
        self.paid = np.zeros(32, bool)
        self.changed = [None] * 32
        self.pivots = [{} for _ in range(32)]
        self.menus_logged = [{} for _ in range(32)]
        self.aligned = np.zeros(32, np.int32)

    def bind(self, orig, env, seats, live):
        obs, self.own, moves = super().bind(orig, env, seats, live)
        return obs, self.own, moves

    def advance(self, orig, env, live, moves, obs):
        chosen = moves[self.own]
        if self.reference is None:
            for slot in self.slots:
                h = slot // 8
                if self.changed[h] is None and self.menus_logged[h][int(self.at[h])][1] != int(moves[slot]):
                    raise ValueError("Recorded proposal differs from the submitted natural action")
        self.paid[self.own // 8] |= (chosen == L.A_UPGRADE) & (obs["features"][self.own, 11] > 0)
        self.at[self.own // 8] += 1
        return super().advance(orig, env, live, moves, obs)

    def forward(self, f, ids, mask, hero):
        scores = super().forward(f, ids, mask, hero)
        result = scores.clone()
        deployed = scores.log_softmax(1).argmax(1)
        for j, slot in enumerate(self.slots):
            h = slot // 8
            if self.changed[h] is not None:
                continue
            local = int(deployed[j])
            at = int(self.at[h])
            signature = fit.signature(f[j].numpy(), ids[j].numpy(), np.packbits(mask[j].numpy()), hero[j].numpy()).hex()
            if self.reference is None:
                self.menus_logged[h][at] = (signature, local)
                chosen = local
            else:
                old, chosen = self.reference[h][at]
                if old != signature or not mask[j, chosen] or float(scores[j, local] - scores[j, chosen]) > .0001:
                    raise ValueError("Different public input or score before an investment")
                self.aligned[h] += chosen != local
            turn = self.turns[h]
            if (not self.paid[h] and turn in TURNS and turn not in self.pivots[h]
                    and L.A_BUY <= chosen < L.A_SELL):
                features = feature_row(f[j].numpy(), mask[j].numpy(), chosen)
                if features is not None:
                    self.pivots[h][turn] = dict(at=at, action=chosen, features=features)
                    if self.choice is not None and self.choice(turn, features):
                        self.changed[h] = dict(at=at, turn=turn, prior=chosen)
                        chosen = L.A_UPGRADE
            if chosen != local:
                result[j, chosen] = result[j].max() + 5
        return result


def play(field, cat, actors, seed, key, choice=None, reference=None):
    ctl = TimingPolicy(*actors, choice, reference)
    with exam.assess.pay.track_deployments(cat) as units, exam.assess.assess.count_native_caps() as caps:
        with patch.object(c, "observation", partial(ctl.bind, c.observation)), patch.object(c, "step", partial(ctl.advance, c.step)):
            rows, cost, _ = base.play(order.study.engine, field, ctl, key, 32, False, seed)
    for h, row in enumerate(rows):
        if len(row["actions"]) != ctl.at[h]:
            raise ValueError("Incorrect decision cursor")
        row.update(acquisitions=list(units[h].values()), cap_closes=caps[h], pivots=ctl.pivots[h],
                   changed=ctl.changed[h], numerical_alignments=int(ctl.aligned[h]))
    return rows, cost, ctl.menus_logged


def outcomes(natural, rows, turn):
    base.source_parity({"natural": [natural], "intervention": [rows]})
    for a, b in zip(natural, rows, strict=True):
        event = a["pivots"].get(turn)
        if a["native_seed"] != b["native_seed"]:
            raise ValueError("Different native opening")
        if event is None:
            if b["changed"] or b["actions"] != a["actions"] or b["placement"] != a["placement"]:
                raise ValueError("A never-triggered branch changed")
        else:
            at = event["at"]
            paid = any(p["decision"] == at and p["price"] > 0 for p in b["upgrades"])
            if (b["changed"] != dict(at=at, turn=turn, prior=event["action"]) or not paid
                    or b["actions"][:at] != a["actions"][:at] or b["actions"][at] != L.A_UPGRADE):
                raise ValueError("Missed actual payment or unverified prefix")


def block(field, cat, models, seed, key, natural_run):
    natural, cost, reference = natural_run
    arms = {"natural": natural}
    costs = {"natural": cost}
    for turn in TURNS:
        if base.paused():
            return None
        if any(turn in g["pivots"] for g in natural):
            rows, used, _ = play(field, cat, models, seed, key, lambda t, x: t == turn, reference)
            outcomes(natural, rows, turn)
            arms[str(turn)] = rows
            costs[str(turn)] = used
        else:
            arms[str(turn)] = None
            costs[str(turn)] = dict(origins=0, batches=0, physical_steps=0, reused_natural=32)
    return dict(arms=arms, costs=costs)


def actors(cat, seed):
    head = fit.Head().eval()
    fit.restore(seed, "departure", fit.EPOCHS, head)
    return fit.clone(cat, seed), head


def setup():
    store.freeze(OUT/"inputs.json", dict(code=r.train.sha(Path(__file__)), design=r.train.sha(OUT/"protocol.json"),
                 fitter=r.train.sha(Path(__file__).with_name("fit_midgame_stopping37.py")),
                 native=order.study.repair.NEW, menu_policy=r.train.sha(Path(exam.__file__)),
                 heads=mix.read(fit.OUT/"locked.json"), bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
                 keys=[1219735037+64*(i-1) for i in BLOCKS], attribution=r.train.sha(prior.OUT/"results.json")))


def engineering(field, cat):
    if (OUT/"engineering.json").exists():
        return mix.read(OUT/"engineering.json")["qualifies"]
    coverage = {}
    for seed in SEEDS:
        models = actors(cat, seed)
        counts = Counter()
        multiple = 0
        costs = []
        for i, key in enumerate(prior.KEYS[:4]):
            if base.paused():
                return False
            result = play(field, cat, models, seed, key)
            rows, cost, _ = result
            ref = mix.read(prior.OUT/"exact-inference"/str(seed)/"natural"/f"{key}.json")
            path = Path(ref["path"])
            fit.offline.checked(path, ref["sha256"])
            for old, new in zip(c.read_gz(path)["rows"], rows, strict=True):
                if any(new[k] != old[k] for k in ("native_seed","sources","actions","upgrades","placement","acquisitions","cap_closes")):
                    raise ValueError("Unmodified opening did not reproduce deployed actor")
                counts.update(new["pivots"].keys())
                multiple += len(new["pivots"]) >= 2
            costs.append(cost)
            if i == 0:
                fixture = block(field, cat, models, seed, key, result)
                if fixture is None:
                    return False
                refpath = RUN/str(seed)/"engineering.json.gz"
                sha = c.gzip_write(refpath, fixture)
                store.freeze(OUT/str(seed)/"engineering.json", dict(path=str(refpath),sha256=sha,costs=fixture["costs"]))
        coverage[str(seed)] = dict(origins=128, multiple=multiple, by_turn=dict(counts), natural_costs=costs,
                                   qualifies=multiple >= 32 and sum(v >= 16 for v in counts.values()) >= 3)
    ok = all(v["qualifies"] for v in coverage.values())
    store.freeze(OUT/"engineering.json",dict(seeds=coverage, qualifies=ok))
    return ok


def run(mode):
    setup()
    field, cat, _, _ = order.study.inputs()
    if not engineering(field, cat) or mode == "engineering":
        return
    inputs = mix.read(OUT/"inputs.json")
    models = {s: actors(cat,s) for s in SEEDS}
    for i, key in zip(BLOCKS, inputs["keys"], strict=True):
        for s in SEEDS:
            if base.paused():
                return
            dst = OUT/str(s)/f"block-{i:03}.json"
            if dst.exists():
                continue
            archive = block(field, cat, models[s], s, key, play(field,cat,models[s],s,key))
            if archive is None:
                return
            path = RUN/str(s)/f"block-{i:03}.json.gz"
            sha = c.gzip_write(path, archive)
            store.freeze(dst, dict(seed=s,key=key,path=str(path),sha256=sha,costs=archive["costs"]))
            print(i, s, flush=True)
    store.freeze(OUT/"data-lock.json", {f"{s}/{i}":r.train.sha(OUT/str(s)/f"block-{i:03}.json") for i in BLOCKS for s in SEEDS})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("engineering","collect"))
    mode = cli.parse_args().mode
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), order.native_support():
        run(mode)
