"""Learn whether to retain or field a specific acquisition after an autonomous, paid tavern upgrade."""
import argparse
from pathlib import Path
from unittest.mock import patch

import measure_paid_hand_use37 as evidence

train, study, base, mix, r, c = evidence.train, evidence.study, evidence.base, evidence.mix, evidence.r, evidence.c
store, np, L, torch = train.store, train.np, train.L, train.torch
OUT = train.OUT.parent / "paid-hand-exchange-v1"
RUN = train.RUN.parent / OUT.name
KEYS = {19001: 681735037, 29003: 691735037}
ROLES = ("keep", "small", "actor")
FIT, TOTAL = 24, 36


def owner(env, lane):
    return c.orjson.loads(env.save(lane))["game"]["players"][0]


def hand_visible(p):
    offset = p.get("hand_page", 0) * L.N_HAND
    return [(j, h["item"]["Minion"]) for j, h in enumerate(p["hand"][offset:offset + L.N_HAND])
            if "Minion" in h["item"]]


class Exchange(torch.nn.Module):
    def __init__(self, actor, cat, role):
        super().__init__()
        self.actor, self.cat, self.role = actor, cat, role
        self.cursor = np.zeros(32, int)
        self.paid = [None] * 32
        self.purchases = [{} for _ in range(32)]
        self.roots = [None] * 32
        self.pending = [None] * 32
        self.events = [[] for _ in range(32)]

    def bind(self, env, obs, own):
        self.env, self.obs, self.own = env, obs, own
        self.lanes = own[obs["action_mask"][own].sum(1) > 1] // 8

    def offers(self, h, p, f, mask, score):
        turn = round(float(f[0]) * 20)
        candidates = []
        for j, m in hand_visible(p):
            buy = self.purchases[h].get((m["eid"], m["card"]))
            if buy and turn <= buy["paid_turn"] + 1:
                candidates.append((buy["step"], j, m, buy))
        if not candidates:
            return None
        _, j, incoming, buy = max(candidates, key=lambda entry: entry[0])
        hand = f[slice(*L.F["hand"])].reshape(L.N_HAND, L.ITEM_F)
        if hand[j, 3] != 0:  # A locked hand item cannot be promised as a deployment.
            return None
        sell = np.flatnonzero(mask[L.A_SELL:L.A_ACTIVATE])
        board = p["board"]
        if len(board) != 7 or not len(sell):
            return None
        stats = np.array([m["atk"] + m["hp"] for m in board])
        weak = int(sell[stats[sell].argmin()])
        preferred = int(sell[score[L.A_SELL + sell].argmax()])
        incoming_card = self.cat.cards[incoming["card"] + 1]
        incoming_races = set(incoming_card["races"])
        entries = {}
        for role, slot in (("small", weak), ("actor", preferred)):
            old = board[slot]
            card = self.cat.cards[old["card"] + 1]
            others = [self.cat.cards[m["card"] + 1] for i, m in enumerate(board) if i != slot]
            body = incoming["atk"] + incoming["hp"]
            before = stats[slot]
            affinity = sum(bool(incoming_races.intersection(v["races"])) for v in others)
            feature = [1., turn / 10, float(f[5]), float(f[6]), float(f[7]), float(f[10]), buy["paid_tier"] / 6,
                       np.log1p(body) / 4, np.log1p(before) / 4, np.log1p(stats.sum()) / 6,
                       (np.log1p(body) - np.log1p(before)) / 3, affinity / 6, slot / 6, len(candidates) / 5,
                       (incoming_card["tier"] - card["tier"]) / 6,
                       float("battlecry" in incoming_card["text"].lower()), float("end of your turn" in card["text"].lower())]
            entries[role] = dict(slot=slot, sold_eid=old["eid"], sold_card=old["card"], x=list(map(float, feature)))
        return dict(turn=turn, index=int(self.cursor[h]), paid=buy, hand_slot=j, eid=incoming["eid"],
                    card=incoming["card"], sellers=sell.tolist(), proposal=entries)

    def forward(self, f, ids, mask, hero):
        pad = torch.arange(32).clamp(max=len(f) - 1)
        z = self.actor(f[pad], ids[pad], mask[pad], hero[pad])[:len(f)].clone()
        natural = z.argmax(1).tolist()
        for j, lane in enumerate(self.lanes):
            h = int(lane)
            turn = round(float(f[j, 0]) * 20)
            if not f[j, L.F["pending"][0]]:
                continue
            action = None
            if self.pending[h] is not None:
                plan = self.pending[h]
                self.pending[h] = None
                root = self.roots[h]
                p = owner(self.env, h)
                matches = [slot for slot, m in hand_visible(p) if (m["eid"], m["card"]) == (root["eid"], root["card"])]
                after = [m["eid"] for m in p["board"]]
                if turn == root["turn"] and len(matches) == 1 and after == plan["after"]:
                    a = L.A_PLAY + matches[0] * L.N_POS + plan["slot"]
                    if mask[j, a]:
                        action = a
                self.events[h].append(dict(index=int(self.cursor[h]), play=action, fallback=action is None))
            elif self.roots[h] is None and self.paid[h] and self.purchases[h] and natural[j] == L.A_END:
                if turn > self.paid[h][0] + 1 or not mask[j, L.A_SELL:L.A_ACTIVATE].any():
                    continue
                p = owner(self.env, h)
                root = self.offers(h, p, f[j].numpy(), mask[j].numpy(), z[j].numpy())
                if root is None:
                    continue
                self.roots[h] = root
                if self.role != "keep":
                    item = root["proposal"][self.role]
                    slot = item["slot"]
                    action = L.A_SELL + slot
                    self.pending[h] = dict(slot=slot, after=[m["eid"] for k, m in enumerate(p["board"]) if k != slot])
                    self.events[h].append(dict(index=int(self.cursor[h]), sold=item["sold_eid"], sale=action))
            if action is not None:
                z[j].fill_(-1e9)
                z[j, action] = 0
        return z

    def before_step(self, actions):
        for slot in self.own:
            h = int(slot) // 8
            if self.roots[h] is not None:
                continue
            a = int(actions[slot])
            f = self.obs["features"][slot]
            turn = round(float(f[0]) * 20)
            if a == L.A_UPGRADE and f[11] > 0:
                self.paid[h] = (turn, round(float(f[10]) * 6))
            elif L.A_BUY <= a < L.A_SELL and self.paid[h] and turn <= self.paid[h][0] + 1:
                m = owner(self.env, h)["shop"][a - L.A_BUY]["item"].get("Minion")
                if not m:
                    continue
                paid_turn, tier = self.paid[h]
                if self.cat.cards[m["card"] + 1]["tier"] > tier:
                    if self.obs["cards"][slot, L.C["shop"][0] + a - L.A_BUY] != m["card"] + 1:
                        raise ValueError("Purchase outside visible offer")
                    self.purchases[h][m["eid"], m["card"]] = dict(step=int(self.cursor[h]), paid_turn=paid_turn,
                        paid_tier=tier, buy_turn=turn)


def play(field, cat, actor, seed, key, role):
    ctl = Exchange(actor, cat, role)
    prior, raw = c.observation, c.step
    def observed(env, seats, live):
        obs, own, moves = prior(env, seats, live)
        ctl.bind(env, obs, own)
        return obs, own, moves
    def step(env, live, moves, obs):
        ctl.before_step(moves)
        result = raw(env, live, moves, obs)
        for slot in ctl.own:
            h = int(slot) // 8
            if not ctl.events[h]:
                continue
            event = ctl.events[h][-1]
            if event["index"] == ctl.cursor[h] and event.get("play") is not None:
                root = ctl.roots[h]
                event["immediate_matching_board"] = any((m["eid"], m["card"]) == (root["eid"], root["card"])
                                                        for m in owner(env, h)["board"])
        ctl.cursor[ctl.own // 8] += 1
        return result
    with patch.object(c, "observation", observed), patch.object(c, "step", step):
        rows, cost, _ = base.play(study.engine, field, ctl, key, 32, False, seed)
    for h, g in enumerate(rows):
        root = ctl.roots[h]
        for e in ctl.events[h]:
            action = e.get("sale", e.get("play"))
            if action is not None and g["actions"][e["index"]] != action:
                raise ValueError("Native action differs from submitted exchange")
        if root:
            if not any(u["price"] > 0 and u["turn"] == root["paid"]["paid_turn"] for u in g["upgrades"]):
                raise ValueError("Asset did not follow genuine autonomous payment")
            if role == "keep" and g["actions"][root["index"]] != L.A_END:
                raise ValueError("Keep baseline failed to end the turn")
        g.update(exchange_root=root, exchange=ctl.events[h], unresolved_sale=ctl.pending[h] is not None)
    return dict(rows=rows, cost=cost)


def utility(g):
    return -g["placement"] + 2.1 * (g["placement"] == 1)


def get_block(field, cat, actor, s, i):
    dest = OUT / str(s) / f"block-{i:03}.json"
    if not dest.exists():
        key = KEYS[s] + 128 * i
        arms = {role: play(field, cat, actor, s, key, role) for role in ROLES}
        base.source_parity({k: [v["rows"]] for k, v in arms.items()})
        for k in ROLES[1:]:
            for a, b in zip(arms["keep"]["rows"], arms[k]["rows"], strict=True):
                root = a["exchange_root"]
                ix = root["index"] if root else len(a["actions"])
                if (a["native_seed"] != b["native_seed"] or root != b["exchange_root"] or
                    a["actions"][:ix] != b["actions"][:ix] or
                    (root is None and (a["placement"] != b["placement"] or a["actions"] != b["actions"]))):
                    raise ValueError("Pre-intervention state, action path or untouched terminal changed")
        for a, b in zip(arms["small"]["rows"], arms["actor"]["rows"], strict=True):
            root = a["exchange_root"]
            if root and root["proposal"]["small"]["slot"] == root["proposal"]["actor"]["slot"]:
                if a["actions"] != b["actions"] or a["placement"] != b["placement"]:
                    raise ValueError("Identical sale/deploy proposals produced different action histories")
        tape = RUN / str(s) / f"block-{i:03}.json.gz"
        digest = c.gzip_write(tape, arms)
        store.freeze(dest, dict(i=i, seed=s, key=key, tape=str(tape), sha256=digest,
            n=32, eligible=sum(g["exchange_root"] is not None for g in arms["keep"]["rows"])))
        return {k: v["rows"] for k, v in arms.items()}
    value = mix.read(dest)
    path = Path(value["tape"])
    r.train.old.expect_sha(path, value["sha256"])
    return {k: v["rows"] for k, v in c.read_gz(path).items()}


def features(blocks):
    for block in blocks:
        for keep, small, actor in zip(*(block[k] for k in ROLES), strict=True):
            root = keep["exchange_root"]
            if root:
                yield root["proposal"]["small"]["x"], utility(small) - utility(keep)
                if root["proposal"]["actor"]["slot"] != root["proposal"]["small"]["slot"]:
                    yield root["proposal"]["actor"]["x"], utility(actor) - utility(keep)


def fit(blocks):
    pairs = list(features(blocks))
    if len(pairs) < 32:
        return dict(rows=len(pairs), available=False)
    x, y = map(np.asarray, zip(*pairs))
    regularizer = np.diag([2.] + [12.] * (x.shape[1] - 1))
    w = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    return dict(rows=len(y), available=True, w=w.tolist())


def assess(blocks, model):
    # Only one intervention in a hall, so selecting its actually executed branch gives a full terminal.
    runs = {k: [b[k] for b in blocks] for k in ROLES}
    selected, counts = [], {k: 0 for k in ROLES}
    eligible = changed = 0
    for b in blocks:
        rows = []
        for i, g in enumerate(b["keep"]):
            role = "keep"
            root = g["exchange_root"]
            if root:
                eligible += 1
                if model["available"]:
                    scores = [0.] + [np.dot(model["w"], root["proposal"][k]["x"]) - .05 for k in ROLES[1:]]
                    role = ROLES[int(np.argmax(scores))]
            rows.append(b[role][i])
            counts[role] += 1
            changed += rows[-1]["actions"] != g["actions"]
        selected.append(rows)
    runs["learned"] = selected
    absolute = {k: mix.dev.score(sum(v, [])) for k, v in runs.items()}
    pairs = {k: r.compare.compare(selected, runs[k], False) for k in ROLES}
    return dict(eligible=eligible, changed=changed, selection=counts, absolute=absolute,
                paired={k: r.compare.interval(v) for k, v in pairs.items()}), pairs


def protocol():
    support = evidence.OUT / "results.json"
    if not mix.read(support)["eligible_for_conditional_comparison"]:
        raise ValueError("Insufficient actual undeployed acquisitions")
    registration = "fa99ffc6df1c7fc7da0b315b26aca81daf6746d41f248fa7d3770fffc932dbfc"
    store.freeze(OUT / "serialization-amendment.json", dict(driver=r.train.sha(Path(__file__)), registration=registration,
        reason="First fit block completed its prefix/action checks but orjson refused numpy.float64 in the frozen "
               "predecision feature vector; no block, model or held outcome was committed. Convert feature values "
               "to the identical native Python double before writing, rerun the same opening keys. Original source "
               "is in Git commit 51c24e3a. No change to fit, model, actions, sample, or evaluation."))
    store.freeze(OUT / "protocol.json", dict(driver=registration, support=r.train.sha(support),
        native=study.repair.NEW, keys=KEYS, fit=FIT, held=TOTAL-FIT, roles=ROLES,
        design="Each seed independent. From frozen B0 collect 24 fit and then 12 held blocks of 32 fresh full-native "
        "normal starts, same original 185-source field. At first voluntary END with seven units, legal sale and a "
        "visible unlocked minion previously bought above the pre-payment tier by payment+1, still within that "
        "horizon, compare retaining vs selling the smallest attack+health legal unit or B0's preferred legal sale. "
        "Try deploying the most recently acquired qualifying minion at the vacated slot once, after validating exact "
        "public owner hand instance and retained board ordering. Delegate mandatory prompts; fallback on intervening "
        "change or turn advance. All later actions freely B0. Keep failures, unexposed origins and additional spending. "
        "Identity only tracks visible owned assets, never a learned category. Unlike historical growth-regression "
        "trades, require the actual unconverted paid acquisition and train with realized full-game paired utility.",
        learning="Fit one ridge on individual sale proposals using the actual paired -rank+2.1 first gain vs KEEP. "
        "Merge two identical proposals at the same root in the fit data. Penalty 12, intercept penalty 2, feature "
        "vector fixed in code. If <32 fit proposals, always keep. Zero-score KEEP retained unless predicted premium "
        "gain >.05; repeated tied alternatives use SMALL. Lock both weight files before executing held samples.",
        test="384 new independent simulation roots per seed. Report raw ranks, first/top4/eighth and genuine own "
        "investment, sales and confirmed submitted deployments. Require >=16 changed test roots per seed, positive "
        "learned raw rank gain vs KEEP in both, equal mean gain >=.10 and combined 95% lower>0. Independent "
        "native roots per training seed, resample within each seed. Report both constant comparators. No claims "
        "about a causal benefit of the initial payment itself. No original validation or sealed sources."))


def run():
    if (OUT / "results.json").exists():
        return
    field, cat, _, _ = study.inputs()
    actors = {s: train.restore(cat, s, "whole", 0)[0] for s in KEYS}
    locks = {}
    for s in KEYS:
        model_file = OUT / str(s) / "model.json"
        if not model_file.exists():
            blocks = []
            for i in range(FIT):
                if base.paused():
                    return
                blocks.append(get_block(field, cat, actors[s], s, i))
            store.freeze(model_file, fit(blocks))
        locks[s] = r.train.sha(model_file)
    store.freeze(OUT / "locked.json", locks)
    output, effects = {}, []
    for s in KEYS:
        blocks = []
        for i in range(FIT, TOTAL):
            if base.paused():
                return
            blocks.append(get_block(field, cat, actors[s], s, i))
        res, pairs = assess(blocks, mix.read(OUT / str(s) / "model.json"))
        for k in ROLES[1:]:
            transactions = [g for b in blocks for g in b[k] if g["exchange_root"]]
            res[k + "_executed"] = dict(eligible=len(transactions),
                sold=sum(any("sale" in e for e in g["exchange"]) for g in transactions),
                submitted_play=sum(any(e.get("play") is not None for e in g["exchange"]) for g in transactions),
                immediately_on_board=sum(any(e.get("immediate_matching_board") for e in g["exchange"]) for g in transactions))
        output[s] = res
        effects.append(pairs["keep"])
    rng = np.random.default_rng(671735037)
    boost = np.mean([v[rng.integers(0, len(v), (10000, len(v)))].mean(1) for v in effects], axis=0)
    point = np.mean([v.mean(0) for v in effects], axis=0)
    interval = np.quantile(boost, [.025, .975], axis=0).T
    passed = all(z["changed"] >= 16 and z["paired"]["keep"]["estimate"][0] > 0 for z in output.values())
    store.freeze(OUT / "results.json", dict(seeds=output, equal=dict(estimate=point.tolist(), interval=interval.tolist()),
        qualifies=bool(passed and point[0] >= .10 and interval[0, 0] > 0)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "train"))
    mode = cli.parse_args().mode
    protocol()
    if mode == "train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
            run()
