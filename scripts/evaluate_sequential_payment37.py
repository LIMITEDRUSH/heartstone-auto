"""Evaluate two locked joint payment/operations actors, including their own constant-timing controls."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import evaluate_native_order37 as baseline
import train_sequential_payment37 as fit

train, base, study, c, mix, r, store, np, L = fit.train, fit.base, fit.study, fit.c, fit.mix, fit.r, fit.store, fit.np, fit.L
OUT = fit.OUT / "evaluation"
MODES = ("learned", "base", "always", "decline")


@contextmanager
def track_deployments(cat):
    # This observer checks records and never supplies a feature or chooses an action.
    paid, buys, pending = [None] * 32, [{} for _ in range(32)], [{} for _ in range(32)]
    ticks = np.zeros(32, int)
    raw_observe, raw_step = c.observation, c.step
    own = []
    def observed(env, seats, live):
        nonlocal own
        obs, own, moves = raw_observe(env, seats, live)
        return obs, own, moves
    def step(env, live, moves, obs):
        for slot in own:
            h = int(slot) // 8
            i = int(ticks[h])
            ticks[h] += 1
            f = obs["features"][slot]
            cards = obs["cards"][slot]
            turn, a = round(float(f[0])*20), int(moves[slot])
            if a == L.A_UPGRADE and f[11] > 0:
                paid[h] = dict(index=i, turn=turn, tier=round(float(f[10])*6), fee=round(float(f[11])*10))
            if paid[h] is None:
                continue
            purchase = L.A_BUY <= a < L.A_SELL and turn <= paid[h]["turn"] + 1
            play = L.A_PLAY <= a < L.A_MAGNETIZE and bool(buys[h])
            if not (purchase or play or pending[h]):
                continue
            p = c.orjson.loads(env.save(h))["game"]["players"][0]
            for eid, event in list(pending[h].items()):
                if any((m["eid"], m["card"]) == (eid, event["card"]) for m in p["board"]):
                    event["board"] = [i, turn]
                    del pending[h][eid]
                elif f[L.F["pending"][0]] > 0:
                    del pending[h][eid]
            if purchase:
                pos = a - L.A_BUY
                m = p["shop"][pos]["item"].get("Minion")
                if m:
                    cid = m["card"]
                    if cards[L.C["shop"][0]+pos] != cid + 1:
                        raise ValueError("Offered minion lacks exact visible shop link")
                    printed = cat.cards[cid+1]["tier"]
                    if printed > paid[h]["tier"]:
                        buys[h][m["eid"]] = dict(paid=paid[h], buy=[i, turn], card=cid, printed=printed,
                                                eid=m["eid"], play=None, board=None)
            if play:
                pos = (a-L.A_PLAY) // L.N_POS
                m = p["hand"][p.get("hand_page", 0)*L.N_HAND+pos]["item"].get("Minion")
                if m and m["eid"] in buys[h]:
                    event = buys[h][m["eid"]]
                    if event["card"] == m["card"]:
                        if cards[L.C["hand"][0]+pos] != m["card"] + 1:
                            raise ValueError("Held minion lacks exact visible hand link")
                        event["play"] = [i, turn]
                        pending[h][m["eid"]] = event
        return raw_step(env, live, moves, obs)
    with patch.object(c, "observation", observed), patch.object(c, "step", step):
        yield buys


def register():
    store.freeze(OUT / "protocol.json", dict(driver=r.train.sha(Path(__file__)), fit=r.train.sha(fit.OUT / "protocol.json"),
        normal_keys=mix.DEV_BLOCKS, decoder=MODES, number=192, source_bank="same 185 original training sources",
        controls="Compare both original 6M actors both under native legal and original trainer filters. Match "
                 "whole64 initial weights and continued whole256 budget. Greedy learned full continuation compared "
                 "to same trained nonpayment actor with base, always or decline threshold at eligible early menus. "
                 "Constant arms are diagnostic overrides. Record first-pay tier and legal buys followed by hand play "
                 "and exact same card and owner instance visible on board by the next turn after paying. "
                 "Occurrence does not identify whether earlier tier made a particular transaction possible.",
        gates="Use the original sequential-payment training protocol. Pay/base policy ranking intervals by 192 paired "
              "simulated openings, same bootstrap indices across training seeds. Frozen development, not formal validation."))


def run():
    if (OUT / "results.json").exists():
        return
    locks = mix.read(fit.OUT / "locked.json")
    normal = train.OUT / "evaluation"
    matched = mix.read(train.OUT / "locked.json")
    if locks != {str(s): mix.read(fit.receipt(s, fit.END))["checkpoint"] for s in train.KEYS}:
        raise ValueError("Joint actor and investment heads do not match their lock")
    store.freeze(OUT / "lock.json", dict(weights=locks, ordinary=matched, evaluator=r.train.sha(OUT / "protocol.json"),
        matched_normal=r.train.sha(normal / "endpoint/results.json"), keys=mix.DEV_BLOCKS))
    field, cat, _, _ = study.inputs()
    runs, scores = {}, {}
    for s in train.KEYS:
        model, _ = fit.restore(cat, s, fit.END)
        for role in (*MODES, "whole64", "whole256", "parent", "canonical_parent"):
            blocks = runs[s, role] = []
            for key in mix.DEV_BLOCKS:
                if base.paused():
                    return
                if role in MODES:
                    path = OUT / str(s) / role / f"{key}.json.gz"
                    if not path.exists():
                        with track_deployments(cat) as units, baseline.count_native_caps() as caps:
                            rows, cost, _ = fit.play(field, model, s, key, role)
                        for g, entities, closes in zip(rows, units, caps, strict=True):
                            g["acquisitions"] = list(entities.values())
                            g["cap_closes"] = closes
                        c.gzip_write(path, dict(rows=rows, cost=cost))
                    rows = c.read_gz(path)["rows"]
                else:
                    panel = {"whole64": f"{s}-whole-064", "whole256": f"{s}-whole-256", "parent": f"{s}-parent",
                             "canonical_parent": f"{s}-parent"}[role]
                    folder = (study.OUT / "benchmarks/development" if role == "canonical_parent" else normal / "development-tapes")
                    rows = c.read_gz(folder / panel / f"{key}.json.gz")
                blocks.append(rows)
            metrics = baseline.summarize(blocks)
            if role in MODES:
                rows = sum(blocks, [])
                metrics["payment_menus"] = fit.coverage(rows)
                metrics["exact_higher_tier_deployments_games"] = sum(any(e["board"] and e["board"][1] <= e["paid"]["turn"]+1
                    for e in g["acquisitions"]) for g in rows)
                metrics["first_paid_from_tier1"] = sum(next((u["from_tier"] for u in g["upgrades"] if u["price"] > 0), 0)==1
                                                      for g in rows)
            scores[f"{s}-{role}"] = metrics
    base.source_parity(runs)
    estimates, own, branch = {}, [], []
    primary, timing = True, True
    for s in train.KEYS:
        learned = runs[s, "learned"]
        others = [(t, k) for t in train.KEYS for k in ("parent", "canonical_parent")]
        others += [(s, k) for k in ("whole64", "whole256", "base", "always", "decline")]
        for t, role in others:
            d = r.compare.compare(learned, runs[t, role], False)
            estimates[f"{s}/{t}-{role}"] = r.compare.interval(d)
            if t == s and role == "canonical_parent":
                own.append(d)
            if role == "base":
                branch.append(d)
            if role in ("always", "decline"):
                timing &= d[:,0].mean() > 0
            elif role != "base":
                primary &= d[:,0].mean() > 0
        v = scores[f"{s}-learned"]
        primary &= v["first"] >= 1 and v["exact_higher_tier_deployments_games"] >= 16
    primary_equal = r.compare.interval(np.mean(own, axis=0))
    timing_equal = r.compare.interval(np.mean(branch, axis=0))
    store.freeze(OUT / "results.json", dict(absolute=scores, paired=estimates, own_parent=primary_equal, timing=timing_equal,
        development_qualifies=bool(primary and primary_equal["estimate"][0] >= .20),
        early_head_beyond_same_continuation=bool(timing and timing_equal["interval"][0][0] > 0)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "run"))
    mode = cli.parse_args().mode
    register()
    if mode == "run":
        train.torch.set_num_threads(1)
        with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
            run()
