"""Measure the effect of concentrating opponents by source, with exact matched roster marginals."""
import argparse
import hashlib
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import check_normal_market_operator37 as market

np, mix, store = market.np, market.mix, market.store
OUT = market.OUT.parent / "source-cohort-market-v1"
RUN = market.RUN.parent / OUT.name
KEYS = tuple(1949735037 + 64*i for i in range(32))
SEATS = mix.games.SourceSeats
MODES = ("cohort", "shuffled")


class Field:
    def __init__(self, full, groups):
        bank, ids = full
        index = {sid: ix for ix, group in enumerate(groups) for sid in group}
        if len(groups) != 37 or len(index) != 185 or any(len(group) != 5 for group in groups):
            raise ValueError("Expected 37 disjoint five-source training cohorts")
        members = [{} for _ in groups]
        for t, boards in bank.items():
            for row, sid in zip(boards, ids[t], strict=True):
                members[index[sid]].setdefault(t, []).append((row, sid))
        self.bank, self.ids, self.offsets, self.substitutions = {}, {}, {}, {}
        for t in range(1, max(bank)+1):
            rows, sources, bounds, turns = [], [], [], []
            for group in members:
                actual = min(group, key=lambda k: (abs(k-t), -k))
                offers = group[actual]
                bounds.append((len(rows), len(offers)))
                turns.append(actual)
                for row, sid in offers:
                    rows.append(row)
                    sources.append(sid)
            self.bank[t], self.ids[t] = rows, sources
            self.offsets[t], self.substitutions[t] = bounds, turns
        self.maximum = max(self.bank)


class Schedule:
    def __init__(self, layout, key, episode):
        self.layout, self.key, self.episode = layout, key, episode
        self.assigned = self.rng(1).permutation(37)[:32]
        self.table = {}

    def rng(self, *keys):
        return np.random.default_rng([378231, self.key, self.episode, *keys])

    def indices(self, turn, seat, mode):
        if (turn, seat) not in self.table:
            band = min(turn, self.layout.maximum)
            groups = self.assigned
            bounds = np.array(self.layout.offsets[band])[groups]
            indices = bounds[:,0] + self.rng(2, turn, seat).integers(bounds[:,1])
            perm = self.rng(3, turn, seat).permutation(len(groups))
            self.table[turn,seat] = {"cohort": indices, "shuffled": indices[perm]}
        return self.table[turn,seat][mode]


class CohortSeats(SEATS):
    def __init__(self, env, bank, start, source_order, *, layout, mode):
        super().__init__(env, bank, start, source_order)
        if env.n_slots != 32*8 or bank is not layout.bank or source_order is not layout.ids:
            raise ValueError("Unexpected native opponent sampler inputs")
        self.layout, self.mode, self.start = layout, mode, start
        self.schedules = {}

    def draw(self, game, episode, seat, turn, label, count):
        if label != "board":
            return super().draw(game, episode, seat, turn, label, count)
        if episode not in self.schedules:
            self.schedules[episode] = Schedule(self.layout, self.start, episode)
        band = min(turn, self.layout.maximum)
        index = int(self.schedules[episode].indices(turn, seat, self.mode)[game])
        if len(self.bank[band]) != count or not 0 <= index < count:
            raise ValueError("Opponent draw outside its actual native bank")
        self.exposures[game].append([turn, seat, self.sources[band][index]])
        return index


def source_groups(raw):
    ordered = sorted(raw["source_games"], key=lambda s: hashlib.sha256(("operating-field-v1/"+s).encode()).digest())
    return [ordered[i:i+5] for i in range(0, len(ordered), 5)]


def register(groups):
    store.freeze(OUT/"protocol.json", dict(
        driver=market.r.train.sha(Path(__file__)), frozen_trader=market.r.train.sha(market.OUT/"protocol.json"),
        earlier_development=market.r.train.sha(market.OUT/"transfer/RESULTS.zh-CN.md"),
        earlier_field_mixture=market.r.train.sha(market.OUT.parent/"field-mix-v1/protocol.json"),
        former_persistence=market.r.train.sha(market.OUT.parent/"serial-rivals-ppo-v1/protocol.json"),
        bank=market.r.train.sha(market.c.direct.pilot.DATA/"banks/train.json"),
        engine=market.order.study.repair.NEW, keys=KEYS, groups=groups, actors=market.SEEDS, modes=MODES,
        question="The same warm full-native investor and mature trader ranked about 4.8 to 4.9 in the familiar 40-source mixed field but about 6 in eight groups of five. Earlier unpaired layout comparisons also changed the distribution of opponents at a given turn and opening keys. Before training on concentrated source cohorts, test whether the concentration itself creates a reproducible working-policy deficit with identical pre-survival marginals exclusively in 185 training recordings.",
        design="Fresh normal 32x32 halls per parent under each schedule. Each block assigns 32 different five-source groups from 37 uniformly to its lanes. The concentrated schedule keeps the lane group across seats and turns. Each seat and turn shuffles that exact block's 32 roster rows across lanes in the control. Identical complete multiset of roster identities per seat and turn before survival; effective later draws can legitimately differ because of elimination. Native nearest-turn selection with later ties inside each group, unscaled rows. Opponents' hero/other random draws retain original keys. Policies receive no field, group, root or future information. Both study fields use remapped board draws; neither is the original full-bank validation setting.",
        decision="Warm mixed minus concentrated placement would be negative if concentration is harder. Report concentrated placement minus shuffled placement, positive for a concentration penalty. Point positive in both seeds, equal-seed estimate >=.20 with paired 95% lower >0, >=32 true debited openings and >=16 same higher-tier purchases fielded after a fee in each arm/seed. Bootstrap the 32 shared complete schedule blocks, including both training seeds together, not individual simulated fights or recurring sources. Qualification only motivates matched market training under different opponent association. Never promotes a policy. Raw ranks and first/top4/eighth mandatory, plus autonomous fees and post-fee uses. No validation or sealed reads or optimization in this qualification."))


def run():
    full, cat, _, raw = market.order.study.inputs()
    groups = source_groups(raw)
    register(groups)
    if (OUT/"results.json").exists():
        return
    layout = Field(full, groups)
    # Before survival, every unscaled row index is matched, including turns lacking a recording.
    checks = 0
    for key in KEYS:
        schedule = Schedule(layout, key, 0)
        for turn in range(1, max(21, layout.maximum+2)):
            band = min(turn, layout.maximum)
            for seat in range(1, 8):
                a, b = [schedule.indices(turn, seat, mode) for mode in MODES]
                if sorted(a) != sorted(b) or any(layout.ids[band][row] not in groups[g] for row,g in zip(a,schedule.assigned,strict=True)):
                    raise ValueError("Unmatched per-turn opponent rows or contaminated source group")
                checks += 1
    store.freeze(OUT/"sampler-check.json", dict(exact_schedule_cells=checks, rows_per_cell=32,
        nearest_recorded_turn_by_group=layout.substitutions))
    values, deltas, guards, cost = {}, [], {}, Counter()
    for seed in market.SEEDS:
        actors = market.mid.actors(cat,seed)
        donor = market.order.study.restore(cat,"ordinary",seed,1536)[0].eval()
        panels = {m:[] for m in MODES}
        for key in KEYS:
            for mode in MODES:
                if market.base.paused():
                    return
                dst = OUT/str(seed)/mode/f"{key}.json"
                if not dst.exists():
                    seats = partial(CohortSeats, layout=layout, mode=mode)
                    with patch.object(mix.games,"SourceSeats",seats):
                        rows, used = market.play((layout.bank,layout.ids),cat,actors,donor,"early1536",seed,key)
                    if any(not g["sources"] or (mode=="cohort" and len({e[2] for e in g["sources"]})>5) for g in rows):
                        raise ValueError("Missing source attribution or mixed concentrated hall")
                    path = RUN/str(seed)/mode/f"{key}.json.gz"
                    sha = market.c.gzip_write(path,rows)
                    store.freeze(dst,dict(path=str(path),sha256=sha,cost=used,mode=mode,key=key))
                ref = mix.read(dst)
                panels[mode].append(market.archive(Path(ref["path"]),ref["sha256"]))
                cost.update(ref["cost"])
            a,b = (panels[m][-1] for m in MODES)
            if [g["native_seed"] for g in a]!=[g["native_seed"] for g in b] or len({g["native_seed"] for g in a})!=32:
                raise ValueError("Mismatch in native opening seeds")
            print(seed,key,flush=True)
        arrays = {}
        for mode, blocks in panels.items():
            rows = sum(blocks,[])
            stats = market.exam.assess.summarize(blocks)
            stats["wallet_paid"] = sum(bool(g["first_fee"]) for g in rows)
            values[f"{seed}/{mode}"] = stats
            guards[f"{seed}/{mode}"] = stats["wallet_paid"]>=32 and stats["paid_then_higher_tier_fielded"]>=16
            arrays[mode] = np.array([[g["placement"] for g in block] for block in blocks])
        deltas.append((arrays["cohort"]-arrays["shuffled"]).mean(1))
    bootstrap = np.random.default_rng(1943791).integers(len(KEYS), size=(20000,len(KEYS)))
    def interval(d):
        return dict(mean=float(d.mean()),ci=np.quantile(d[bootstrap].mean(1),[.025,.975]).tolist())
    equal = interval(np.mean(deltas,axis=0))
    passed = all(guards.values()) and all(d.mean()>0 for d in deltas) and equal["mean"]>=.20 and equal["ci"][0]>0
    store.freeze(OUT/"results.json",dict(absolute=values,seed={s:interval(d) for s,d in zip(market.SEEDS,deltas,strict=True)},
        equal=equal,coverage=guards,qualifies=bool(passed),cost=cost,unique_openings=1024,validation_sources=0,sealed_sources=0))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register","run"))
    mode = parser.parse_args().mode
    OUT.mkdir(parents=True,exist_ok=True)
    market.torch.set_num_threads(1)
    with mix.research.run_lock(OUT), market.base.p.replay.recover.deferred_opponent_discover(), market.order.native_support():
        if mode=="register":
            register(source_groups(market.order.study.inputs()[3]))
        else:
            run()
