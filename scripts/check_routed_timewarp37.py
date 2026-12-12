"""Test the trained market controller on complete minor and major Timewarp shopping visits."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import check_normal_market_operator37 as market

base, study, store, mix, L, torch, np = market.base, market.order.study, market.store, market.mix, market.L, market.torch, market.np
OUT, RUN = market.OUT.parent / "routed-timewarp-v1", market.RUN.parent / "routed-timewarp-v1"
KEYS = tuple(1809735037 + 64*i for i in range(32))
WINDOWS = {"current": (), "minor": (6,), "major": (9,), "both": (6,9)}
PRIMARY = ("major", "both")


def register():
    previous = mix.read(market.OUT / "results.json")
    if not previous["qualifies"]:
        raise ValueError("The market component has no verified transfer gain")
    store.freeze(OUT / "protocol.json", dict(
        implementation=market.r.train.sha(Path(__file__)), router=market.r.train.sha(Path(market.__file__)),
        weights=market.r.train.sha(market.OUT / "transfer/protocol.json"), bank=study.r.train.sha(market.c.direct.pilot.DATA / "banks/train.json"),
        trigger=market.r.train.sha(market.OUT / "warbands/results.json"), prior=market.r.train.sha(market.OUT / "results.json"),
        engine=study.repair.NEW, seeds=market.SEEDS, keys=KEYS, windows=WINDOWS,
        rationale="Normal market transfer improved placement but excluded special prompts. The mature trader learned the full original native visits during its own training. Its ordinary markets close with bodies near the field at T8 and far behind by T10. T9 contains a major seasonal shopping visit. This locates a possible intervention without attributing the observed growth gap to the visit. Prior single-option fitted choices, importance-weighted bundles and seasonal follow-through did not test this independently trained end-to-end operator working together with its own ordinary buying and deployment.",
        policy="From every normal start use the existing full native early1536 package. Only at elective owner decisions with public pending kind 8 on native turn 6 or 9 as assigned, choose the mature 1536 operator's greedy legal option for each decision of the entire visit. Leave is permitted. The current arm delegates no visits. All other prompt kinds, hero, normal gold payment/hold, roster, investment and revisit rules are preserved. No forward search, tiers, compulsory spending, future or opponent features. No choice labels. Only the original native mask and chronological public features, visible cards, hero and own history.",
        engineering="On 32 known training openings per seed current must reproduce all stored actions, source schedules, placements, first payment and EID acquisitions. Each seed needs both minor and major menus with real competing offers and a mature recommendation different from current on at least two distinct origins in each visit, judged only on the unchanged current trajectory. Otherwise close as insufficient without collecting a new panel.",
        protocol="1024 new normal 185-bank openings per seed, shared by all four arms and both seeds. Keep all origins irrespective of survival to T6/9, change, first or expenditure. At identical full public menu and chronology replay the actual incumbent action until the mature trader chooses a different action at an eligible visit; count float-batch alignments. After that use that arm's own free trajectory. Archive actual prompt choices, visible options, Chronum, advertised cost, leave and native outcomes. Market spending in Chronum distinct from native gold debits for tavern upgrades.",
        test="Primary major vs current and both vs current. Each seed must show positive raw rank gain, >=32 effective changed origins, >=32 genuine fees, >=16 post-fee higher-tier same-entity deployments, >=1 first and not fewer firsts than current. Top4/eighth point guards within 2pp. Equal-seed gain >=.08 and lower simultaneous two-comparison 97.5% root-paired bootstrap above zero. Prefer both unless major alone qualifies or qualified major beats qualified both by >=.05 pooled with strictly positive points each. Minor-only and rank difference of differences describe interaction; never substitute these for the two primary tests. On pass require new unconstrained free play against both original parents and field protection. No independent formal or sealed exposure."))


class VisitPolicy(market.MarketPolicy):
    def __init__(self, actors, donor, seed, key, window, reference):
        super().__init__(actors, donor, "early1536", seed, key, None)
        self.window = window
        self.common = reference
        self.trace = [{} for _ in range(32)]
        self.visits = [[] for _ in range(32)]
        self.split = [None] * 32

    def forward(self, f, ids, mask, hero):
        result = super().forward(f, ids, mask, hero)
        visit = (f[:, L.F["pending"][0]+8] > 0) & torch.isin((20*f[:,0]).round().long(), torch.tensor([6,9]))
        donor_choice = self.trader(f,ids,mask,hero).masked_fill(~mask,-torch.inf).log_softmax(1).argmax(1) if visit.any() else None
        offset = L.C["board"][0]
        lo,hi = L.C["choice"]
        for j,slot in enumerate(self.slots):
            lane, at = slot//8, int(self.at[slot//8])
            action = int(self.proposed[j])
            sig = None
            if self.common is None or self.split[lane] is None:
                sig = market.fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
                if self.common is None:
                    self.trace[lane][at] = (sig,action)
                else:
                    expected, original = self.common[lane][at]
                    if expected != sig or not mask[j,original]:
                        raise ValueError("Unequal public prefix before first seasonal intervention")
                    self.tie_alignments[lane] += action != original
                    action = original
            if visit[j]:
                t = self.turns[lane]
                legal = torch.where(mask[j])[0].tolist()
                if not all(L.A_CHOOSE <= a < L.A_PLAY for a in legal):
                    raise ValueError("Timewarp prompt has an unsupported legal action")
                options = f[j,slice(*L.F["choice"])].reshape(L.N_CHOICE,L.ITEM_F)
                cards = ids[j,lo-offset:hi-offset]
                alternatives = [[a,int(cards[a-L.A_CHOOSE]),round(5*float(options[a-L.A_CHOOSE,2]))] for a in legal]
                cash = round(4*float(f[j,41]))
                if any(price > cash or price < 0 for _,_,price in alternatives):
                    raise ValueError("Unaffordable candidate in a native Timewarp menu")
                proposed = int(donor_choice[j])
                chosen = proposed if t in self.window else action
                self.visits[lane].append(dict(at=at,turn=t,chronum=cash,legal=alternatives,current=action,donor=proposed,
                                               executed=chosen,offered_change=proposed!=action))
                if chosen != action and self.split[lane] is None:
                    self.split[lane] = dict(at=at,turn=t,public_hash=sig,original=action,chosen=chosen)
                action = chosen
            self.proposed[j] = action
            result[j].zero_()
            result[j,action] = 1.
        return result


def play(field, cat, actors, donor, s, key, role, common):
    controller = VisitPolicy(actors, donor, s, key, WINDOWS[role], common)
    with patch.object(market,"MarketPolicy",return_value=controller):
        rows, cost = market.play(field,cat,actors,donor,"early1536",s,key)
    for h,g in enumerate(rows):
        g.update(visits=controller.visits[h], first_visit_change=controller.split[h])
        for v in g["visits"]:
            if g["actions"][v["at"]] != v["executed"]:
                raise ValueError("Chronological elective seasonal choice did not execute")
    return rows,cost,controller.trace


def verify(current, rows):
    for a,b in zip(current,rows,strict=True):
        if a["native_seed"] != b["native_seed"]:
            raise ValueError("Paired lobby changed")
        event = b["first_visit_change"]
        if event is None:
            if any(a[k]!=b[k] for k in ("actions","sources","placement","first_fee","acquisitions")):
                raise ValueError("Untreated lobby changed")
        else:
            t = event["at"]
            if a["actions"][:t]!=b["actions"][:t] or a["actions"][t]!=event["original"] or b["actions"][t]!=event["chosen"]:
                raise ValueError("First changed action was outside the assigned native visit")


def fixture(field, cat, actors, donor, s):
    dst = OUT / str(s) / "engineering.json"
    if dst.exists(): return mix.read(dst)
    ref = mix.read(market.OUT / str(s) / "block-000.json")
    expected = market.archive(Path(ref["path"]),ref["sha256"])["early1536"]
    current,cost,common = play(field,cat,actors,donor,s,market.KEYS[0],"current",None)
    verify(expected,current)
    reached = {t:sum(any(v["turn"]==t for v in g["visits"]) for g in current) for t in (6,9)}
    changed = {t:sum(any(v["turn"]==t and v["offered_change"] for v in g["visits"]) for g in current) for t in (6,9)}
    both, used, _ = play(field,cat,actors,donor,s,market.KEYS[0],"both",common)
    verify(current,both)
    record = dict(reference=ref["sha256"], matched=32, reached=reached, differing_recommendations=changed,
                  enough=min(changed.values())>=2, real_changed=sum(g["first_visit_change"] is not None for g in both),
                  cost=dict(current=cost,both=used))
    store.freeze(dst,record)
    return record


def interval(values):
    rng = np.random.default_rng(18041173)
    draws = np.concatenate([values[rng.integers(len(values),size=(200,len(values)))].mean(1) for _ in range(100)])
    return dict(mean=float(values.mean()),ci=np.quantile(draws,[.0125,.9875]).tolist())


def visit_stats(rows):
    output = {}
    for t in (6,9):
        groups=[[e for e in g["visits"] if e["turn"]==t] for g in rows]
        events=[e for group in groups for e in group]
        chosen=[next(v for v in e["legal"] if v[0]==e["executed"]) for e in events]
        output[str(t)] = dict(roots=sum(bool(group) for group in groups),elective_choices=len(events),
                              bought=sum(card!=0 for _,card,_ in chosen),posted_chronum=sum(price for _,_,price in chosen),
                              leave=sum(card==0 for _,card,_ in chosen), by_card=dict(Counter(str(card) for _,card,_ in chosen)))
    return output


def evaluate():
    absolute, paired, gates, identity, costs = {}, {}, {}, None, Counter()
    effects = {k:[] for k in ("minor","major","both","interaction","major_over_both")}
    for s in market.SEEDS:
        panels = {role:[] for role in WINDOWS}
        for i,key in enumerate(KEYS):
            ix = mix.read(OUT / str(s) / f"block-{i:03}.json")
            if ix["key"] != key: raise ValueError("Unscheduled seasonal opening")
            batch = market.archive(Path(ix["path"]),ix["sha256"])
            for role in WINDOWS:
                panels[role].append(batch[role])
                verify(batch["current"],batch[role])
                costs.update(ix["cost"][role])
        base.source_parity(panels)
        ranks = {}
        for role,blocks in panels.items():
            rows = sum(blocks,[])
            ids = [g["native_seed"] for g in rows]
            if len(set(ids))!=1024 or identity is not None and ids!=identity: raise ValueError("Incomplete or unmatched cohort")
            identity = ids
            ranks[role] = np.array([g["placement"] for g in rows])
            absolute[f"{s}/{role}"] = dict(market.exam.assess.summarize(blocks),wallet_paid=sum(bool(g["first_fee"]) for g in rows),
                changed=sum(bool(g["first_visit_change"]) for g in rows),visits=visit_stats(rows),alignments=sum(g["tie_alignments"] for g in rows))
        gains = {k:ranks["current"]-ranks[k] for k in WINDOWS if k!="current"}
        gains["interaction"] = gains["both"]-gains["minor"]-gains["major"]
        gains["major_over_both"] = ranks["both"]-ranks["major"]
        warm = absolute[f"{s}/current"]
        for k,v in gains.items():
            paired[f"{s}/{k}"] = interval(v)
            effects[k].append(v)
        for role in PRIMARY:
            now = absolute[f"{s}/{role}"]
            gates[f"{s}/{role}"] = dict(points=bool(gains[role].mean()>0),changed=now["changed"]>=32,
                paid=now["wallet_paid"]>=32,higher=now["paid_then_higher_tier_fielded"]>=16,
                first=now["first"]>=max(1,warm["first"]),top4=now["top4"]>=warm["top4"]-.02*1024,
                eighth=now["eighth"]<=warm["eighth"]+.02*1024)
    equal = {k:interval(np.mean(v,axis=0)) for k,v in effects.items()}
    eligible = {k:all(all(gates[f"{s}/{k}"].values()) for s in market.SEEDS)
                and equal[k]["mean"]>=.08 and equal[k]["ci"][0]>0 for k in PRIMARY}
    preferred = "both" if eligible["both"] else None
    if eligible["major"] and (not preferred or (equal["major_over_both"]["mean"]>=.05
        and all(x.mean()>0 for x in effects["major_over_both"]))): preferred = "major"
    store.freeze(OUT / "results.json", dict(protocol=market.r.train.sha(OUT/"protocol.json"),absolute=absolute,paired=paired,
                 equal=equal,gates=gates,eligible=eligible,selected=preferred,cost=dict(costs),sealed_sources=0))


def run(mode):
    field,cat,_,_ = study.inputs()
    actors = {s:market.mid.actors(cat,s) for s in market.SEEDS}
    donors = {s:study.restore(cat,"ordinary",s,1536)[0].eval() for s in market.SEEDS}
    checks = [fixture(field,cat,actors[s],donors[s],s) for s in market.SEEDS]
    if any(not row["enough"] for row in checks):
        store.freeze(OUT/"insufficient.json",dict(reason="Mature operator did not exercise enough different seasonal choices on the registered fixtures",new_openings=0))
        return
    if mode=="engineering" or (OUT/"results.json").exists(): return
    for i,key in enumerate(KEYS):
        for s in market.SEEDS:
            if base.paused(): return
            dst = OUT / str(s) / f"block-{i:03}.json"
            if dst.exists(): continue
            batch,cost,common = {},{},None
            for role in WINDOWS:
                rows,cost[role],trace = play(field,cat,actors[s],donors[s],s,key,role,common)
                if role=="current": common=trace
                batch[role]=rows
                verify(batch["current"],rows)
            base.source_parity({k:[v] for k,v in batch.items()})
            path=RUN/str(s)/f"block-{i:03}.json.gz"
            sha=market.c.gzip_write(path,batch)
            store.freeze(dst,dict(key=key,path=str(path),sha256=sha,cost=cost))
            print(s,i,flush=True)
    evaluate()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","run"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        register()
        if mode!="register": run(mode)
