"""Test whether a verified returning opponent retains its relative board strength."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from hearthstone.enums import GameTag as T, Step
from lxml import etree
import numpy as np

import extract_firestone_human_routes37_v2 as sources
import read_firestone_season15 as strict


OUT = sources.ROOT / "results/curriculum-37.2/policy-research/rival-persistence-v1"
PAUSE = Path("E:/TavernGym-runs/policy-research/buy-head-v1/pause.requested")
GHOST = (T.ONE_SIDED_GHOSTLY, T.GHOSTLY, T.OPPONENT_SIDE_GHOSTLY)


def freeze(path, obj):
    raw = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Changed frozen record {path.name}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_bytes(raw)
        temp.replace(path)


class OpponentAtTrigger(strict.Decoder):
    def __init__(self, rows):
        super().__init__()
        self.rows = {r["phase_proof"]["main_start_triggers"]: r for r in rows}
        self.recorder = self.announced = None
        self.findings = {}

    def start(self, kind, attrs):
        super().start(kind, attrs)
        if not self.nodes[-1]:
            return
        if kind == "GameEntity":
            self.announced = None
        elif kind == "Player" and attrs.get("isMainPlayer") == "true":
            player = int(attrs["id"]), int(attrs["playerID"])
            if self.recorder and self.recorder != player:
                raise ValueError("Ambiguous recorder")
            self.recorder = player
        elif kind == "Tag" and int(attrs["tag"]) in (T.PLAYER_ID, *GHOST):
            self.entity[2][int(attrs["tag"])] = int(attrs["value"])
        elif kind == "TagChange":
            eid, tag, val = (int(attrs[k]) for k in ("entity","tag","value"))
            if self.recorder and eid == self.recorder[0] and tag == T.NEXT_OPPONENT_PLAYER_ID:
                self.announced = self.raw_turn, val
            if self.round and tag in (T.PLAYER_ID, *GHOST):
                self.round.update(eid, "", {tag: val})
            if self.event in self.rows:
                row = self.rows[self.event]
                if not (eid == self.game_entity and tag == T.STEP and val == Step.MAIN_START_TRIGGERS
                        and self.round and self.round.turn == row["turn"]):
                    raise ValueError("Bank phase proof did not resolve")
                self.findings[row["turn"]] = self.identity(row)

    def identity(self, row):
        states = [s for card,s in self.round.early_heroes.values() if card == row["hero"]]
        if not states or not self.recorder or set(self.players) != {self.recorder[1], self.recorder[1]+8}:
            return "missing_hero_or_recorder"
        ids = {s.get(T.PLAYER_ID) for s in states}
        if len(ids) != 1 or not ids <= set(range(1,9)) or self.recorder[1] in ids:
            return "missing_or_ambiguous_seat"
        if any(s.get(T.ZONE) != strict.Zone.SETASIDE or s.get(T.HEALTH,0) <= s.get(T.DAMAGE,0)
               or any(s.get(tag,0) for tag in GHOST) for s in states):
            return "nonpositive_life_or_ghost_or_zone"
        seat, = ids
        if not self.announced or self.announced[0] not in range(2*row["turn"]-2,2*row["turn"]+1):
            return "no_recent_recorder_matchup"
        if self.announced[1] != seat:
            return "announced_and_declared_seats_disagree"
        return seat


def extract(meta, path, rows):
    path = Path(path)
    if sources.digest(path) != meta["sha256"]:
        raise ValueError("Training source hash changed")
    parser = OpponentAtTrigger(rows)
    etree.parse(str(path), etree.XMLParser(target=parser, resolve_entities=False, load_dtd=False, no_network=True))
    if parser.game[0] != meta["source_game"] or set(parser.findings) != {r["turn"] for r in rows}:
        raise ValueError("Source or turn proof incomplete")
    return [{"turn":r["turn"], "seat_or_reason":parser.findings[r["turn"]],
             "body":sum(u["atk"]+u["hp"] for u in r["minions"])} for r in rows]


def comparison(groups, src):
    ranked = []
    for row in groups[src]:
        if not isinstance(row["seat_or_reason"],int):
            continue
        t,x = row["turn"],row["body"]
        peers = np.asarray([q["body"] for k,g in groups.items() if k!=src for q in g if q["turn"]==t])
        if len(peers) < 10:
            continue
        rank = float(((peers<x).sum()+.5*(peers==x).sum())/len(peers))
        ranked.append((t,row["seat_or_reason"],rank))
    same,other = [],[]
    for i,(t1,s1,x1) in enumerate(ranked):
        for t2,s2,x2 in ranked[i+1:]:
            if 2<=t2-t1<=6:
                (same if s1==s2 else other).append((t1,t2,abs(x1-x2)))
    matched = []
    for a,b,gap in same:
        references = [v for l,h,v in other if abs(l-a)<=1 and abs(h-b)<=1 and abs((h-l)-(b-a))<=1]
        if references:
            matched.append(dict(t1=a,t2=b,same=gap,other=float(np.mean(references)),controls=len(references)))
    return dict(valid_seat_rows=len(ranked),same_pairs=len(same),different_pairs=len(other),matched=matched)


def summarize(groups, halves):
    paired = {s:comparison(groups,s) for s in groups}
    scores = {s:np.mean([r["other"]-r["same"] for r in x["matched"]]) for s,x in paired.items() if x["matched"]}
    rng = np.random.default_rng(416137)
    point, boot, counts = [], [], []
    for half in halves:
        v=np.array([scores[s] for s in half if s in scores])
        counts.append(len(v))
        point.append(float(v.mean()) if len(v) else None)
        if len(v):boot.append(v[rng.integers(len(v),size=(6000,len(v)))].mean(1)*len(v))
    pooled = float(np.mean(list(scores.values()))) if scores else None
    bounds = (np.quantile(sum(boot)/len(scores),[.025,.975]).tolist() if scores else None)
    return dict(counts=counts,half_estimates=point,source_equal_mean=pooled,source_cluster_interval=bounds,
                qualified=bool(min(counts)>=30 and min(point)>0 and pooled>=.04 and bounds[0]>0),
                status_counts=dict(Counter(str(r["seat_or_reason"]) if isinstance(r["seat_or_reason"],str) else "linked"
                    for g in groups.values() for r in g)),per_source=paired)


def main(mode):
    roster, paths, release = sources.roster()
    metas = {r["source_game"]:r for r in roster}
    demo = sorted(metas)[:2]
    bank = sources.pinned(sources.LOCAL/"banks/train.json",release["roles"]["train"]["sha256"])
    rows = defaultdict(list)
    for r in bank["rows"]:
        if 5<=r["turn"]<=14:rows[r["source_game"]].append(r)
    keys = sorted(set(metas)-set(demo),key=lambda s:hashlib.sha256(("seat-serial-v1/"+s).encode()).digest())
    halves = [keys[::2],keys[1::2]]
    freeze(OUT/"protocol.json",dict(code=sources.digest(Path(__file__)),bank=release["roles"]["train"]["sha256"],
        decoder=sources.digest(Path(strict.__file__)),engineering_sources=demo,halves=halves,
        question="Within verified encounters with the same actual rival seat, is temporal similarity in board strength greater than with different seats in the same source? Evidence for varying training temporal draws only; raw normal evaluation stays original.",
        identity="At strict bank main_start_triggers event, require exact bank hero copy in pretrigger own-controller SETASIDE with single explicit non-own PLAYER_ID 1..8, positive life, no observed ghost flag and agreement with recorder player entity's NEXT_OPPONENT_PLAYER_ID within current or previous two raw turns. Reconnect clears announcement. No inferred identity from portrait alone. An unmarked ghost copy with positive health cannot be ruled out.",
        comparison="T5..14 total printed atk+hp percentile vs other nonengineering sources at same turn (all accepted boards, >=10). Same seat pairs separated 2..6 turns compared with all different-seat pairs in same source, each endpoint and lag within 1. Equal weight per matched pair within each source, then source equal. Two engineering sources excluded. Two prespecified hash-balanced source halves. 6000 stratified source bootstraps. Percentile is a board-body proxy; not combat win probability.",
        gate="At least 30 usable independent sources in each half, both mean reductions >0, combined source-equal reduction >=.04, pooled two-sided 95% lower >0 before qualifying training with serial rival draws. No 40/39 and no deployment/evaluation change."))
    if mode=="register":return
    selected = demo if mode=="fixture" else keys
    groups={}
    for s in selected:
        if PAUSE.exists():return
        path=OUT/("fixture" if mode=="fixture" else "links")/(s+".json")
        if not path.exists():
            meta=metas[s]
            freeze(path,extract(meta,paths[meta["sha256"]],sorted(rows[s],key=lambda r:r["turn"])))
        groups[s]=json.loads(path.read_bytes())
    if mode=="run":freeze(OUT/"results.json",summarize(groups,halves))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","fixture","run"))
    main(cli.parse_args().mode)
