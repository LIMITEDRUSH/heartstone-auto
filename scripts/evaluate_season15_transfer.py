"""Transfer paper-patch checkpoints by card identity and test them on the 37.2 simulator."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch

from train_stage_a import write_json


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path.home() / ".local/share/heartstone-stage-a"
S15 = Path.home() / ".local/share/heartstone-37.2"


def season15_rules():
    from bgagent.rules import rules_config
    return {**rules_config("full"), "timewarp_enabled": True}


def checkpoint_text_vectors(path, old_catalog, catalog):
    if path is None:
        return None
    import taverngym
    from paper_card_features import features, with_keywords
    side = torch.load(path, weights_only=True, map_location="cpu")
    vectors = []
    for cards, src, size in ((old_catalog, STAGE / "AutoTavern", len(old_catalog) + 2),
                             (catalog, S15 / "alternative", taverngym.N_CARDS + 1)):
        table = src / "crates/taverngym/data/cards.json"
        x, _ = features(with_keywords(cards, table), size, idf=side["idf"].numpy())
        vectors.append(x @ side["projection"])
    return vectors


def signature(card):
    tokens = set(re.findall(r"[a-z]+", card["text"].lower()))
    tokens.update("race:" + x for x in card["races"])
    tokens.add("tier:" + str(card["tier"]))
    return tokens


def card_mapping(old, new):
    index = {c["id"]:c for c in old}
    eligible = [c for c in old if c["implemented"] or c["hero_power_scripted"]]
    features = {c["id"]:signature(c) for c in eligible}
    counts = Counter(k for row in features.values() for k in row)
    weights = {k:1+np.log((1+len(eligible))/(1+v)) for k,v in counts.items()}
    mapping, use = {}, Counter()
    for card in new:
        key = card["id"]
        if key in index:
            mapping[card["cid"]+1] = [index[key]["cid"]+1]
            use["same_card_id"] += 1
            continue
        candidates = [c for c in eligible if c["kind"] == card["kind"] and
                      bool(c["normal_id"]) == bool(card["normal_id"])]
        if not candidates:
            mapping[card["cid"]+1] = [0]
            use["no_donors"] += 1
            continue
        target = signature(card)
        def similarity(other):
            pool = features[other["id"]]
            return sum(weights.get(k,1.) for k in sorted(target & pool)) / max(
                1.,sum(weights.get(k,1.) for k in sorted(target | pool)))
        neighbors = sorted(candidates, key=lambda c:(-similarity(c), c["id"]))[:3]
        mapping[card["cid"]+1] = [c["cid"]+1 for c in neighbors]
        use["card_type_and_rules"] += 1
    return mapping, dict(use)


def transfer(path, mapping, text_vectors=None):
    from bgagent.model import TavernNet
    from bgagent.policy import model_config_from
    blob = torch.load(path,map_location="cpu",weights_only=True)
    model = TavernNet(model_config_from(blob))
    old, new = blob["model"], model.state_dict()
    for key, target in new.items():
        value = old[key]
        if key == "card.weight":
            target.zero_()
            if text_vectors is not None:
                old_text, new_text = text_vectors
                value = value - old_text
            for row, source in mapping.items():
                target[row] = value[source].mean(0)
            if text_vectors is not None:
                target += new_text
        elif key in ("minion_in.weight", "item_in.weight"):
            # v36: 8 stats, 12 keywords, 11 races. v37 adds Resilient before races,
            # then two Mission fields. Items prepend the same nine header fields.
            header = 9 if key == "item_in.weight" else 0
            start = header + 20
            assert value.shape[1] == header + 31 and target.shape[1] == header + 34
            target.zero_()
            target[:, :start] = value[:, :start]
            target[:, start+1:start+12] = value[:, start:]
        else:
            if target.shape != value.shape:
                raise ValueError(f"Incompatible weight {key}")
            target.copy_(value)
    model.load_state_dict(new)
    return model.eval()


def recorded_exam(path, catalog):
    from bgagent.replay import Board, EntryBuilder, Minion
    rows = json.loads(path.read_bytes())["rows"]
    cards = {c["id"]:c for c in catalog}
    builder = EntryBuilder()
    builder.kw_bit["RESILIENT"] = 1 << 12  # native 37.2 Kw::RESILIENT
    builder.tag_mask |= builder.kw_bit["RESILIENT"]
    bank, rejects = defaultdict(list), Counter()
    for row in rows:
        units, expected = [], []
        for raw in row["minions"]:
            c = cards.get(raw["card"])
            if not c or not c["implemented"]:
                break
            key = c["normal_id"] or c["id"]
            form = cards[key]["golden_id"] if raw["golden"] else key
            if form not in cards or not cards[form]["implemented"]:
                break
            units.append(Minion(key, raw["atk"], raw["hp"], raw["golden"], raw["keywords"]))
            expected.append(cards[form]["cid"])
        if len(units)!=len(row["minions"]):
            rejects["unsupported_card"] += 1
            continue
        entry = builder.entry(Board(row["turn"], "opponent", row["hero"], row["tier"], units))
        if not entry or [m["card"] for m in entry["board"]]!=expected:
            raise ValueError("37.2 replay conversion changed the board")
        for m,raw in zip(entry["board"],units,strict=True):
            if (m["atk"],m["hp"],bool(m["kw"] & (1 << 12))) != (raw.atk,raw.hp,"RESILIENT" in raw.keywords):
                raise ValueError("37.2 replay conversion changed visible stats or Resilient")
        bank[row["turn"]].append(entry)
    if not bank:
        raise ValueError("No usable 37.2 boards")
    return dict(bank),dict(unique_boards=sum(map(len,bank.values())),turns=sorted(bank),rejected=dict(rejects))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=["A1","C1","D1","E1","F1","G1"])
    parser.add_argument("--observed-boards",action="store_true",help="use held-out, release-build player boards")
    args = parser.parse_args()
    # Read the old native catalog in an isolated interpreter before importing the new extension.
    old = json.loads(subprocess.check_output([sys.executable,"-X","utf8","-c",
          "import taverngym as t; assert t.game_version().startswith('36.6.3.'); print(t.catalog_json())"]))
    sys.path.insert(0, str(S15 / ".venv/Lib/site-packages"))
    import taverngym
    from bgagent import layout
    from optimize_recorded_boards import evaluate_games, compare, sha
    from train_library_ppo import stats
    if not taverngym.build_is_current(S15/"alternative") or taverngym.game_version() != "37.2.0.258741":
        raise ValueError("Install the verified 37.2 extension")
    assert (layout.MINION_F, layout.ITEM_F, layout.N_ACTIONS) == (34,43,245)
    version = taverngym.build_info()["source_hash"]
    catalog = json.loads(taverngym.catalog_json())
    mapping, counts = card_mapping(old,catalog)
    source = ROOT / "results/patch-37.2/transfer"
    out = ROOT / "results/diagnosis-37.2/transfer-timewarp" / ("recorded" if args.observed_boards else "native")
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    seed, games = 99_000_000, 192
    bank, exam = None, "seven built-in bots"
    if args.observed_boards:
        data = source / "exam-boards.json"
        bank, info = recorded_exam(data, catalog)
        exam = dict(index_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),**info)
        seed, games = 99_100_000, 128
    for name in args.names:
        dirs = {"A1":"stage-a","C1":"stage-c","D1":"stage-d","E1":"stage-e","F1":"stage-f","G1":"stage-g"}
        path = ROOT / "results" / dirs[name] / "policy.pt"
        report = out / f"{name}.json"
        fingerprint = sha(path)
        side_path = path.parent / "card-features.pt" if name == "F1" else None
        feature_hash = sha(side_path) if side_path else None
        if report.exists():
            saved = json.loads(report.read_bytes())
            if saved.get("rules") == season15_rules() and (saved["native_hash"], saved["source_sha256"], saved["seed"], saved["games"],
                    saved.get("exam","seven built-in bots"), saved.get("card_features_sha256")) == (version,fingerprint,seed,games,exam,feature_hash):
                continue
        text_vectors = checkpoint_text_vectors(side_path, old, catalog)
        model = transfer(path, mapping, text_vectors)
        placements = evaluate_games(model.cuda(), bank, seed, games, config=season15_rules())
        write_json(report, dict(source_sha256=fingerprint,card_features_sha256=feature_hash,native_hash=version,seed=seed,games=games,
            card_initialization=counts, rules=season15_rules(), exam=exam, placements=placements, summary=stats(placements)))
        print(name, stats(placements), flush=True)
    labels = ("A1","C1","D1","E1","F1")
    if (out/"G1.json").is_file():
        labels += ("G1",)
    if all((out/f"{name}.json").exists() for name in labels):
        records = {n:json.loads((out/f"{n}.json").read_bytes()) for n in labels}
        assert all(r["native_hash"] == version and r["seed"] == seed and r["games"] == games for r in records.values())
        write_json(out/"summary.json",dict(native_hash=version,seed=seed,games_per_model=games,exam=exam,rules=season15_rules(),
            summary={n:r["summary"] for n,r in records.items()},
            paired_vs_A1={n:compare(r["placements"], records["A1"]["placements"]) for n,r in records.items() if n!="A1"},
            adaptation="No 37.2 gradient updates. Match card IDs and use typed text donors for missing IDs. F1 reapplies its learned printed-card and text projections to 37.2 definitions. New numeric feature weights start at zero."))


if __name__ == "__main__":
    main()
