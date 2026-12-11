"""Frozen Firestone export adapter for partial-observation prediction."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/curriculum-37.2"
INPUT = RESULTS / "training-audit-2026-12-10/recruit-behavior-validator"
OUT = RESULTS / "partial-behavior-offline-2026-12-11"
INPUT_FILES = ("coverage-by-source.csv", "partial-behavior.jsonl.gz", "continuous-windows.jsonl.gz")
PARTITIONS = ("train", "dev", "test")
FAMILIES = ("buy_minion", "buy_spell", "cast_spell", "choose_entities", "freeze",
            "hero_power", "play_minion", "refresh", "sell", "upgrade")
SCHEMA = "firestone-37.2-own-visible-partial-v1"
ACTION_SCOPE = "observed_recruit_action_family"
START = "START"
ZONES = ("board", "hand", "shop")
NUMERIC = (("atk", 20), ("health", 20), ("damage", 20), ("cost", 10),
           ("premium", 3), ("printed_tier", 6), ("position", 10), ("type", 10))
INTEGRITY = ("all_cards_known", "all_positions_observed", "positions_unique")
ATTACHMENT_SHA = "e90a6abc99a29459f4841ee3a6d2d4892c1962e33e18a874c9367cbe2c714536"
CONFIG = dict(purpose="partial_observation_behavior_prediction", split_seed=20261211,
              split_target_sources=dict(train=129, dev=28, test=28),
              families=list(FAMILIES), model_init_seeds=[41011, 41023], history_max_decisions=8,
              hidden_size=64, gru_layers=1, dropout=0.1, batch_size=128, optimizer="AdamW",
              learning_rate=3e-4, weight_decay=1e-4, gradient_clip_norm=1.0,
              max_epochs_per_seed=10, max_optimizer_steps_per_seed=1000,
              max_optimizer_steps_total=2000, early_stopping_patience_epochs=3,
              dev_selection_metric="source_equal_weight_family_nll", target_loss_weight=0.5,
              baseline_alpha=1.0, bootstrap_replicates=10000, bootstrap_seed=79021,
              device="cpu", torch_threads=2, attachment_sha256=ATTACHMENT_SHA)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    intermediate = path.with_suffix(path.suffix + ".tmp")
    intermediate.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                       allow_nan=False) + "\n", encoding="utf-8")
    intermediate.replace(path)


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def input_hashes():
    execution = read_json(INPUT / "execution.json")
    require(execution["contract_id"] == "firestone-37.2-continuous-recruit-validator-v1"
            and execution["observed"]["source_games"] == 185
            and execution["observed"]["decisions"] == 20051
            and execution["purposes"]["policy_action_type"]["satisfied"] == 18949
            and execution["purposes"]["policy_unique_entity_target"]["satisfied"] == 15269,
            "Not the admitted 185-source static export")
    inputs = {name: sha(INPUT / name) for name in INPUT_FILES}
    require(inputs == {name: execution["output_sha256"][name] for name in INPUT_FILES},
            "Static export hash mismatch")
    return dict(**inputs, **{"execution.json": sha(INPUT / "execution.json")},
                source_set_sha256=execution["inputs"]["source_set_sha256"])


def split(inputs):
    with (INPUT / "coverage-by-source.csv").open(encoding="utf-8", newline="") as stream:
        allowed = list(csv.DictReader(stream))
    require(all(row["role"] == "train" and row["build"] == "258741" for row in allowed),
            "Only the original training export may be used")
    locals_by_id = {row["source_game"]: row for row in allowed}
    require(len(allowed) == len(locals_by_id) == 185
            and hashlib.sha256(("\n".join(sorted(locals_by_id)) + "\n").encode()).hexdigest()
            == inputs["source_set_sha256"], "Source roster mismatch")
    groups = group_sources(allowed)
    ordered = sorted(groups)
    random.Random(CONFIG["split_seed"]).shuffle(ordered)
    target = CONFIG["split_target_sources"]
    remaining = target.copy()
    manifest = []
    for group in ordered:
        members = groups[group]
        eligible = [name for name in PARTITIONS if remaining[name] >= len(members)]
        if eligible:
            name = max(eligible, key=lambda name: remaining[name] / target[name])
        else:
            name = max(PARTITIONS, key=remaining.get)
        remaining[name] -= len(members)
        manifest.extend(dict(source_game=r["source_game"], recorder_group=r["recorder_group"] or None,
                             grouping_component=group, source_sha256=r["source_sha256"],
                             v2_cache_sha256=r["v2_cache_sha256"], partition=name) for r in members)
    manifest.sort(key=lambda r: r["source_game"])
    return dict(split_seed=CONFIG["split_seed"], input_hashes=inputs, target_sources=target,
                grouping_rule="connected source hashes or known recorder linkage; unknown only by source",
                sources=manifest, source_counts=dict(Counter(r["partition"] for r in manifest)),
                group_counts={name: len({r["grouping_component"] for r in manifest if r["partition"] == name})
                              for name in PARTITIONS})


def group_sources(rows):
    # A duplicate file can join two apparent recorder groups, so use connected components.
    parent = {r["source_game"]: r["source_game"] for r in rows}
    first = {}

    def root(source):
        while parent[source] != source:
            source = parent[source]
        return source

    for row in sorted(rows, key=lambda r: r["source_game"]):
        for key in ("source_sha256", "recorder_group"):
            if row[key]:
                link = (key, row[key])
                a, b = sorted((root(row["source_game"]), root(first.setdefault(link, row["source_game"]))))
                parent[b] = a
    groups = defaultdict(list)
    for row in rows:
        groups[root(row["source_game"])].append(row)
    return groups


def semantic_entity(entity, slot=None):
    """Only current public card ID and visible properties. No wire entity ID."""
    card = entity.get("card")
    card = card if isinstance(card, str) and card else None
    values, known = [], []
    for key, scale in NUMERIC:
        value = slot if slot is not None and key == "position" else entity.get(key)
        finite = type(value) in (int, float, bool) and np.isfinite(value)
        values.append(float(np.arcsinh(value / scale)) if finite else 0.0)
        known.append(float(finite))
    return card, tuple(values + known)


def shared_features(row):
    fields = row["observations"]["fields"]
    hero, tier = fields["own_hero"]["value"], fields["tier"]["value"]
    turn = row["timing"]["turn"]
    require(type(turn) is int and 1 <= turn <= 10, "Decision outside frozen turn scope")
    zones = []
    for name in ZONES:
        field = fields[name]
        shown = field["value"]
        ordered = sorted((semantic_entity(e) for e in shown or () if e),
                         key=lambda entity: (entity[0] or "", entity[1]))
        meta = (float(isinstance(shown, list)), *(float(field.get("integrity", {}).get(key) is True)
                                                 for key in INTEGRITY))
        zones.append((ordered, meta))
    return dict(turn=turn, tier=tier if type(tier) is int and 1 <= tier <= 6 else 0,
                hero=hero if isinstance(hero, str) and hero else None, zones=zones)


def action_target(row):
    scope = row["qualification"]["policy_supervision"]["action_type"]
    if scope["status"] != "satisfied":
        return None
    family = row["action"]["action_type"]
    require(scope["observation_schema_id"] == SCHEMA and scope["label_scope"] == ACTION_SCOPE
            and family == row["normalized_v2_family"] and family in FAMILIES,
            "Action-family qualification changed")
    return family


def check_split(manifest):
    require(manifest["split_seed"] == CONFIG["split_seed"], "Incorrect split seed")
    sources = {}
    first = {}
    for slot in manifest["sources"]:
        source, part = slot["source_game"], slot["partition"]
        require(source not in sources and part in PARTITIONS, "Repeated or unassigned source")
        sources[source] = slot
        for key in ("source_sha256", "recorder_group", "grouping_component"):
            if slot[key]:
                require(first.setdefault((key, slot[key]), part) == part, "Duplicate or recorder group leaked")
    require(len(sources) == 185 and set(r["partition"] for r in sources.values()) == set(PARTITIONS),
            "Incomplete split")
    return sources


def load_examples(manifest, entity_label):
    """Read the pinned export once. Construct histories only after the source manifest exists."""
    slots = check_split(manifest)
    examples, every = {}, {}
    ordinal_before = {}
    counts = {part: Counter() for part in PARTITIONS}
    entity_reasons = {part: Counter() for part in PARTITIONS}
    for row in json_lines(INPUT / "partial-behavior.jsonl.gz"):
        source, decision = row["source_game"], row["decision_id"]
        slot = slots[source]
        part = slot["partition"]
        provenance, timing = row["source"], row["timing"]
        ordinal = timing["ordinal"]
        require(provenance["role"] == "train" and provenance["source_game"] == source
                and provenance["recorder_group"] == slot["recorder_group"]
                and provenance["source_sha256"] == slot["source_sha256"]
                and provenance["v2_cache_sha256"] == slot["v2_cache_sha256"]
                and decision == f"{source}:{ordinal}" and decision not in every
                and ordinal_before.get(source, 0) < ordinal, "Invalid source binding or duplicate decision")
        previous_id = f"{source}:{ordinal_before[source]}" if source in ordinal_before else None
        ordinal_before[source] = ordinal
        every[decision] = (source, timing["turn"], timing["segment"], previous_id)
        counts[part]["mapped_decisions"] += 1
        family = action_target(row)
        source_entity = row["qualification"]["policy_supervision"]["unique_entity_target"]["status"] == "satisfied"
        counts[part]["original_unique_entities"] += source_entity
        if family is None:
            if source_entity:
                entity_reasons[part]["family_not_certified"] += 1
            continue
        frame = shared_features(row)
        zone, candidates, target, reason = entity_label(row, family) if source_entity else (None, [], None, None)
        if source_entity and reason:
            entity_reasons[part][reason] += 1
        if source_entity:
            require((reason is None) == (target is not None), "Missing entity gate disposition")
        if target is not None:
            counts[part]["pointer_targets"] += 1
            counts[part]["pointer_at_least_two"] += len(candidates) >= 2
        counts[part]["family_targets"] += 1
        examples[decision] = dict(decision_id=decision, source_game=source,
            recorder_group=slot["recorder_group"], family=family, turn=frame["turn"], hero=frame["hero"],
            entity_zone=zone, entity_target=target, entity_slots=[e["slot"] for e in candidates],
            candidate_cards=[e.get("card") for e in candidates],
            candidate_features=[semantic_entity(e, slot=e["slot"]) for e in candidates], frame=frame)
    require(len(every) == 20051 and len(examples) == 18949
            and {item[0] for item in every.values()} == slots.keys()
            and {r["family"] for r in examples.values()} == set(FAMILIES)
            and sum(v["original_unique_entities"] for v in counts.values()) == 15269,
            "Export/target census changed")
    predecessor, window_counts = read_history_windows(slots, every, examples)
    for decision, r in examples.items():
        history = [decision]
        last = predecessor.get(decision)
        r["previous_family"] = examples[last]["family"] if last else START
        while last and len(history) < CONFIG["history_max_decisions"]:
            history.append(last)
            last = predecessor.get(last)
        r["history"] = history[::-1]
    counts = {part: dict(counts[part], **window_counts[part], entity_exclusions=dict(entity_reasons[part]))
              for part in PARTITIONS}
    partitions = {part: [] for part in PARTITIONS}
    for row in examples.values():
        partitions[slots[row["source_game"]]["partition"]].append(row)
    return partitions, counts


def read_history_windows(slots, every, examples):
    predecessor = {}
    visited_windows = set()
    counts = {part: Counter() for part in PARTITIONS}
    for w in json_lines(INPUT / "continuous-windows.jsonl.gz"):
        ids, source = w["decision_ids"], w["source_game"]
        require(w["window_id"] not in visited_windows and ids
                and w["source_sha256"] == slots[source]["source_sha256"]
                and all(every[d][0] == source for d in ids), "Window crosses source or digest")
        visited_windows.add(w["window_id"])
        part = slots[source]["partition"]
        counts[part]["all_window_rows"] += 1
        if w["kind"] != "observation_action_window" or w["scope"] != "action_type":
            continue
        require(w["qualification"]["continuous_window"]["status"] == "satisfied"
                and w["observation_schema_id"] == SCHEMA and w["label_scope"] == ACTION_SCOPE
                and len(ids) > 1 and all(d in examples for d in ids), "Uncertified family window")
        counts[part]["action_family_windows"] += 1
        for left, right in zip(ids, ids[1:]):
            require(every[right][3] == left and every[left][2] == every[right][2]
                    and predecessor.setdefault(right, left) == left,
                    "Window history crosses a missing decision or reconnect")
    require(len(visited_windows) == 27345 and sum(c["action_family_windows"] for c in counts.values()) == 2033,
            "Audit export window census changed")
    return predecessor, counts


def vocabulary(train):
    heroes = {r["hero"] for r in train if r["hero"]}
    cards = {card for r in train for zone, _ in r["frame"]["zones"] for card, _ in zone if card}
    cards.update(card for r in train for card, _ in r["candidate_features"] if card)
    return dict(heroes={hero: i for i, hero in enumerate(sorted(heroes), 2)},
                cards={card: i for i, card in enumerate(sorted(cards), 2)})


def encode(rows, vocab):
    n = len(rows)
    zone_width = max(1, max(len(region) for r in rows for region, _ in r["frame"]["zones"]))
    candidate_width = max(1, max(len(r["candidate_features"]) for r in rows))
    arrays = dict(
        history=np.zeros((n, CONFIG["history_max_decisions"]), dtype=np.int64),
        lengths=np.zeros(n, dtype=np.int64), step_ids=np.zeros((n+1, 4), dtype=np.int64),
        zone_card=np.zeros((n+1, 3, zone_width), dtype=np.int64),
        zone_numeric=np.zeros((n+1, 3, zone_width, 16), dtype=np.float32),
        zone_present=np.zeros((n+1, 3, zone_width), dtype=np.bool_),
        zone_meta=np.zeros((n+1, 3, 4), dtype=np.float32),
        family_y=np.zeros(n, dtype=np.int64), entity_card=np.zeros((n, candidate_width), dtype=np.int64),
        entity_numeric=np.zeros((n, candidate_width, 16), dtype=np.float32),
        entity_mask=np.zeros((n, candidate_width), dtype=np.bool_),
        entity_y=np.full(n, -1, dtype=np.int64),
    )
    ids = {r["decision_id"]: i for i, r in enumerate(rows, 1)}
    require(len(ids) == n, "Target duplication in prepared partition")
    labels = {f: i for i, f in enumerate((*FAMILIES, START))}
    card_id, hero_id = vocab["cards"], vocab["heroes"]
    for j, r in enumerate(rows):
        i, frame = j+1, r["frame"]
        sequence = [ids[d] for d in r["history"]]
        require(1 <= len(sequence) <= CONFIG["history_max_decisions"] and sequence[-1] == i
                and all(a < b for a, b in zip(sequence, sequence[1:])),
                "Noncausal or missing target history")
        arrays["history"][j, :len(sequence)] = sequence
        arrays["lengths"][j] = len(sequence)
        arrays["step_ids"][i] = (frame["turn"], frame["tier"],
                                 hero_id.get(r["hero"], 1) if r["hero"] else 0,
                                 labels[r["previous_family"]])
        arrays["family_y"][j] = labels[r["family"]]
        for z, (region, meta) in enumerate(frame["zones"]):
            arrays["zone_meta"][i, z] = meta
            for e, (card, features) in enumerate(region):
                arrays["zone_card"][i, z, e] = card_id.get(card, 1) if card else 0
                arrays["zone_numeric"][i, z, e] = features
                arrays["zone_present"][i, z, e] = True
        if r["entity_target"] is not None:
            require(0 <= r["entity_target"] < len(r["candidate_features"]), "Entity target absent")
            arrays["entity_y"][j] = r["entity_target"]
            for e, (card, features) in enumerate(r["candidate_features"]):
                arrays["entity_card"][j, e] = card_id.get(card, 1) if card else 0
                arrays["entity_numeric"][j, e] = features
                arrays["entity_mask"][j, e] = True
    metadata = [{k: v for k, v in r.items() if k not in ("frame", "candidate_features")} for r in rows]
    return dict(rows=metadata, tensors=arrays)


def write_partition(out, name, partition):
    write_json(out / f"{name}-rows.json", partition["rows"])
    np.savez_compressed(out / f"{name}-tensors.npz", **partition["tensors"])


def read_partition(out, name):
    rows = read_json(out / f"{name}-rows.json")
    with np.load(out / f"{name}-tensors.npz", allow_pickle=False) as arrays:
        return dict(rows=rows, tensors=dict(arrays))
