"""Score the locked 37.2 policy on the official 36.6.3 TavernBench splits."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import taverngym
import torch
from bgagent import layout as L, tavernbench as tb
from bgagent.policy import load_policy, model_config_from, observe_state
from check_full_tavernbench import load
from compare_long_term import csv_rows
import evaluate_tavernbench as prior


RESULTS = prior.ROOT / "results"
DIAGNOSIS = RESULTS / "diagnosis-37.2"
SEASON = Path.home() / ".local/share/heartstone-37.2"
DEFAULT_RUN = SEASON / "runs/cold-matched-v1"
FULL_PAPER_PLAY_PERCENT = 92


def read(path):
    return json.loads(path.read_bytes())


def bytes_hashes(path):
    return {p.name: prior.digest(p) for p in sorted(path.iterdir()) if p.is_file()}


def fingerprint(path, expected):
    if prior.digest(path) != expected:
        raise ValueError(f"Fingerprint mismatch: {path}")
    return expected


def metadata():
    return {
        "version": taverngym.game_version(),
        "source_hash": taverngym.build_info()["source_hash"],
        "catalog": json.loads(taverngym.catalog_json()),
        "layout": dict(taverngym.layout()),
        "n_cards": taverngym.N_CARDS,
        "actions": [taverngym.action_name(i) for i in range(taverngym.N_ACTIONS)],
    }


def cards_by_key(native):
    rows = {c["id"]: c for c in native["catalog"]}
    if len(rows) != len(native["catalog"]):
        raise ValueError("Catalog contains duplicate printed card IDs")
    if {c["cid"] + 1 for c in rows.values()} != set(range(1, native["n_cards"])):
        raise ValueError("Unexpected card ID span")
    return rows


def feature_slices(old, new):
    expected = dict(old["layout"])
    expected.update(MINION_F=34, ITEM_F=43, OBS_FLOATS=3497)
    changed_actions = {idx: (a, b) for idx, (a, b) in enumerate(zip(old["actions"], new["actions"], strict=True)) if a != b}
    if (new["layout"] != expected
            or changed_actions != {196: ("Move { from: 0, to: 0 }", "NextHandPage")}
            or (old["layout"]["MINION_F"], old["layout"]["ITEM_F"], len(old["actions"]))
            != (31, 40, 245)):
        raise ValueError("Unexpected observation or action layout")
    return {"minion_in.weight": [*range(20), *range(21, 32)],
            "item_in.weight": [*range(29), *range(30, 41)]}


@torch.inference_mode()
def project(old_model, checkpoint, pairs, columns, *, missing_fallback):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    new = blob["model"]
    old = old_model.state_dict()
    if new.keys() != old.keys() or model_config_from(blob) != old_model.cfg:
        raise ValueError("Model architecture mismatch")
    old_rows, new_rows = zip(*pairs, strict=True)
    result = {}
    for key, target in old.items():
        source = new[key]
        if key == "card.weight":
            value = target.clone() if missing_fallback == "frozen_A1" else torch.zeros_like(target)
            value[list(old_rows)] = source[list(new_rows)]
        elif key in columns:
            value = source[:, columns[key]]
        else:
            value = source
        if value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"Unexpected tensor format for {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite weight in {key}")
        result[key] = value
    return result


class PolicyTrace(tb.Scorer):
    def __init__(self, model, engine, card_audit, capture_context=False):
        super().__init__(model, engine, "cpu")
        self.card_audit = card_audit
        self.capture_context = capture_context
        self.context = []
        self.outputs = []
        self.maximal = []
        self.legal = []

    @torch.inference_mode()
    def net(self, state_json, seat):
        features, cards, legal, ready = observe_state(state_json, seat)
        if legal[0, 196]:
            raise ValueError("The reused diagonal move slot became legal in a paper state")
        if self.capture_context:
            found = defaultdict(set)
            for name, (start, stop) in L.C.items():
                for row in cards[0, start:stop]:
                    if int(row) in self.card_audit:
                        found[self.card_audit[int(row)]].add(name)
            self.context.append({key: sorted(blocks) for key, blocks in sorted(found.items())})
        has_choice = ready and legal[0].any()
        self.legal.append(legal[0].copy() if has_choice else None)
        if not has_choice:
            legal = legal.copy()
            legal[0, 0] = True
        logits, value, place = self.model(*map(torch.from_numpy, (features, cards, legal)))
        self.maximal.append({"legal_logits": logits[0, legal[0]].tolist(),
                             "value": float(value[0]), "placement_logits": place[0].tolist()})
        lp = torch.log_softmax(logits[0].float(), -1).numpy() if has_choice else None
        self.outputs.append(lp if has_choice else float(value[0]))
        return lp, float(value[0])


def decide(engine, model, scenarios, card_audit, *, capture_context=False):
    scorer = PolicyTrace(model, engine, card_audit, capture_context)
    answers, traces, contexts, outputs = {}, {}, {}, {}
    for tid, rec in scenarios.items():
        scorer.context, scorer.outputs, scorer.maximal, scorer.legal = [], [], [], []
        start = time.perf_counter()
        pick = prior.learned_pick(scorer, rec)
        seconds = time.perf_counter() - start
        if "states" in rec:
            scores = dict(zip(rec["answers"], [row["value"] for row in scorer.maximal], strict=True))
        else:
            if not all(scorer.legal[0][int(idx)] for idx in rec["map"]):
                raise ValueError(f"Official option is masked in the paper state: {tid}")
            scores = {a: float(scorer.outputs[0][int(idx)]) for idx, a in rec["map"].items()}
        traces[tid] = scores
        contexts[tid] = scorer.context
        outputs[tid] = scorer.maximal
        answers[tid] = {"id": tid, "response": json.dumps({"answer": pick}), "error": None,
                        "latency_s": seconds}
    return answers, traces, contexts, outputs


def action_kind(action, rec, old_cards):
    if L.A_BUY <= action < L.A_SELL:
        state = json.loads(rec["state"])
        slot = state["players"][rec["seat"]]["shop"][action - L.A_BUY]["item"]
        kind, entry = next(iter(slot.items()))
        return f"buy_{kind.lower()}", old_cards[entry["card"] + 1]["id"]
    return {L.A_END: "end", L.A_REFRESH: "refresh", L.A_UPGRADE: "upgrade"}[action], None


def outcome_context(prompt, label, rec, old_cards):
    sc, best = prompt["scenario"], label["answer"]
    if sc in ("N1", "N2"):
        kinds = {option: action_kind(int(action), rec, old_cards) for action, option in rec["map"].items()}
        meta = label["meta"]
        means = {rec["map"][str(a)]: val for a, val in zip(meta["actions"], meta["mean_place"], strict=True)}
        return kinds, means, meta["turn"], kinds[best][0]
    if sc == "D4":
        meta = label["meta"]
        return {}, dict(enumerate(meta["mean_place"])), meta["turn"], "D4_" + meta["pending"]
    return {}, {}, None, {"D1": "D1_hero", "D2": "D2_trinket"}[sc]


def write_split(out, source, engine_report, prompts, states, saved, model_answers,
                traces, contexts, cards, parse, score_answer):
    labels, _ = engine_report.load(source)
    out.mkdir(parents=True, exist_ok=True)
    all_answers = {**saved}
    for name, learned in model_answers.items():
        answer_rows = {tid: dict(learned.get(tid, saved["A1"][tid]), model=name) for tid in states}
        prior.dump_rows(out / f"answers-{name}.jsonl", answer_rows.values())
        all_answers[name] = answer_rows
    paths = {}
    for name in saved:
        path = out / f"answers-{name}.jsonl"
        prior.dump_rows(path, (dict(r, model=name) for tid, r in saved[name].items() if tid in states))
        paths[name] = path

    summary, items, groups, scenarios = {}, [], [], []
    for name in all_answers:
        path = paths.get(name, out / f"answers-{name}.jsonl")
        acc, _ = engine_report.evaluate(labels, prompts, path)
        summary[name] = {
            "play_macro_30": engine_report.summarize(acc)["play"],
            "decision_macro_23": sum(acc[s] for s in tb.DECISION_SCENARIOS) / 23,
            "policy_macro_5": sum(acc[s] for s in tb.LONG_TERM) / 5,
            "targeted_macro_3_D4_N1_N2": sum(acc[s] for s in ("D4", "N1", "N2")) / 3,
            "by_scenario": {s: a for s, a in acc.items() if s not in engine_report.RULE},
        }
    for tid, rec in states.items():
        prompt, label = prompts[tid], labels[tid]
        sc = prompt["scenario"]
        learned = sc in tb.LONG_TERM
        row = {"id": tid, "scenario": sc, "method": "policy" if learned else "shared_simulation",
               "label": label["answer"], "answers": {}}
        if learned:
            kinds, means, turn, group = outcome_context(prompt, label, rec, cards)
            row.update(turn=turn, group=group, option_actions=kinds, label_mean_places=means,
                       input_missing_card_ids=contexts[tid])
        for name, answers in all_answers.items():
            answer = answers[tid]
            obj = parse(answer["response"])
            correct, graded = score_answer(label, answer)
            result = {"answer": obj, "correct": correct, "graded_score": graded}
            if learned:
                choice = obj.get("answer") if obj else None
                result["action_kind"] = kinds.get(choice, (None, None))[0]
                if choice in means:
                    result["label_placement_regret"] = means[choice] - means[label["answer"]]
                if name in traces:
                    result["offered_action_log_prob_or_hero_value"] = traces[name][tid]
            row["answers"][name] = result
        items.append(row)
    grouped = defaultdict(list)
    for row in items:
        if row["method"] == "policy":
            grouped[row["group"]].append(row)
            if row["scenario"] == "D4":
                grouped["D4_all_choices"].append(row)
    for group, members in sorted(grouped.items()):
        groups.append({
            "label_action_or_choice_kind": group, "questions": len(members),
            **{key: val for name in all_answers for key, val in (
                (name, sum(row["answers"][name]["correct"] for row in members)),
                (name + "_mean_regret", mean_regret(members, name)),
            )},
        })
    for sc in sorted({row["scenario"] for row in items}):
        members = [r for r in items if r["scenario"] == sc]
        scenarios.append({
            "scenario": sc, "questions": len(members), "method": members[0]["method"],
            **{name: sum(r["answers"][name]["correct"] for r in members) for name in all_answers},
        })
    for name, results in summary.items():
        results["correct_play"] = sum(row["answers"][name]["correct"] for row in items)
        results["correct_policy"] = sum(row["answers"][name]["correct"] for row in items
                                        if row["method"] == "policy")
        strategy = [row for row in items if row["scenario"] in ("N1", "N2")]
        results["strategy_mean_label_placement_regret"] = mean_regret(strategy, name)
        results["strategy_chosen_actions"] = dict(Counter(row["answers"][name]["action_kind"] for row in strategy))
        results["script_3M_policy_gains"] = sum(
            row["answers"]["script-3M"]["correct"] > row["answers"][name]["correct"]
            for row in items if row["method"] == "policy")
        results["script_3M_policy_losses"] = sum(
            row["answers"]["script-3M"]["correct"] < row["answers"][name]["correct"]
            for row in items if row["method"] == "policy")
    prior.dump(out / "summary.json", summary)
    prior.dump_rows(out / "items.jsonl", items)
    csv_rows(out / "scenarios.csv", scenarios)
    csv_rows(out / "policy-action-groups.csv", groups)
    return summary


def mean_regret(items, name):
    values = [r["answers"][name]["label_placement_regret"] for r in items
              if "label_placement_regret" in r["answers"][name]]
    return sum(values) / len(values) if values else None


def max_trace_difference(first, second):
    return {key: max(float(np.max(np.abs(np.asarray(v[key]) - np.asarray(w[key]))))
                     for tid in first for v, w in zip(first[tid], second[tid], strict=True))
            for key in ("legal_logits", "value", "placement_logits")}


def validate_protocol(season, bench, run):
    locked_path = DIAGNOSIS / "matched-v2/locked-selection.json"
    locked = read(locked_path)
    manifest_path = run / "checkpoints.json"
    fingerprint(manifest_path, locked["manifest"])
    manifest = read(manifest_path)
    if (season["source_hash"] != locked["native"] or
            (season["version"], season["source_hash"]) != (manifest["patch"], manifest["native_hash"])):
        raise ValueError("Training build mismatch")
    arm, decisions = locked["candidate"].split("-")
    chosen = manifest["arms"][arm][decisions]
    if (arm, decisions, chosen["decisions"]) != ("script", "3000000", 3_000_000):
        raise ValueError("Locked checkpoint is not the requested script 3M arm")
    paper_path = bench / "results/eval/tavernagent/answers.jsonl"
    eval_protocol = read(RESULTS / "tavernbench/protocol.json")
    full_protocol = read(RESULTS / "stage-e/full-tavernbench/summary.json")
    expected = {"eval": eval_protocol["data_sha256"], "full": full_protocol["data_sha256"]}
    for split, hashes in expected.items():
        if bytes_hashes(bench / "data" / split) != hashes:
            raise ValueError(f"Official {split} split changed")
    hashes = {
        "paper": fingerprint(paper_path, eval_protocol["paper_answers_sha256"]),
        "A1": fingerprint(RESULTS / "stage-a/policy.pt", manifest["source_a1_sha256"]),
        "G1": fingerprint(RESULTS / "stage-g/policy.pt",
                          read(RESULTS / "stage-g/tavernbench/protocol.json")["policy_sha256"]["G1"]),
        "A1-transferred": fingerprint(run / manifest["initial"]["path"], manifest["initial"]["sha256"]),
        "script-3M": fingerprint(run / chosen["path"], chosen["sha256"]),
    }
    paths = {"A1-transferred": run / manifest["initial"]["path"], "script-3M": run / chosen["path"]}
    return paths, dict(dataset_sha256=expected, fingerprints=hashes, manifest_sha256=locked["manifest"],
                       locked_selection_sha256=prior.digest(locked_path),
                       full_paper_play_rounded_percent=FULL_PAPER_PLAY_PERCENT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DIAGNOSIS / "tavernbench")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bench = prior.STAGE / "AutoTavern/tavernbench"
    for repo, expected in ((bench.parent, prior.ENGINE), (prior.STAGE / "bg-tavern-agent", prior.TRAINER)):
        if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() != expected:
            raise ValueError(f"Source revision mismatch: {repo}")
    if taverngym.game_version() != "36.6.3.253932" or not taverngym.build_is_current(str(bench.parent)):
        raise ValueError("This script must run under the paper simulator environment")
    old = metadata()
    new = json.loads(subprocess.check_output(
        [str(SEASON / ".venv/Scripts/python.exe"), "-X", "utf8", "-c",
         "import json, taverngym as t; print(json.dumps(dict(version=t.game_version(), "
         "source_hash=t.build_info()['source_hash'], catalog=json.loads(t.catalog_json()), "
         "layout=dict(t.layout()), n_cards=t.N_CARDS, "
         "actions=[t.action_name(i) for i in range(t.N_ACTIONS)])))"]))
    paths, protocol = validate_protocol(new, bench, args.run)
    columns = feature_slices(old, new)
    old_index, new_index = cards_by_key(old), cards_by_key(new)
    old_cards = {c["cid"] + 1: c for c in old_index.values()}
    matches = sorted(old_index.keys() & new_index.keys())
    pairs = [(old_index[k]["cid"] + 1, new_index[k]["cid"] + 1) for k in matches]
    missing = {old_index[k]["cid"] + 1: k for k in sorted(old_index.keys() - new_index.keys())}
    engine, report = tb.import_bench(bench)
    from tavernbench.score import load_answers, parse, score_answer

    sources = {name: bench / "data" / name for name in ("eval", "full")}
    eval_prompts, eval_states = load(sources["eval"])
    prompts, states = load(sources["full"])
    if ((len(eval_prompts), len(eval_states), len(prompts), len(states)) != (368, 288, 960, 720)
            or any(prompts[i] != row for i, row in eval_prompts.items())
            or any(states[i] != row for i, row in eval_states.items())):
        raise ValueError("Official split overlap mismatch")
    decisions = {tid: rec for tid, rec in states.items() if prompts[tid]["scenario"] in tb.LONG_TERM}
    if (len(decisions.keys() & eval_states.keys()), len(decisions)) != (88, 120):
        raise ValueError("Policy-dependent subset size changed")
    model, _ = load_policy(RESULTS / "stage-a/policy.pt")
    source_answers, _, contexts, source_outputs = decide(engine, model, decisions, missing, capture_context=True)
    model_answers, traces, control = {}, {}, {}
    original = {k: v.clone() for k, v in model.state_dict().items()}
    for name, path, fallback in (
        ("A1-roundtrip", paths["A1-transferred"], "frozen_A1"),
        ("A1-roundtrip-zero", paths["A1-transferred"], "zero"),
        ("script-3M", paths["script-3M"], "frozen_A1"),
        ("script-3M-zero", paths["script-3M"], "zero"),
    ):
        model.load_state_dict(original)
        projected = project(model, path, pairs, columns, missing_fallback=fallback)
        if name == "A1-roundtrip":
            unequal = [key for key in original if not torch.equal(original[key], projected[key])]
            if unequal:
                raise ValueError(f"Frozen fallback A1 roundtrip changed weights: {unequal}")
        model.load_state_dict(projected)
        answers, trace, _, outputs = decide(engine, model, decisions, missing)
        model_answers[name], traces[name] = answers, trace
        control[name] = {
            "answer_changes_vs_native_A1": [i for i in decisions if source_answers[i]["response"] != answers[i]["response"]],
            "max_abs_output_difference_vs_native_A1": max_trace_difference(source_outputs, outputs),
        }

    cache = {split: {} for split in sources}
    cache_paths = {
        "eval": {"A1": RESULTS / "tavernbench/answers-A1.jsonl",
                 "G1": RESULTS / "stage-g/tavernbench/answers-G1.jsonl",
                 "paper": bench / "results/eval/tavernagent/answers.jsonl"},
        "full": {"A1": RESULTS / "stage-e/full-tavernbench/answers-A1.jsonl",
                 "G1": RESULTS / "stage-g/full-tavernbench/answers-G1.jsonl"},
    }
    for split, refs in cache_paths.items():
        cache[split] = {name: load_answers(path) for name, path in refs.items()}
        expected_ids = set(eval_states if split == "eval" else states)
        for name, ans in cache[split].items():
            if expected_ids != set(ans) & states.keys():
                raise ValueError(f"Cached {name} play answer coverage mismatch")
        for tid in expected_ids:
            a1 = cache[split]["A1"][tid]["response"]
            if tid in source_answers and parse(a1) != parse(source_answers[tid]["response"]):
                raise ValueError(f"Native A1 policy answer did not reproduce: {tid}")
            if tid not in decisions and parse(a1) != parse(cache[split]["G1"][tid]["response"]):
                raise ValueError(f"Shared simulation caches disagree: {tid}")
    if control["A1-roundtrip"] != {"answer_changes_vs_native_A1": [],
                                   "max_abs_output_difference_vs_native_A1": dict.fromkeys(
                                       ("legal_logits", "value", "placement_logits"), 0.0)}:
        raise ValueError("Lossless A1 control did not reproduce all outputs")
    audit = defaultdict(list)
    for tid, observations in contexts.items():
        for option, found in enumerate(observations):
            for card, blocks in found.items():
                audit[card].append({"id": tid, "observation_index": option, "blocks": blocks})
    args.out.mkdir(parents=True, exist_ok=True)
    prior.dump(args.out / "adaptation.json", {
        "same_printed_id_rows": len(matches), "old_only_rows": len(missing),
        "new_only_rows_discarded": len(new_index.keys() - old_index.keys()),
        "unchanged_action_names": {i: a for i, a in enumerate(old["actions"]) if i != 196},
        "action_196": {"paper": old["actions"][196], "season": new["actions"][196],
                       "legal_in_paper_policy_observations": False},
        "card_presence_keeps_old_observation_index": True,
        "retained_37_columns_zero_indexed": columns, "missing_old_cards_all": sorted(missing.values()),
        "new_only_card_ids": sorted(new_index.keys() - old_index.keys()),
        "missing_policy_card_occurrences": dict(sorted(audit.items())),
        "policy_items_with_missing_cards": {
            name: sorted(i for i in ids if any(contexts.get(i, ())))
            for name, ids in (("eval", eval_states), ("full", states))
        },
        "roundtrip_and_candidate_diagnostics": control,
    })
    prior.dump(args.out / "protocol.json", {
        **protocol, "paper_engine_commit": prior.ENGINE, "trainer_commit": prior.TRAINER,
        "paper_patch": old["version"], "paper_native_hash": old["source_hash"],
        "training_patch": new["version"], "training_native_hash": new["source_hash"],
        "cpu_threads": 1, "gradient_updates": 0, "torch": str(torch.__version__),
        "policy_scenarios": tb.LONG_TERM, "shared_scenarios": list(tb.NEXT_COMBAT) + ["B1", "B2", "B3", "B4", "B5", "B6", "R2"],
        "missing_primary": "frozen 36.6.3 A1 embeddings for printed IDs absent from the 37.2 catalog",
        "missing_sensitivity": "zero embedding, with card index and all numeric features preserved",
        "cached_simulator_trials_per_option": prior.TRIALS, "cached_simulator_seed_salt": prior.SALT,
        "cache_sha256": {split: {n: prior.digest(p) for n, p in refs.items()} for split, refs in cache_paths.items()},
        "full_paper_item_answers_available": False,
    })
    for split, set_prompts, set_states in (("eval", eval_prompts, eval_states), ("full", prompts, states)):
        scores = write_split(args.out / split, sources[split], report, set_prompts, set_states,
                             cache[split], model_answers, traces, contexts, old_cards, parse, score_answer)
        print(split, {n: (r["play_macro_30"], r["correct_policy"]) for n, r in scores.items()}, flush=True)


if __name__ == "__main__":
    main()
