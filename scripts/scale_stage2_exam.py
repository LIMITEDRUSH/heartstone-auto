"""Paired budget comparison. Every 32 completed lobbies form a recoverable block."""
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import scale_stage2_cold as run
import diagnose_recorded_games as diag
from curriculum37_model import PageAwareFilter, load_policy
from optimize_recorded_boards import BATCH_SIZE


class CheckedLobbies:
    def __init__(self, env, count):
        self.env = env
        self.width = len(env.controlled)
        self.live = np.ones(count, dtype=bool)
        self.actions = np.zeros(count, dtype=int)
        self.initial = []
        for lane in range(count):
            raw = env.save(lane)
            state = json.loads(raw)
            game = state["game"]
            if (state["index"] != 0 or len(game["players"]) != 8 or
                    any(p["previous_warband"] for p in game["players"]) or
                    any(game["cfg"][k] != v for k, v in run.old.full_rules().items())):
                raise ValueError("Unexpected lobby initialization")
            self.initial.append(hashlib.sha256(raw.encode()).hexdigest())

    def __getattr__(self, name):
        return getattr(self.env, name)

    def observe(self):
        self.obs = self.env.observe()
        return self.obs

    def step(self, actions):
        if any(self.env.episode_index(int(i)) != 0 for i in np.flatnonzero(self.live)):
            raise ValueError("An automatically restarted lobby entered the exam")
        width = self.width
        own = self.live & self.obs["ready"][::width]
        slots = np.flatnonzero(own) * width
        if not self.obs["action_mask"][slots, actions[slots]].all():
            raise ValueError("Learner selected an action outside the native mask")
        self.actions += own
        _, done, info = result = self.env.step(actions)
        if info["rejected"].reshape(-1, width)[self.live].any():
            raise ValueError("Engine rejected an action in an active lobby")
        self.live &= ~done[::width]
        return result


def score_block(engine, model, bank, seed, count, offset):
    from bgagent import filters
    base = engine.BatchEnv
    batches = []

    def make_env(n, **kw):
        if kw["config"] != run.old.full_rules() or tuple(kw["controlled"]) != (tuple(range(8)) if bank else (0,)):
            raise ValueError("Wrong rules or opponents")
        instance = CheckedLobbies(base(n, **kw), n)
        batches.append(instance)
        return instance

    with patch.object(engine, "BatchEnv", side_effect=make_env), patch.object(filters, "ActionFilter", PageAwareFilter):
        rows = diag.evaluate_policy(model, bank, seed, count, kind="policy" if model else "script",
                                    timewarp_enabled=True, growth_cards=())
    if len(batches) != 1 or len(rows) != count or batches[0].live.any():
        raise ValueError("Incomplete evaluation block")
    return [dict(game=offset+i, initial_sha256=batches[0].initial[i], actions=int(batches[0].actions[i]),
                 rejected=0, outside_mask=0, placement=r["placement"], recruits_reached=r["recruits_reached"],
                 end_recruit={str(k):v for k,v in r["end_recruit"].items() if k in (7,8,9)},
                 timewarp_turns=r.get("timewarp_turns", [])) for i,r in enumerate(rows)]


def cached_block(folder, identity, create):
    raw = folder / "games.json.gz"
    receipt = folder / "receipt.json"
    if receipt.exists():
        info = run.old.get_json(receipt)
        if info["identity"] != identity or run.FINGERPRINT(raw) != info["raw_sha256"]:
            raise ValueError(f"Evaluation receipt mismatch: {folder}")
        return json.loads(gzip.decompress(raw.read_bytes()))
    rows = create()
    payload = gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
    run.durable(raw, lambda f: f.write(payload))
    run.save_json(receipt, dict(identity=identity, raw_sha256=run.FINGERPRINT(raw)))
    return rows


def evaluate(config, root, report, active):
    bank_path = diag.EXAM
    prov = run.old.get_json(run.old.ROOT / "results/diagnosis-37.2/opponents/provenance.json")
    if run.FINGERPRINT(bank_path) != config["exam_sha256"] or prov["frozen_sha256"] != config["exam_sha256"]:
        raise ValueError("Recorded opponents changed")
    engine = run.exam.full_environment()
    bank, info = diag.load_exam(bank_path, json.loads(engine.catalog_json()))
    if info["rejected"] or info["unique_boards"] != 116 or len(set(prov["frozen_game_ids"])) != 11:
        raise ValueError("Unexpected recorded field")
    ev = config["evaluation"]
    if BATCH_SIZE != ev["batch"]:
        raise ValueError("Paired block size changed")
    endpoints = {}
    for field, start in ev["seeds"].items():
        by_label = {}
        inputs = [("script", None, "native bot")]
        for train_seed in run.SEEDS:
            for amount in (run.START, run.TARGET):
                folder = (run.PARENT if amount == run.START else root) / f"seed-{train_seed}"
                expected = (config["starting_checkpoints"][str(train_seed)]["policy_sha256"] if amount == run.START
                            else run.old.get_json(folder / "final.json")["policy_sha256"])
                inputs.append((f"{train_seed}-{amount}", folder / f"policy-{amount}.pt", expected))
        for label, path, fingerprint in inputs:
            if not active():
                return False
            if path:
                run.old.expect_sha(path, fingerprint)
            model = load_policy(path, "cuda") if path else None
            rows = []
            for offset in range(0, ev["games_per_condition"], BATCH_SIZE):
                if not active():
                    return False
                count = min(BATCH_SIZE, ev["games_per_condition"]-offset)
                idx = dict(field=field, label=label, policy_sha256=fingerprint, seed=start+offset, games=count,
                           engine=config["native"], bank=config["exam_sha256"] if field=="recorded" else None,
                           inference="greedy CUDA BF16", evaluator=run.FINGERPRINT(Path(__file__)),
                           diagnostic_driver=run.FINGERPRINT(Path(diag.__file__)))
                folder = report / "games" / field / label / str(offset)
                rows += cached_block(folder, idx, lambda: score_block(engine, model, bank if field=="recorded" else None,
                                                                     start+offset, count, offset))
            if ([r["game"] for r in rows] != list(range(ev["games_per_condition"]))
                    or len({r["initial_sha256"] for r in rows}) != len(rows)):
                raise ValueError("Missing or duplicated lobbies")
            if by_label and [r["initial_sha256"] for r in rows] != [r["initial_sha256"] for r in by_label["script"]]:
                raise ValueError("Mismatched paired lobby initialization")
            by_label[label] = rows
            del model
            torch.cuda.empty_cache()
        describe = {k:dict(run.exam.prior.summary(v), middle=run.exam.middle(v)) for k,v in by_label.items()}
        paired = {str(s):run.exam.comparison(by_label[f"{s}-{run.TARGET}"], by_label[f"{s}-{run.START}"])
                  for s in run.SEEDS}
        versus_bot = {str(s):run.exam.comparison(by_label[f"{s}-{run.TARGET}"], by_label["script"]) for s in run.SEEDS}
        endpoints[field] = dict(summary=describe, candidate_minus_1m=paired, candidate_minus_bot=versus_bot)
        run.save_json(report / f"{field}-results.json", endpoints[field])
    run.save_json(report / "results.json", dict(plan_sha256=run.FINGERPRINT(report / "plan.json"),
                  independent_source_games_in_recorded_bank=11, boards=116, endpoints=endpoints))
    return True
