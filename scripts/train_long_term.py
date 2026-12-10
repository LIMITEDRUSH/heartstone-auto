"""Fine-tune A1 on simulated action returns and select on independent generated games."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil

import numpy as np
import torch
import taverngym
from torch.nn import functional as F

from generate_long_term_decisions import BLOCK, CACHE, KINDS, SPLITS
from optimize_recorded_boards import PARENT, PARENT_SHA, ROOT, evaluate_games, load_model, sha, write_json


OUT = ROOT / "results/stage-c"
SEED = 8101
EPOCHS = 12
BATCH = 96


def read_split(folder, name):
    start, size, repeats = SPLITS[name]
    values = {}
    fingerprint = hashlib.sha256()
    for i in range(0, size, BLOCK):
        path = folder / name / f"{start+i}.npz"
        fingerprint.update(bytes.fromhex(sha(path)))
        with np.load(path) as data:
            for k in data.files:
                values.setdefault(k, []).append(data[k])
    data = {k: np.concatenate(v) for k, v in values.items()}
    if set(data["seed"]) != set(range(start, start + size)):
        raise ValueError(f"Incomplete source-game coverage in {name}")
    if len(set(zip(data["seed"], data["kind"]))) != len(data["kind"]):
        raise ValueError("Duplicate source game and decision type")
    actions = data["actions"].astype("int64")
    offered = actions >= 0
    mask = data["mask"].astype("bool")
    places = data.pop("outcomes")
    if (places.shape[-1] != repeats or not np.all((places[offered] >= 1) & (places[offered] <= 8))
            or not np.all(np.take_along_axis(mask, actions.clip(min=0), 1)[offered])):
        raise ValueError("Invalid placement label or illegal candidate")
    info = {"games":size, "decisions":dict(sorted(Counter(KINDS[i] for i in data["kind"]).items())),
            "repeats_per_action":repeats, "terminal_branches":int(offered.sum()*repeats),
            "sha256_concatenated_shard_digests":fingerprint.hexdigest(),
            "turn_range_by_kind":{k:[int(x.min()),int(x.max())] for i,k in enumerate(KINDS)
                                  if len(x:=data["turn"][data["kind"]==i])}}
    tensors = {k:torch.as_tensor(v, device="cuda") for k,v in {
        **data, "mask":mask, "actions":actions.clip(min=0), "offered":offered,
        "place":places.mean(-1).astype("float32")}.items()}
    return tensors, info


def a1_anchors(cache, model):
    path = cache / "anchors.npz"
    if not path.exists():
        rng = np.random.default_rng(SEED)
        stored = [[], [], []]
        def capture(_, args):
            idx = np.flatnonzero(rng.random(len(args[0])) < 0.22)
            if len(idx):
                for group, tensor in zip(stored, args, strict=True):
                    group.append(tensor[idx].cpu().numpy())
        hook = model.register_forward_pre_hook(capture)
        try:
            evaluate_games(model, None, 80_000_000, 128)
        finally:
            hook.remove()
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **{k:np.concatenate(v) for k,v in zip(("features","cards","mask"),stored)})
        path.with_suffix(".tmp").replace(path)
    with np.load(path) as data:
        return {k:torch.as_tensor(data[k], device="cuda") for k in data.files}


def logits(model, data, idx):
    raw = model(data["features"][idx], data["cards"][idx], data["mask"][idx])[0]
    return raw.masked_fill(~data["mask"][idx], -1e4)


def offered_logits(full, data, idx):
    return full.gather(1, data["actions"][idx]).masked_fill(~data["offered"][idx], -1e4)


@torch.no_grad()
def measure(model, data):
    choice = []
    for idx in torch.arange(len(data["kind"]), device="cuda").split(BATCH):
        choice.append(offered_logits(logits(model, data, idx), data, idx).argmax(1))
    chosen = torch.cat(choice)
    places = data["place"].gather(1, chosen[:, None]).flatten()
    regret = places - data["place"].masked_fill(~data["offered"], 99).amin(1)
    per_kind = {k:float(regret[data["kind"] == i].mean()) for i,k in enumerate(KINDS)}
    return {"mean_regret":sum(per_kind.values())/len(KINDS), "by_kind":per_kind}, regret.cpu().numpy()


def scores(model, data):
    with torch.no_grad():
        return torch.cat([logits(model, data, idx).softmax(-1)
                          for idx in torch.arange(len(data["mask"]), device="cuda").split(BATCH)])


def train_arm(arm, train, val, anchors, ref, temp_dir):
    torch.manual_seed(SEED)
    net = load_model(PARENT)
    heads, shared = [], []
    for name, p in net.named_parameters():
        is_head = name.split(".")[0] in {"h_type","h_global","h_buy","h_choose"}
        is_shared = arm == "last-layer" and name.startswith(f"trunk.layers.{net.cfg.layers-1}.")
        p.requires_grad_(is_head or is_shared)
        if is_head:
            heads.append(p)
        if is_shared:
            shared.append(p)
    optimizer = torch.optim.AdamW([{"params":heads, "lr":0.0005}, {"params":shared,"lr":0.00007}],
                                  weight_decay=0.001)
    baseline, _ = measure(net, val)
    history = [{"epoch":0, **baseline}]
    best, best_epoch = float("inf"), 0
    target = (-train["place"] / 0.35).masked_fill(~train["offered"], -1e4).softmax(-1)
    blob = torch.load(PARENT, map_location="cpu", weights_only=True)
    for epoch in range(1, EPOCHS+1):
        for idx in torch.randperm(len(target), device="cuda").split(BATCH):
            ai = torch.randint(len(anchors["mask"]), (len(idx),), device="cuda")
            full = logits(net, train, idx)
            cand = offered_logits(full, train, idx)
            loss = -(target[idx]*F.log_softmax(cand,-1)).sum(-1).mean()
            loss += 0.08 * F.kl_div(full.log_softmax(-1), ref["train"][idx], reduction="batchmean")
            loss += 0.65 * F.kl_div(logits(net, anchors, ai).log_softmax(-1), ref["anchor"][ai],
                                   reduction="batchmean")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(heads + shared, 1.0, error_if_nonfinite=True)
            optimizer.step()
        result, _ = measure(net, val)
        history.append({"epoch":epoch, **result})
        if result["mean_regret"] < best:
            best = result["mean_regret"]
            best_epoch = epoch
            torch.save({"model":net.state_dict(), "model_config":blob["model_config"],
                        "iteration":epoch, "parent_sha256":PARENT_SHA, "arm":arm}, temp_dir/f"{arm}.pt")
        print(f"{arm} epoch {epoch}: validation regret {result['mean_regret']:.4f}", flush=True)
    return {"history":history, "selected_epoch":best_epoch, "validation_regret":best}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--anchors-only", action="store_true")
    args = parser.parse_args()
    if sha(PARENT) != PARENT_SHA or taverngym.game_version() != "36.6.3.253932":
        raise RuntimeError("A1 or simulator version mismatch")
    torch.set_num_threads(1)
    parent = load_model(PARENT)
    anchors = a1_anchors(args.cache, parent)
    if args.anchors_only:
        print(f"Stored {len(anchors['mask'])} A1 anchor decisions", flush=True)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    train, train_info = read_split(args.cache, "train")
    val, val_info = read_split(args.cache, "val")
    ref = {"train":scores(parent, train), "anchor":scores(parent, anchors)}
    arms = {arm:train_arm(arm, train, val, anchors, ref, args.cache) for arm in ("heads","last-layer")}
    val_game_seed = 85_000_000
    a1_place = np.mean(evaluate_games(parent, None, val_game_seed, 128))
    for arm, result in arms.items():
        place = np.mean(evaluate_games(load_model(args.cache/f"{arm}.pt"), None, val_game_seed, 128))
        result["validation_script_placement"] = float(place)
        result["within_game_guard"] = bool(place <= a1_place + 0.15)
    # A stage-C candidate is always reported, even if it fails the guard or loses to A1.
    selected = min(arms, key=lambda name:(not arms[name]["within_game_guard"],arms[name]["validation_regret"]))
    dest = args.out / "policy.pt"
    shutil.copyfile(args.cache/f"{selected}.pt", dest)
    result = {"parent_sha256":PARENT_SHA, "frozen_sha256":sha(dest), "selected_arm":selected,
              "selection":"minimum equal-kind validation regret among trained arms within +0.15 script placement of A1; if neither passes, minimum regret",
              "a1_validation_script_placement":float(a1_place), "validation_script_seed":val_game_seed,
              "validation_script_games":128, "anchors":len(anchors["mask"]),
              "seed_ranges":SPLITS, "train":train_info, "val":val_info, "arms":arms,
              "hyperparameters":{"seed":SEED,"batch":BATCH,"epochs":EPOCHS,"temperature":0.35,
                                 "head_lr":0.0005,"shared_lr":0.00007,"weight_decay":0.001,
                                 "full_action_kl":0.08,"anchor_kl":0.65,"gradient_clip":1.0},
              "engine_patch":taverngym.game_version(),"torch":str(torch.__version__)}
    write_json(args.out/"training.json", result)
    print(f"FROZEN {selected} epoch {arms[selected]['selected_epoch']} {sha(dest)}", flush=True)
    test, info = read_split(args.cache, "test")
    test_results, regrets = {}, {}
    for name, model in (("A1", parent), ("C1", load_model(dest))):
        test_results[name], regrets[name] = measure(model, test)
    # Keep all decisions from a given source game together in uncertainty estimates.
    rng = np.random.default_rng(20261201)
    seeds = test["seed"].cpu().numpy()
    kinds = test["kind"].cpu().numpy()
    unique, inv = np.unique(seeds, return_inverse=True)
    diffs = np.full((len(unique), len(KINDS)), np.nan)
    diffs[inv,kinds] = regrets["C1"] - regrets["A1"]
    draws = rng.integers(len(unique), size=(5000,len(unique)))
    boot = np.nanmean(diffs[draws], axis=1)
    info["results"] = test_results
    info["C1_minus_A1_paired_ci95"] = {k:np.quantile(v,[.025,.975]).tolist() for k,v in
                                        [("macro",boot.mean(1)), *zip(KINDS, boot.T)]}
    write_json(args.out/"synthetic-test.json", info)


if __name__ == "__main__":
    main()
