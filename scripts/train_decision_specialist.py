"""Train a D1 decision specialist on generated continuations with a clear advantage."""
import json
import shutil
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from generate_long_term_decisions import BLOCK, CACHE, SPLITS
from optimize_recorded_boards import ROOT, STAGE, assess, compare, load_model, prepare_data, sha
from train_library_ppo import TEST, VALID, stats
from train_long_term import a1_anchors, logits, measure, offered_logits, read_split, scores
from train_stage_a import run_lock, write_json


RUN = STAGE / "runs/clear-advantage-specialist"
OUT = ROOT / "results/stage-g"
PARENT = ROOT / "results/stage-d/policy.pt"
EPOCHS = (4, 8, 16)


def decisive_labels():
    start, size, repeats = SPLITS["train"]
    indices, answers, kinds = [], [], Counter()
    index = 0
    for offset in range(0, size, BLOCK):
        with np.load(CACHE/"train"/f"{start+offset}.npz") as shard:
            for actions, kind, outcomes in zip(shard["actions"], shard["kind"], shard["outcomes"], strict=True):
                valid = np.flatnonzero(actions >= 0)
                results = outcomes[valid].astype(float)
                best = results.mean(1).argmin()
                differences = results[np.arange(len(valid)) != best] - results[best]
                standard_errors = differences.std(1, ddof=1) / np.sqrt(repeats)
                if len(differences) and (differences.mean(1) >= np.maximum(0.25, 2*standard_errors)).all():
                    indices.append(index)
                    answers.append(valid[best])
                    action = actions[valid[best]]
                    category = "discover" if kind == 2 else "buy" if 8 <= action < 16 else {0:"end",1:"refresh",3:"upgrade"}[action]
                    kinds[category] += 1
                index += 1
    return torch.tensor(indices, device="cuda"), torch.tensor(answers, device="cuda"), dict(kinds)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(104_000_000)
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    with run_lock(RUN):
        parent_record = json.loads((PARENT.parent/"selection.json").read_bytes())
        if sha(PARENT) != parent_record["sha256"]:
            raise ValueError("D1 parent mismatch")
        banks = prepare_data(RUN)
        train, train_info = read_split(CACHE, "train")
        valid, val_info = read_split(CACHE, "val")
        selected, labels, classes = decisive_labels()
        protocol = dict(parent_sha256=sha(PARENT), seed=104_000_000, train=train_info, validation=val_info,
                        decision_filter="mean placement margin >=0.25 and >=2 paired standard errors against every other option",
                        retained=len(labels), targets=classes, validation_epochs=EPOCHS, batch=64,
                        heads_lr=4e-4, last_layer_lr=6e-5, full_state_kl=0.1, anchor_kl=0.30,
                        selection="minimum equal-kind validation regret among candidates within +0.20 mean places of D1 on both 96-seed exams; report failure if none pass",
                        evaluation="freeze before official scores, paired 384-seed games and 37.2 transfer; continuation labels use a scripted completion")
        write_json(OUT/"protocol.json", protocol)
        ref = load_model(PARENT)
        net = load_model(PARENT)
        anchor_source = ref
        if not (CACHE/"anchors.npz").exists():
            from optimize_recorded_boards import PARENT as A1
            anchor_source = load_model(A1)
        anchors = a1_anchors(CACHE, anchor_source)
        del anchor_source
        anchor_probs = scores(ref, anchors)
        base_probs = scores(ref, train)
        baseline, _ = measure(ref, valid)
        heads, layer = [], []
        for name,param in net.named_parameters():
            head = name.split(".")[0] in {"h_type","h_global","h_buy","h_choose"}
            last = name.startswith(f"trunk.layers.{net.cfg.layers-1}.")
            param.requires_grad_(head or last)
            if head:
                heads.append(param)
            if last:
                layer.append(param)
        opt = torch.optim.AdamW([{"params":heads,"lr":4e-4},{"params":layer,"lr":6e-5}], weight_decay=.001)
        config = torch.load(PARENT,map_location="cpu",weights_only=True)["model_config"]
        history = {}
        for epoch in range(1,EPOCHS[-1]+1):
            for batch in torch.randperm(len(labels),device="cuda").split(64):
                idx = selected[batch]
                ai = torch.randint(len(anchors["mask"]), (len(idx),),device="cuda")
                full = logits(net,train,idx)
                loss = F.cross_entropy(offered_logits(full,train,idx),labels[batch])
                loss += .10 * F.kl_div(full.log_softmax(-1),base_probs[idx],reduction="batchmean")
                loss += .30 * F.kl_div(logits(net,anchors,ai).log_softmax(-1),anchor_probs[ai],reduction="batchmean")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(heads+layer,1.0,error_if_nonfinite=True)
                opt.step()
            if epoch in EPOCHS:
                ckpt = RUN/f"epoch-{epoch}.pt"
                torch.save(dict(model=net.state_dict(), model_config=config, parent_sha256=sha(PARENT), epoch=epoch),ckpt)
                history[epoch], _ = measure(net, valid)
        del ref, net, train, anchors, base_probs, anchor_probs
        baseline_games = parent_record["validation"][str(parent_record["selected"])]
        for epoch in EPOCHS:
            results = assess(RUN/f"epoch-{epoch}.pt", banks["validation"], VALID, 96)
            h = history[epoch]
            h["games"] = {k:stats(v) for k,v in results.items()}
            h["guard"] = all(v["mean"] <= baseline_games[k]["mean"] + .20 for k,v in h["games"].items())
            print(epoch, h, flush=True)
        best = min(EPOCHS, key=lambda e:(not history[e]["guard"],history[e]["mean_regret"],e))
        shutil.copyfile(RUN/f"epoch-{best}.pt",OUT/"policy.pt")
        write_json(OUT/"selection.json",dict(selected=best,sha256=sha(OUT/"policy.pt"),validation=history,
                   D1_validation_regret=baseline,D1_validation_games=baseline_games,
                   validation_pass=history[best]["guard"] and history[best]["mean_regret"] < baseline["mean_regret"]))
        placements = json.loads((PARENT.parent/"placements.json").read_bytes())
        places = assess(OUT/"policy.pt", banks["test"], TEST, 384)
        write_json(OUT/"full-games.json",dict(summary={k:stats(v) for k,v in places.items()},placements=places,
            paired_vs={n:{k:compare(places[k],v) for k,v in placements[n].items()} for n in ("A1","D1")}))
        test, test_info = read_split(CACHE,"test")
        result,_ = measure(load_model(OUT/"policy.pt"),test)
        write_json(OUT/"synthetic-test.json",dict(**test_info, G1=result))


if __name__ == "__main__":
    main()
