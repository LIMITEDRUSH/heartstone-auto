"""Preserve the frozen paired exam, with a standalone public-input remedy for reproducible pre-fee near ties."""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import evaluate_postpayment_ppo37 as exam
from describe_reverse_warbands37 import digest, frozen, read


study = exam.study
OUT = study.OUT / "recovery" / "evaluation"
TOLERANCE = 2e-6
PREFIX_ERROR = "A learned continuation changed the fixed actor before its first payment"


def register():
    frozen(OUT / "protocol.json", dict(code=digest(Path(__file__)), original=digest(Path(exam.__file__)),
        evidence=digest(study.OUT/"recovery/diagnosis.json"), keys=exam.KEYS, tolerance=TOLERANCE,
        rule="First run the originally registered end-to-end exam. Its exact common-prepayment-prefix check occurs "
             "before scoring a candidate. Only that specific assertion, never rank, triggers the alternate execution. "
             "Preserve every original file. Re-run the four frozen roles on the same 1024 normal openings per seed, "
             "using the same thresholds, paired root intervals and tests. Only in the fixed warm component before "
             "first voluntary gold payment, if the two highest legal log scores differ by <=2e-6, evaluate that "
             "single state's identical public input and public menu history in row zero of a batch of 32 duplicates. "
             "Use its normal greedy action. The standalone rule has no access to reference actions, another trajectory, "
             "root ID, private information or future. Original variable-batch benchmark and every post-payment learner "
             "choice retain their original decoder. Reuse already executed original variable-batch controls. "
             "Only this execution with verified common prefixes can qualify if the numerical fallback is invoked. "
             "Any additional failure stops. No aggregate rank is read to choose whether to switch."))


@contextmanager
def canonical():
    menu_forward = study.exam.MenuPolicy.forward
    collector_forward = study.Collector.forward
    counts = Counter()
    cache = {}
    def scores(ctl, *args):
        z = menu_forward(ctl, *args)
        ctl.prefix_scores = z
        return z

    def choose(ctl, f, ids, mask, hero):
        out = collector_forward(ctl, f, ids, mask, hero)
        lp = ctl.prefix_scores.log_softmax(1)
        top = lp.topk(2,dim=1).values
        for j in study.torch.where(top[:,0]-top[:,1] <= TOLERANCE)[0].tolist():
            h = ctl.slots[j]//8
            if ctl.fees[h] is not None:
                continue
            previous = study.np.zeros(study.L.N_ACTIONS, dtype=study.np.uint8)
            for action,n in ctl.previous[j].items():
                previous[action] = n
            sig = study.fit.signature(f[j].numpy(),ids[j].numpy(),study.np.packbits(mask[j].numpy()),hero[j].numpy())
            token = (sig,previous.tobytes())
            if token not in cache:
                one = slice(j,j+1)
                z = study.fixed(ctl.clone.warm, f[one], ids[one], mask[one], hero[one])
                ctx = study.torch.from_numpy(study.fit.context(f[j].numpy())[None])
                stable = study.fixed(ctl.head.head,z,study.torch.from_numpy(previous[None]),ctx)
                cache[token] = int(stable.log_softmax(1).argmax(1).item())
            selected = cache[token]
            if not mask[j,selected] or abs(float(lp[j,ctl.proposed[j]]-lp[j,selected])) > TOLERANCE:
                raise ValueError("Single-state public actor changed a decisive or illegal choice")
            counts["eligible"] += 1
            if ctl.proposed[j] != selected:
                counts["changed"] += 1
                ctl.proposed[j] = selected
                out[j].zero_()
                out[j,selected] = 1.
        return out

    original_play = study.play
    def per_block(*args, **kwargs):
        cache.clear()
        return original_play(*args, **kwargs)

    with patch.object(study.exam.MenuPolicy,"forward",scores), patch.object(study.Collector,"forward",choose), patch.object(study,"play",per_block):
        yield counts


def fixture():
    dst = OUT/"verified.json"
    if dst.exists():
        return
    s = 19001
    key = study.KEYS[s]+128*80
    field,cat,_,_ = study.order.study.inputs()
    net,head,_ = study.restore(cat,s,"public",79)
    with canonical() as counts:
        blocks,cost,_ = study.panel(field,cat,net,head,s,key,"public")
    frozen(dst,dict(protocol=digest(OUT/"protocol.json"),unscored_cost=cost,
        matched_all_four=True,roots=len(blocks[0]),standalone_recomputations=dict(counts)))


def run():
    dest = exam.OUT
    result = dest/"results.json"
    if result.exists():
        return
    if not (OUT/"verified.json").exists():
        raise ValueError("Standalone near-tie execution fixture missing")
    dest.mkdir(parents=True,exist_ok=True)
    trigger = OUT/"trigger.json"
    if not trigger.exists():
        try:
            exam.run()
            return
        except ValueError as error:
            if str(error) != PREFIX_ERROR:
                raise
            raw = {str(p.relative_to(dest)):digest(p) for p in dest.glob("*/*/*.json")}
            frozen(trigger,dict(error=PREFIX_ERROR,unmodified_receipts=raw))
    target = dest/"canonical"
    target.mkdir(parents=True,exist_ok=True)
    for src in dest.glob("*/original/*.json"):
        frozen(target/src.relative_to(dest),read(src))
    with canonical(), patch.object(exam,"OUT",target), patch.object(study,"RUN",study.RUN/"canonical-eval"):
        exam.run()
    if (target/"results.json").exists():
        summary = read(target/"results.json")
        frozen(result,dict(**summary,execution="standalone-row-zero-near-ties",source=digest(target/"results.json"),
                           trigger=digest(trigger),method=digest(OUT/"protocol.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("fixture","run"))
    mode = cli.parse_args().mode
    register()
    study.torch.set_num_threads(1)
    with study.mix.research.run_lock(OUT), study.base.p.replay.recover.deferred_opponent_discover(), study.order.native_support():
        (fixture if mode=="fixture" else run)()
