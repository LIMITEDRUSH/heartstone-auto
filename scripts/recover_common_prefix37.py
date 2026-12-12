"""Enforce the already specified common prefix at two observed float32 batch-row near ties."""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import learn_sale_financing37 as sale
import parallel_postpayment_ppo37 as coordinator
import train_postpayment_ppo37 as paid
from describe_reverse_warbands37 import archive, digest, frozen, read


TOL = 2e-6


def register(study):
    path = study.OUT / "recovery"
    frozen(path / "amendment.json", dict(code=digest(Path(__file__)), original=digest(study.OUT / "protocol.json"),
        observed=digest(path / "diagnosis.json"), tolerance=TOL,
        fix="Preserve all original actions, rules, seeds, thresholds and budgets except resolving numeric variation "
            "between batch rows on verified identical pre-intervention observations. In PPO the public arm's first "
            "sample supplies exact full-public-input hashes and actual pre-fee native decisions. All sibling draws "
            "and the other baseline arm verify those hashes before using that common action. Only lawful discrepancies "
            "within 2e-6 of the actual greedy log probability are allowed. After the payment, original action sampling, "
            "return, update and optimizer are untouched. For financing, reuse the keep arm's pre-sale parent score "
            "margin only if the public prefix hash, sale, shop slots, all other features and all other pivot fields "
            "match and only the continuous parent margin differs by <=2e-6. No post-treatment feature, award, "
            "outcome or source used to resolve a discrepancy. All remaining original assertions still execute. "
            "Previously completed blocks stay immutable. New simulations to reproduce or verify are engineering only."))


@contextmanager
def sale_recovery():
    play, pivot = sale.play, sale.Financer.pivot
    reference, fixes = {}, []

    def get_pivot(self, *args):
        result = pivot(self, *args)
        if result is None:
            return None
        h = args[-1]
        identity = (self.origins[h], result["at"])
        if self.arm == "keep":
            reference[identity] = (result, self.hashes[h].hexdigest())
        elif identity in reference:
            old, prefix = reference[identity]
            if result != old:
                a, b = result["x"], old["x"]
                if (self.hashes[h].hexdigest() != prefix or {**result,"x":b} != old or
                    a[:15]+a[16:] != b[:15]+b[16:] or not abs(a[15]-b[15]) <= TOL):
                    raise ValueError("Financing change exceeds the verified pre-sale score margin")
                fixes.append(dict(arm=self.arm,root=identity[0],at=identity[1],margin=a[15],canonical=b[15]))
                result = dict(result, x=b.copy())
        return result

    def shared(field, cat, models, enum, arm, s, key):
        if arm == "keep":
            reference.clear()
            fixes.clear()
        result = play(field,cat,models,enum,arm,s,key)
        if arm == "trade" and fixes:
            frozen(sale.OUT / "recovery" / f"adjustments-{s}-{key}.json", fixes)
        return result

    with patch.object(sale,"play",shared), patch.object(sale.Financer,"pivot",get_pivot):
        yield


@contextmanager
def paid_recovery(directory):
    play = paid.play
    forward = paid.Collector.forward
    score = paid.exam.MenuPolicy.forward
    anchors, fixes = [], []
    key_in_memory = None
    capturing = False

    def record_scores(self, *args):
        z = score(self, *args)
        self.unrounded_scores = z
        return z

    def common_actions(self, f, ids, mask, hero):
        out = forward(self, f, ids, mask, hero)
        for j, slot in enumerate(self.slots):
            h = slot//8
            if self.fees[h] is not None:
                continue
            step = str(self.at[h])
            sig = paid.fit.signature(f[j].numpy(),ids[j].numpy(),paid.np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
            proposal = int(self.proposed[j])
            if capturing:
                anchors[h][step] = [sig, proposal]
                continue
            reference_sig, choice = anchors[h][step]
            if reference_sig != sig or not mask[j,choice]:
                raise ValueError("Pre-payment actor input or reference legality differs")
            if choice != proposal:
                lp = self.unrounded_scores[j].log_softmax(0)
                gap = float(lp[proposal]-lp[choice])
                if not abs(gap) <= TOL:
                    raise ValueError("Non-numerical difference in pre-payment policy")
                self.proposed[j] = choice
                out[j].zero_()
                out[j,choice] = 1.
                fixes.append(dict(root=self.origins[h],at=int(step),proposed=proposal,reference=choice,log_gap=gap))
        return out

    def paired(field,cat,net,head,s,key,copy,train):
        nonlocal key_in_memory, capturing
        if not train:
            return play(field,cat,net,head,s,key,copy,train)
        path = directory / str(s) / f"{key}.json.gz"
        receipt = directory / str(s) / f"{key}.json"
        fresh = (s,key) != key_in_memory
        if fresh:
            anchors.clear()
            if receipt.exists():
                ref = read(receipt)
                anchors.extend(archive(path,ref["sha256"]))
            elif copy == 0:
                anchors.extend({} for _ in range(32))
            else:
                raise ValueError("Canonical PPO prefix missing")
        capturing = fresh and not receipt.exists()
        key_in_memory = (s,key)
        fixes.clear()
        result = play(field,cat,net,head,s,key,copy,train)
        if capturing:
            sha = paid.c.gzip_write(path, anchors)
            frozen(receipt,dict(seed=s,key=key,sha256=sha,origin_count=len(anchors)))
        if fixes:
            import hashlib, json
            tag = hashlib.sha256(json.dumps(fixes,sort_keys=True).encode()).hexdigest()[:16]
            frozen(directory / str(s) / f"aligned-{key}-{copy}-{tag}.json",fixes)
        return result

    with patch.object(paid,"play",paired), patch.object(paid.Collector,"forward",common_actions), patch.object(paid.exam.MenuPolicy,"forward",record_scores):
        yield


def verify_sale():
    field,cat,_,_ = paid.order.study.inputs()
    s,i = 29003,32
    weights = sale.mid.actors(cat,s)
    canonical = sale.history.catalog()
    tiers = paid.np.zeros(len(canonical),int)
    for cid,x in cat.cards.items():
        tiers[cid] = x["tier"] or 0
    out,run = sale.OUT,sale.RUN
    with patch.multiple(sale,OUT=out/"recovery"/"fixture",RUN=run/"recovery"/"fixture"), sale_recovery():
        sale.batch(field,cat,weights,(canonical,tiers),s,i,sale.KEYS[i],False)
        ref = read(sale.OUT/str(s)/f"block-{i:03}.json")
        artifact = sale.OUT/"recovery"/f"adjustments-{s}-{sale.KEYS[i]}.json"
        fixes = read(artifact)
    frozen(out/"recovery/verified.json",dict(seed=s,index=i,placements_scored=0,matched_every_prefix=True,
          corrections=fixes,engineering_cost=ref["costs"],amendment=digest(out/"recovery/amendment.json")))


def verify_paid():
    s = 19001
    field,cat,_,_ = paid.order.study.inputs()
    costs, adjusted = {}, []
    with paid_recovery(paid.RUN/"recovery"/"fixture"):
        key = paid.KEYS[s]+128*80
        for role in paid.ROLES:
            net,head,_ = paid.restore(cat,s,role,79)
            rows, costs[role], batch = paid.panel(field,cat,net,head,s,key,role)
            prefix = list(map(paid.prefix, rows[0]))
            if not adjusted:
                adjusted = prefix
            elif adjusted != prefix:
                raise ValueError("Eight trajectories do not have common pre-payment states")
            del rows,batch
    fixes = [read(p) for p in (paid.RUN/"recovery/fixture"/str(s)).glob(f"aligned-{key}-*.json")]
    frozen(paid.OUT/"recovery/verified.json",dict(seed=s,update=80,normal_roots=len(adjusted),arms=2,copies=4,
           shared_prefixes_verified=True,unscored_engineering=costs,identical_input_tie_alignments=fixes,
           amendment=digest(paid.OUT/"recovery/amendment.json")))


def run(mode, seed):
    study = sale if mode in ("verify-sale","sale") else paid
    register(study)
    if mode.startswith("verify"):
        with paid.base.p.replay.recover.deferred_opponent_discover(), paid.order.native_support():
            (verify_sale if study is sale else verify_paid)()
        return
    if not (study.OUT/"recovery/verified.json").exists():
        raise ValueError("Prefix correction requires its original failing block to pass first")
    if mode == "sale":
        with sale_recovery(), paid.mix.research.run_lock(sale.OUT), paid.base.p.replay.recover.deferred_opponent_discover(), paid.order.native_support():
            sale.protocol()
            sale.run()
    elif mode == "seed":
        with paid_recovery(paid.RUN/"recovery"/"formal"):
            coordinator.worker(seed,False)
    else:
        spawn = coordinator.subprocess.Popen
        def canonical_worker(command):
            if command[-2] != "seed" or Path(command[-3]).name != "parallel_postpayment_ppo37.py":
                raise ValueError("Unexpected seed worker")
            return spawn([*command[:-3],str(Path(__file__).resolve()),*command[-2:]])
        with patch.object(coordinator.subprocess,"Popen",canonical_worker):
            coordinator.coordinate(False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("verify-sale","verify-paid","sale","seed","run"))
    p.add_argument("seed",nargs="?",type=int,choices=(19001,29003))
    args = p.parse_args()
    paid.torch.set_num_threads(1)
    run(args.mode,args.seed)
