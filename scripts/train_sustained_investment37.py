"""Maintain both expensive and conservative early-game experience after the investment head becomes confident."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_sequential_payment37 as prior

train, base, c, study, r, mix, store = prior.train, prior.base, prior.c, prior.study, prior.r, prior.mix, prior.store
torch, np, L = prior.torch, prior.np, prior.L
OUT = prior.OUT.parent / "sustained-investment-v1"
RUN = prior.RUN.parent / OUT.name
START, FIRST, END = prior.START, prior.START + 64, prior.END


class Sustained(prior.PaymentPolicy):
    diagnostic = None
    draws = None

    def forward(self, f, ids, mask, hero):
        if self.diagnostic is not None:
            # Fixed evaluation funding: same indexed choice on a turn whenever the gate actually opens.
            # Only this first decision is assigned; all later legal opportunities remain autonomous.
            raw = self.actor(f[:, :-2], ids, mask, hero)
            ix = torch.where(f[:, -2] > 0)[0]
            if not len(ix):
                return raw
            if self.draws is None or len(self.draws) != len(f):
                raise ValueError("Funding diagnostic lost the owned native lanes")
            choices = raw[ix].clone()
            choices[:, L.A_UPGRADE] = -1e9
            chosen = torch.where(self.draws[ix] < self.diagnostic, L.A_UPGRADE, choices.argmax(1))
            forced = torch.full_like(choices, -1e9)
            forced[torch.arange(len(ix)), chosen] = 0
            return torch.index_copy(raw, 0, ix, forced)
        raw = super().forward(f, ids, mask, hero)
        if self.decoder != "sample":
            return raw
        ix = torch.where((f[:, -2] > 0) & (f[:, -1] != 0))[0]
        if not len(ix):
            return raw
        old = raw[ix].log_softmax(1)
        probability = old[:, L.A_UPGRADE].exp()
        adjusted_p = torch.where(f[ix,-1]>0, .55+.40*probability, .02+.22*probability)
        nonpay = old.clone()
        nonpay[:, L.A_UPGRADE] = -1e9
        adjusted = nonpay.log_softmax(1) + torch.log1p(-adjusted_p)[:,None]
        adjusted[:,L.A_UPGRADE] = adjusted_p.log()
        return torch.index_copy(raw,0,ix,adjusted)


def receipt(seed,i):
    return OUT/str(seed)/f"update-{i:03}.json"


def restore(cat, seed, i, original=False):
    # All tensors and optimizer parameter groups match the original payment learner exactly.
    with patch.object(prior, "PaymentPolicy", Sustained):
        model, opt = prior.restore(cat, seed, i if original else START)
    if not original and i>START:
        ref=mix.read(receipt(seed,i))["checkpoint"]
        path=Path(ref["path"])
        r.train.old.expect_sha(path,ref["sha256"])
        z=torch.load(path,map_location="cpu",weights_only=True)
        if (z["seed"],z["i"],z["native"],z["next"])!=(seed,i,study.repair.NEW,train.KEYS[seed]+128*(i+1)):
            raise ValueError("Wrong sustained experience checkpoint")
        model.load_state_dict(z["model"])
        opt.load_state_dict(z["opt"])
    return model,opt


def funding_test(field, model, seed, key, probability):
    draws=np.random.default_rng([key,72737]).random((32,21))
    observe=c.observation
    def tracked(env,seats,live):
        obs,own,moves=observe(env,seats,live)
        use=own[obs["action_mask"][own].sum(1)>1]
        t=(20*obs["features"][use,0]).round().astype(int).clip(0,20)
        model.draws=torch.from_numpy(draws[use//8,t])
        return obs,own,moves
    model.diagnostic=probability
    try:
        with patch.object(c,"observation",tracked):
            rows,cost,_=prior.play(field,model,seed,key,"learned")
        for h,g in enumerate(rows):
            for e in g["gate_events"]:
                if (e["action"]==L.A_UPGRADE)!=(draws[h,e["turn"]]<probability):
                    raise ValueError("Wrong paired assigned funding at a real eligible decision")
        return rows,cost
    finally:
        model.diagnostic=None
        model.draws=None


def protocol():
    window=prior.OUT/"exploration/updates-017-064.json"
    last=mix.read(window)["equal"]
    if last["estimate"][2]>=.10 or last["interval"][2][1]>=.15:
        raise ValueError("The stated disappearance of high-tier exposure was not supported")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),evidence=r.train.sha(window),
        original=r.train.sha(prior.OUT/"protocol.json"),native=study.repair.NEW,seeds=train.KEYS,
        updates=[START,FIRST,END],sources=185,
        treatment="Reproduce original sequential-payment initialization and its ordinary actor plus AdamW exactly. "
        "Same 32 complete normal native starts, actual prices, stochastic stream, original outcome utility and "
        "PPO code per update. On the 8 high-tilt origins only, invest at the first genuinely affordable ordinary "
        "positive price in T2..9 with p=.55+.40*old_p. On 8 low-tilt p=.02+.22*old_p, on 16 neutral preserve "
        "old_p exactly. All downstream recruit decisions are learned with original full economic support. Use "
        "the actual mixture probability for sampling and gradient. There is no pay-count or tier reward. "
        "Greedy deployment removes every training tilt; never classify exercise payments as autonomous.",
        stage="At 64 new updates stop learning until a fixed test compares both trained economic continuations. "
        "First in neutral and then under the exact same prespecified .70/.15 exogenous first-eligible funding "
        "coin at each T2..9; same indexed root+turn coin independent of learned logits. Other actions greedy. "
        "Funding interventions quantify suffix skill separately from natural timing. 192 fresh shared ordinary "
        "cold starts/seed from keys 761735037+64*j for j=0..5. Compare new and equal-budget original learner "
        "at absolute 128 and unchanged initial at 64. Report paid paths and exact higher-tier deployments. "
        "Persist to 256 only if in training updates 17..64 the high group reached T5 by T10 at least 20pp more "
        "than low within each seed, high-funded raw placement better vs matched separate in both seeds, equal "
        "gain >=.10 and root 95% lower>0; neutral greedy vs matched no worse than -.20 per seed, and >=8 real "
        "higher-tier paid-then-fielded origins per seed under high funding. Otherwise retire. Development alone; "
        "do not sample 40 or 39. If qualified, terminal test on 384 fresh shared normal origins, prespecified "
        "keys 771735037+64*j, same matched/initial, forced diagnostic roles and gates; additionally require "
        "positive neutral greedy gain vs matched and initial each seed, >=.20 equally vs matched with 95% "
        "lower>0, autonomous paid and >=16 higher-tier deployments, >=1 first and neutral top4/eighth "
        "no worse than two percentage points vs matched in each seed, before any larger independent confirmation."))


def engineer(field,cat):
    dst=OUT/"engineering.json"
    if dst.exists():
        return
    checks={}
    for seed in train.KEYS:
        model,_=restore(cat,seed,START)
        old,_=prior.restore(cat,seed,START)
        key=train.KEYS[seed]+128*START+72
        normal=prior.play(field,old,seed,key,"learned")[0]
        same=prior.play(field,model,seed,key,"learned")[0]
        if normal!=same:
            raise ValueError("Neutral deployment changed on the shared starting policy")
        rows,_,data=prior.play(field,model,seed,key,"sample")
        idx=torch.where(data["f"][:,-2]>0)[0]
        inputs=[data[k][idx] for k in ("f","ids","mask","hero")]
        old.decoder="sample"
        with torch.no_grad():
            prior_z=old(*inputs).log_softmax(1)
        now=model(*inputs).log_softmax(1)
        shift=inputs[0][:,-1]
        p=now[:,L.A_UPGRADE].exp()
        q=prior_z[:,L.A_UPGRADE].exp()
        expected=torch.where(shift>0,.55+.40*q,torch.where(shift<0,.02+.22*q,q))
        if len(shift.unique())!=3 or not torch.allclose(p,expected,atol=2e-6):
            raise ValueError("Behavior and intended native payment probabilities differ")
        drop=torch.arange(245)!=L.A_UPGRADE
        if not torch.allclose(now[:,drop].log_softmax(1),prior_z[:,drop].log_softmax(1),atol=1e-5):
            raise ValueError("Relative nonpayment policy changed in a funded menu")
        model.zero_grad(set_to_none=True)
        now[:,L.A_UPGRADE].mean().backward()
        grad=float(model.gate[-1].weight.grad.norm())
        if not np.isfinite(grad) or grad<=0:
            raise ValueError("No gradient through the early option")
        tested,_=funding_test(field,model,seed,key,.70)
        checks[seed]=dict(neutral_identical=len(same), menus=len(idx),gradient=grad,
            high_min=float(p.detach()[shift>0].min()),low_max=float(p.detach()[shift<0].max()),
            independent_coin_verified=sum(len(g["gate_events"]) for g in tested),
            sampled=prior.coverage(rows))
    store.freeze(dst,checks)


def train_to(field,cat):
    if (OUT/"retired.json").exists() or (OUT/"locked.json").exists():
        return
    engineer(field,cat)
    screen=OUT/"interim/results.json"
    if screen.exists() and not mix.read(screen)["qualifies"]:
        store.freeze(OUT/"retired.json",dict(reason="prespecified sustained operating screen failed",result=r.train.sha(screen)))
        return
    stop=END if screen.exists() else FIRST
    models={}
    for i in range(START+1,stop+1):
        for seed in train.KEYS:
            if base.paused():
                return
            dst=receipt(seed,i)
            if dst.exists():
                continue
            if seed not in models:
                models[seed]=restore(cat,seed,i-1)
            model,opt=models[seed]
            key=train.KEYS[seed]+128*i
            rows,cost,data=prior.play(field,model,seed,key,"sample")
            metrics=base.update(model,opt,data,key,32)
            del data
            path=RUN/str(seed)/f"update-{i:03}.pt"
            store.durable(path,lambda fd:torch.save(dict(seed=seed,i=i,native=study.repair.NEW,next=key+128,
                model=model.state_dict(),opt=opt.state_dict()),fd))
            tape=path.with_suffix(".json.gz")
            sha=c.gzip_write(tape,rows)
            groups={str(v):prior.coverage([g for g in rows if np.sign(g["training_shift"])==v]) for v in (-1,0,1)}
            store.freeze(dst,dict(seed=seed,i=i,key=key,cost=cost,metrics=metrics,groups=groups,
                absolute=mix.dev.score(rows),tape=dict(path=str(tape),sha256=sha),
                checkpoint=dict(path=str(path),sha256=r.train.sha(path))))
            print(seed,i,metrics["decisions"],flush=True)
    store.freeze(OUT/("interim-locked.json" if stop==FIRST else "locked.json"),
                 {s:mix.read(receipt(s,stop))["checkpoint"] for s in train.KEYS})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","train"))
    mode=cli.parse_args().mode
    protocol()
    if mode=="train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),train.native_support():
            train_to(*study.inputs()[:2])
