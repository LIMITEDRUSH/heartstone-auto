"""Measure held retrospective action likelihood separately from the prospective native command trial."""
from pathlib import Path

import train_native_round_options37 as fit

torch, np, mix, store, r, L = fit.torch, fit.np, fit.mix, fit.store, fit.r, fit.L
OUT = fit.OUT / "offline-diagnostic"


def run():
    dest = OUT/"results.json"
    if dest.exists():
        return
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),locked=r.train.sha(fit.OUT/"locked.json"),
        held=fit.offline.HELD,units="All elective decisions T2..14 from every eighth retained block. "
        "Average negative log likelihood within each opening, then equally over the 512 held openings. "
        "Use the hindsight command only here, flip its investment and trading bits separately at identical states "
        "and strictly causal progress. Report actual event log probabilities and greedy agreement pooled over each "
        "factual event class. Held relative to option fitting; some openings historically participated in the "
        "original whole64 initialization. These likelihoods cannot establish executable control or utility."))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.25)
    _,cat,_,_ = fit.order.study.inputs()
    report = {}
    for s in fit.dataset.SEEDS:
        model = fit.network(cat,s).to(device).eval()
        fit.restore(s,fit.EPOCHS,model)
        by_root,counts,outcomes = [], np.zeros(4,int), np.zeros((4,4,2))
        for i in fit.offline.HELD:
            if fit.base.paused():
                return
            with fit.offline.shard(s,i,"actor") as d:
                f,lane,turns,events,lo,hi,past,mode = fit.read_rounds(d)
                mode = np.repeat(mode,hi-lo)
                use = np.flatnonzero((turns>=2)&(turns<=14))
                inputs = [torch.as_tensor(z[use],device=device) for z in (
                    f,d["ids"],np.unpackbits(d["mask"],axis=1,count=245).astype(bool),d["hero"],mode,past)]
                actions = d["action"][use].astype(np.int64)
            rows = []
            with torch.inference_mode():
                for j in torch.arange(len(use),device=device).split(256):
                    f0,ids,mask,hero,command,hist = (x[j] for x in inputs)
                    original = model.original(f0,ids,mask,hero)
                    outputs = [original] + [model(f0,ids,mask,hero,command ^ k,hist)[0] for k in (0,2,1)]
                    act = torch.as_tensor(actions[j.cpu().numpy()],device=device)
                    nll = torch.stack([torch.nn.functional.cross_entropy(z,act,reduction="none") for z in outputs],1)
                    hit = torch.stack([z.argmax(1)==act for z in outputs],1)
                    rows.append(torch.stack((nll,hit),2).cpu().numpy())
            metrics = np.concatenate(rows)
            for h in range(32):
                subset = metrics[lane[use]==h]
                if not len(subset):
                    raise ValueError("Missing held opening from the diagnostic denominator")
                by_root.append(subset.mean(0))
            for k in range(4):
                selected = events[use,k].astype(bool)
                counts[k] += selected.sum()
                outcomes[k] += metrics[selected].sum(0)
        roots = np.asarray(by_root)
        if len(roots)!=512 or not counts.all():
            raise ValueError("Incomplete held option denominator")
        delta = roots[:,0,0]-roots[:,1,0]
        rng = np.random.default_rng(s+856901)
        boot = delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
        report[str(s)] = dict(roots=len(roots),root_nll_and_accuracy=roots.mean(0).tolist(),
            nll_gain_given_realized_mode=dict(mean=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist()),
            observed_event_counts=counts.tolist(),observed_event_nll_and_accuracy=(outcomes/counts[:,None,None]).tolist())
    store.freeze(dest,dict(policies=["unconditional","hindsight-mode","opposite-payment-bit","opposite-trade-bit"],
        events=["paid_upgrade","sale","shop_buy","hand_play_or_magnet"],results=report))


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        run()
