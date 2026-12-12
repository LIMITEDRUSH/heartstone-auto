"""Fit matched prospective card encoders to two-round outcomes of observed real purchases."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from prepare_purchase_horizon37 import L, OUT, RUN, SEEDS, catalog, digest, frozen, np, protocol, read


class PurchaseModel(nn.Module):
    def __init__(self, cards, interaction):
        super().__init__()
        self.interaction = interaction
        self.card = nn.Embedding(cards,12,padding_idx=0)
        self.unit = nn.Sequential(nn.Linear(12+L.ITEM_F,40),nn.SiLU(),nn.Linear(40,32),nn.SiLU())
        self.state = nn.Sequential(nn.Linear(L.F["board"][0]+64,64),nn.SiLU(),nn.Linear(64,32))
        self.head = nn.Linear(96,4)
        with torch.no_grad():
            self.head.weight[:,64:].zero_()

    def encode(self, values, ids):
        return self.unit(torch.cat((torch.asinh(values),self.card(ids.long())),-1))

    def pool(self,x,ids):
        present = (ids!=0).unsqueeze(-1)
        return (self.encode(x,ids)*present).sum(1)/present.sum(1).clamp_min(1)

    def forward(self,d,ix):
        board = F.pad(d["board"][ix],(L.ITEM_F-L.MINION_F,0))
        own = self.pool(board,d["board_ids"][ix])
        hand = self.pool(d["hand"][ix],d["hand_ids"][ix])
        state = self.state(torch.cat((torch.asinh(d["globals"][ix]),own,hand),1))
        item = self.encode(d["item"][ix],d["card"][ix])
        terms = state*item if self.interaction else (state.square()+item.square())/2
        return self.head(torch.cat((state,item,terms),1))


def dataset(seed, fit, lock):
    parts = []
    roots = set()
    for i in range(1,129):
        if bool(i%8)!=fit:
            continue
        idx = OUT/str(seed)/f"block-{i:03}.json"
        if digest(idx)!=lock[f"{seed}/{i}"]:
            raise ValueError("Different raw-data lock")
        ref = read(idx)["file"]
        path = Path(ref["path"])
        if digest(path)!=ref["sha256"]:
            raise ValueError("Different two-round outcome data")
        with np.load(path,allow_pickle=False) as d:
            block = {k:d[k] for k in d.files}
        ids = set(block["root"])
        if ids & roots or len(set(zip(block["root"],block["turn"],strict=True)))!=len(block["root"]):
            raise ValueError("Duplicate root or purchase within turn")
        roots.update(ids)
        parts.append(block)
    data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    unique, group = np.unique(data.pop("root"),return_inverse=True)
    paid, at, turn = (data.pop(k) for k in ("paid","at","turn"))
    data.pop("lane")
    reached = data["label"]>0
    counts = np.bincount(group)
    w = 1/counts[group]
    partial = np.bincount(group,weights=reached,minlength=len(counts))
    wr = reached/np.maximum(1,partial[group])
    data["w"] = (w/w.mean()).astype(np.float32)
    data["wr"] = (wr/wr.mean()).astype(np.float32)
    return {k:torch.from_numpy(v) for k,v in data.items()}, dict(unique=unique,group=group,paid=paid,at=at,turn=turn)


def paused():
    return (RUN.parent/"buy-head-v1/pause.requested").exists()


def fit_seed(seed,data,meta,cards):
    for role in ("additive","interaction"):
        target = OUT/str(seed)/f"{role}-weights.json"
        if target.exists():
            continue
        torch.manual_seed(seed+47651)
        model = PurchaseModel(cards,role=="interaction")
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        trace=[]
        for epoch in range(1,9):
            if paused():
                return
            indices = np.random.default_rng([seed,epoch,901]).permutation(len(data["label"]))
            losses = []
            for start in range(0,len(indices),256):
                ix = torch.from_numpy(indices[start:start+256])
                pred = model(data,ix)
                ce = F.cross_entropy(pred[:,:3],data["label"][ix],reduction="none")
                error = F.smooth_l1_loss(pred[:,3],data["change"][ix],reduction="none")
                loss = (ce*data["w"][ix]+.25*error*data["wr"][ix]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
            trace.append(dict(epoch=epoch,updates=len(losses),mean_loss=float(np.mean(losses))))
        path=RUN/str(seed)/f"{role}-epoch-08.pt"
        tmp=path.with_suffix(".tmp")
        torch.save(dict(state=model.state_dict(),seed=seed,role=role,epoch=8),tmp)
        tmp.replace(path)
        frozen(target,dict(file=dict(path=str(path),sha256=digest(path)),roots=len(meta["unique"]),
            decisions=len(data["label"]),epochs=trace))


def interval(d):
    rng=np.random.default_rng(819179)
    b=np.concatenate([d[rng.integers(len(d),size=(200,len(d)))].mean(1) for _ in range(50)])
    return dict(gain=float(d.mean()),ci=np.quantile(b,[.0125,.9875]).tolist(),roots=len(d))


def evaluate(seed,held,meta,cards):
    group,unique=meta["group"],meta["unique"]
    label=held["label"]
    reached=label.numpy()>0
    counts=np.bincount(group)
    partial=np.bincount(group,weights=reached,minlength=len(unique))
    per,absolute={},{}
    for role in ("additive","interaction"):
        ref=read(OUT/str(seed)/f"{role}-weights.json")["file"]
        path=Path(ref["path"])
        if digest(path)!=ref["sha256"]:
            raise ValueError("Changed predictor")
        model=PurchaseModel(cards,role=="interaction")
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
        with torch.inference_mode():
            pred=torch.cat([model(held,ix) for ix in torch.arange(len(label)).split(256)])
            loss=F.cross_entropy(pred[:,:3],label,reduction="none").numpy()
            sq=(pred[:,3]-held["change"]).square().numpy()
        nll=np.bincount(group,weights=loss)/counts
        mse=np.bincount(group,weights=reached*sq)[partial>0]/partial[partial>0]
        per[role]=(nll,mse)
        absolute[role]=dict(nll=float(nll.mean()),mse=float(mse.mean()),accuracy=float((pred[:,:3].argmax(1)==label).float().mean()))
    differences=[interval(a-b) for a,b in zip(per["additive"],per["interaction"],strict=True)]
    rel=differences[1]["gain"]/absolute["additive"]["mse"]
    prior_paid=len(set(group[meta["paid"]]))
    enough=len(unique)>=256 and prior_paid>=64
    ok=enough and differences[0]["gain"]>=.01 and rel>=.02 and all(x["ci"][0]>0 for x in differences)
    return dict(roots=len(unique),decisions=len(label),paid_before_roots=prior_paid,
        classes=np.bincount(label.numpy(),minlength=3).tolist(),absolute=absolute,nll=differences[0],
        mse=differences[1],relative_mse_gain=rel,admitted=bool(ok))


def run():
    if (OUT/"results.json").exists():
        return
    lock=read(OUT/"data-lock.json")
    cards=len(catalog())
    fit_roots={}
    for s in SEEDS:
        data,meta=dataset(s,True,lock)
        fit_roots[s]=set(meta["unique"])
        fit_seed(s,data,meta,cards)
        del data,meta
        if paused():
            return
    frozen(OUT/"models.json",{f"{s}/{role}":digest(OUT/str(s)/f"{role}-weights.json")
           for s in SEEDS for role in ("additive","interaction")})
    held={}
    for s in SEEDS:
        data,meta=dataset(s,False,lock)
        if set(meta["unique"]) & set.union(*fit_roots.values()):
            raise ValueError("Cross-split root overlap")
        held[s]=evaluate(s,data,meta,cards)
        del data,meta
    frozen(OUT/"results.json",dict(by_seed=held,qualifies=all(v["admitted"] for v in held.values()),
        data=digest(OUT/"data-lock.json"),models=digest(OUT/"models.json"),validation_sources=0,sealed_sources=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("train",))
    parser.parse_args()
    torch.set_num_threads(1)
    protocol()
    run()
