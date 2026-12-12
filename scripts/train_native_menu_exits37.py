"""Learn action scores from prior visits to the same visible recruit menu within one turn."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import train_native_iql37 as offline

order, base, mix, store, r = offline.order, offline.base, offline.mix, offline.store, offline.r
np, torch, L = offline.np, offline.torch, offline.L
OUT = offline.OUT.parent / "native-menu-exits-v1"
RUN = offline.RUN.parent / OUT.name
SEEDS = tuple(offline.dataset.SEEDS)
ROLES = ("observed", "departure")
EPOCHS = 6


def register():
    store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), native=order.study.repair.NEW,
        data=r.train.sha(offline.OUT/"data-lock.json"), base={s:mix.read(offline.receipt(s,"bc",offline.ACTOR))["checkpoint"] for s in SEEDS},
        fit=offline.FIT, seeds=SEEDS, epochs=EPOCHS, sources=185,
        evidence="The unchanged normal clones exhausted 50 native actions while retaining >=3 gold on 79/512 and "
                 "50/512 prior development games. Examined fitting block 1 for each seed: 32/30 openings had an "
                 "elective action followed by a different eventual departure at identical actor inputs. Prior fixed "
                 "immediate inverse-move/refreeze penalties and prompt-specific learning did not solve normal operation.",
        inference="Use the complete frozen clone plus a learned signed adjustment only for an action previously "
                  "taken at this same actor-visible menu this recruit turn. Identity compares all actor float features, "
                  "visible card IDs including hero and powers, and the full 245-action native mask, by exact bytes. "
                  "These are equal public encodings, not proof of hidden game-state identity. Record accepted elective "
                  "actions only. No state IDs in network, rule overrides, value lookup, teacher or special upgrade bias.",
        labels="Same history in both arms. Observed uses the current logged action; departure uses the actual action "
               "at the last observation of the exact menu in the same round and lobby. Targets use later trajectory "
               "only in training. Neither label is claimed optimal. No outcome selection, forced-action imitation, "
               "gold imputation or optimistic ranking. First visit always preserves the frozen scores.",
        learn="Within each fitting lobby choose up to 16 distinct repeated menus uniformly, up to three noninitial "
              "visits per menu without replacement. Weight lobbies equally and menus equally inside each lobby. "
              "Keep all actual earlier counts. Divide a fixed, learnable action-family coefficient into global, "
              "post-T7 and currently >=3 gold terms, times log1p(previous identical departures by this action). "
              "Six deterministic shuffled passes over frozen examples, scored by the greedy deployment clone. "
              "Fresh Adam .025, squared coefficient penalty .002, norm clip 2. Fixed endpoints only. "
              "Coverage requires at least 128 distinct fitting openings per seed with different actual/departure targets.",
        screen="512 fresh normal openings per seed and arm with identical native and training-record streams; "
               "compare departure against observed and frozen clone. Each seed must beat both in mean rank, have "
               "fewer funded-cap games than clone, no fewer firsts than clone and >=1 first, >=32 voluntary paid "
               "games and >=16 followed by higher-tier same-entity fielding, top4 and eighth protection 2pp vs clone. "
               "Equal-seed gain vs clone >=.10, paired root lower>0; vs observed lower>0. An operational advance "
               "does not by itself qualify investment timing, stage 5 or 6. No protected sources."))


def signature(f, ids, packed, hero):
    digest = hashlib.sha256()
    for a, dtype in ((f,np.float32),(ids,np.int16),(packed,np.uint8),(hero,np.int16)):
        digest.update(np.asarray(a,dtype=dtype).tobytes())
    return digest.digest()


def families():
    bounds = [*range(1,9), L.A_SELL, L.A_ACTIVATE, L.A_CHOOSE, L.A_PLAY, L.A_MAGNETIZE, L.A_MOVE, L.A_MOVE+1]
    return np.searchsorted(bounds,np.arange(L.N_ACTIONS),side="right")


def context(f):
    return np.asarray([1.,round(float(f[0])*20)>=8,round(float(f[7])*10)>=3], np.float32)


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        index = torch.as_tensor(families())
        self.register_buffer("family",index)
        self.coef = torch.nn.Parameter(torch.zeros(3,int(index.max())+1))

    def forward(self, z, seen, ctx):
        return z + (ctx@self.coef)[:,self.family] * seen.float().log1p()


def examples(data, seed, block):
    f, ids, mask, hero, action, lane = (data[k] for k in ("f","ids","mask","hero","action","lane"))
    turns = np.rint(20*f[:,0]).astype(int)
    menus = defaultdict(lambda:defaultdict(list))
    for j in range(len(f)):
        sig = signature(f[j],ids[j],mask[j],hero[j])
        menus[int(lane[j])][(turns[j],sig)].append(j)
    rng = np.random.default_rng([seed,block,893510])
    data_rows = []
    for h, groups in menus.items():
        repeated = [rows for rows in groups.values() if len(rows)>1]
        chosen = rng.choice(len(repeated),min(16,len(repeated)),replace=False)
        for i in chosen:
            rows = repeated[i]
            visits = rng.choice(np.arange(1,len(rows)),min(3,len(rows)-1),replace=False)
            for step in visits:
                j = rows[step]
                prev = np.bincount(action[rows[:step]],minlength=L.N_ACTIONS)
                last = action[rows[-1]]
                if not np.unpackbits(mask[j],count=L.N_ACTIONS)[last] or prev.max()>255:
                    raise ValueError("Invalid menu departure or prefix count")
                data_rows.append((j,prev,context(f[j]),action[j],last,1/(len(chosen)*len(visits)),h))
    if not data_rows:
        raise ValueError("No observed repeated menu in block")
    ix, history, ctx, actual, last, mass, halls = map(np.asarray,zip(*data_rows,strict=True))
    return (f[ix],ids[ix],np.unpackbits(mask[ix],axis=1,count=L.N_ACTIONS).astype(bool),hero[ix]),dict(
        history=history.astype(np.uint8),context=ctx,observed=actual,departure=last,mass=mass.astype(np.float32),lane=halls)


def clone(cat,seed):
    model = order.restore(cat,seed,"whole",64)[0].eval()
    offline.restore(seed,"bc",offline.ACTOR,model,None,"cpu")
    return model.requires_grad_(False)


def fixture():
    f=np.zeros((5,10),np.float32)
    f[:,0]=.4
    f[:,7]=.3
    inp=dict(f=f,ids=np.zeros((5,2),np.int16),mask=np.full((5,31),255,np.uint8),
             hero=np.zeros((5,3),np.int16),action=np.asarray([2,2,0,2,1],np.uint8),lane=np.asarray([0,0,0,1,1]))
    _,d=examples(inp,19001,1)
    assert sorted(zip(d["lane"],d["history"][:,2],d["observed"],d["departure"]))==[(0,1,2,0),(0,2,0,0),(1,1,1,1)]
    assert (d["context"]==1).all() and sum(d["mass"])==2 and np.allclose(context(np.zeros(10)),[1,0,0])
    head=Head()
    z=torch.randn(3,L.N_ACTIONS)
    h=torch.from_numpy(d["history"])
    ctx=torch.from_numpy(d["context"])
    assert torch.equal(z,head(z,h,ctx))
    loss=torch.nn.functional.cross_entropy(head(z,h,ctx),torch.from_numpy(d["departure"]).long())
    loss.backward()
    assert head.coef.grad.abs().sum()>0
    with torch.no_grad(): head.coef.fill_(-1.)
    assert torch.equal(z,head(z,torch.zeros_like(h),ctx))


def prepared(seed,i):
    return OUT/str(seed)/f"block-{i:03}.json"


def prepare(cat,seed):
    model = clone(cat,seed)
    for i in offline.FIT:
        if base.paused():
            return False
        receipt = prepared(seed,i)
        if receipt.exists():
            continue
        with offline.shard(seed,i,"actor") as d:
            inp,data = examples(d,seed,i)
        args = [torch.as_tensor(a) for a in inp]
        with torch.inference_mode():
            data["scores"] = torch.cat([model(*(a[j] for a in args)) for j in torch.arange(len(args[0])).split(128)]).numpy()
        path = RUN/str(seed)/f"menu-{i:03}.npz"
        store.durable(path,lambda fd:np.savez_compressed(fd,**data))
        changed = data["observed"]!=data["departure"]
        store.freeze(receipt,dict(file=dict(path=str(path),sha256=r.train.sha(path)),draws=len(changed),
            changed=int(changed.sum()), changed_openings=len(np.unique(data["lane"][changed])),
            openings=len(np.unique(data["lane"])),source=r.train.sha(offline.dataset.receipt(seed,i))))
    return True


def checkpoint(seed,role,ep):
    return OUT/str(seed)/role/f"epoch-{ep:02}.json"


def restore(seed,role,ep,head,opt=None):
    ref=mix.read(checkpoint(seed,role,ep))["weight"]
    path=Path(ref["path"])
    offline.checked(path,ref["sha256"])
    save=torch.load(path,map_location="cpu",weights_only=True)
    if (save["seed"],save["role"],save["epoch"],save["design"])!=(seed,role,ep,r.train.sha(OUT/"protocol.json")):
        raise ValueError("Wrong menu head checkpoint")
    head.load_state_dict(save["model"])
    if opt is not None:
        opt.load_state_dict(save["optimizer"])


def fit(seed,role):
    head = Head()
    opt = torch.optim.Adam(head.parameters(),lr=.025)
    first = next((e for e in range(1,EPOCHS+1) if not checkpoint(seed,role,e).exists()),EPOCHS+1)
    if first>1: restore(seed,role,first-1,head,opt)
    for epoch in range(first,EPOCHS+1):
        rng = np.random.default_rng([seed,epoch,893551])
        nll = weight = 0.
        for i in rng.permutation(offline.FIT):
            if base.paused():
                return False
            ref = mix.read(prepared(seed,i))["file"]
            path = Path(ref["path"])
            offline.checked(path,ref["sha256"])
            with np.load(path,allow_pickle=False) as data:
                z,count,ctx,y,w = [torch.from_numpy(data[k]) for k in ("scores","history","context",role,"mass")]
            ce = torch.nn.functional.cross_entropy(head(z,count,ctx),y.long(),reduction="none")
            loss = (ce*w).sum()/w.sum() + .002*head.coef.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
            if not torch.isfinite(norm): raise ValueError("Nonfinite menu gradient")
            opt.step()
            nll += float((ce.detach()*w).sum())
            weight += float(w.sum())
        p=RUN/str(seed)/role/f"epoch-{epoch:02}.pt"
        store.durable(p,lambda fd:torch.save(dict(model=head.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
            seed=seed,role=role,design=r.train.sha(OUT/"protocol.json")),fd))
        store.freeze(checkpoint(seed,role,epoch),dict(weight=dict(path=str(p),sha256=r.train.sha(p)),nll=nll/weight))
    return True


def train():
    _,cat,_,_=order.study.inputs()
    coverage={}
    for seed in SEEDS:
        if not prepare(cat,seed): return
        receipts=[mix.read(prepared(seed,i)) for i in offline.FIT]
        coverage[str(seed)]={k:sum(z[k] for z in receipts) for k in ("openings","draws","changed","changed_openings")}
    ok=all(z["changed_openings"]>=128 for z in coverage.values())
    store.freeze(OUT/"coverage.json",dict(by_seed=coverage,qualifies=ok))
    if not ok: return
    for seed in SEEDS:
        for role in ROLES:
            if not fit(seed,role): return
    store.freeze(OUT/"locked.json",{f"{s}/{role}":mix.read(checkpoint(s,role,EPOCHS))["weight"]
                                    for s in SEEDS for role in ROLES})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","train"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    fixture()
    register()
    if mode=="train":
        with mix.research.run_lock(OUT):
            train()
