"""Learn which frozen entity-selection policy to use after a naturally chosen paid investment."""
import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import collect_midgame_stopping37 as mid

exam, fit, order, base, mix, c, r, store = mid.exam, mid.fit, mid.order, mid.base, mid.mix, mid.c, mid.r, mid.store
L, torch, np = mid.L, mid.torch, mid.np
OUT = fit.OUT.parent / "postpaid-target-policy-v1"
RUN = fit.RUN.parent / OUT.name
BASE, DONORS = "natural", ("19001", "29003")
ROLES = (BASE, *DONORS)
FAMILIES = {name:(a,b) for name,a,b in (("buy",L.A_BUY,L.A_SELL),("sell",L.A_SELL,L.A_ACTIVATE),
    ("choice",L.A_CHOOSE,L.A_PLAY),("play",L.A_PLAY,L.A_MAGNETIZE),("magnetize",L.A_MAGNETIZE,L.A_MOVE))}
BLOCKS = range(1,97)


def wallet_context(f, mask):
    board=f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
    hand=f[slice(*L.F["hand"])].reshape(-1,L.ITEM_F)
    shop=f[slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
    body=board[:,0]*(board[:,1]+board[:,2])
    shop_body=(shop[:,0]*shop[:,1]*(shop[:,10]+shop[:,11])).sum()
    return [1.,float(2*f[0]),float(f[10]),float(f[11]),float(f[7]-f[11]),
            float(board[:,0].sum()/7),float(hand[:,0].sum()/10),float(shop[:,0].sum()/8),
            float(np.arcsinh(body.sum())),float(np.arcsinh(body.max())),float(np.arcsinh(shop_body)),
            float(f[5]),float(f[6]),float(mask[L.A_BUY:L.A_SELL].sum()/8)]


class Conditional(exam.MenuPolicy):
    def __init__(self, clone, head, donors, choose, reference):
        super().__init__(clone,head)
        self.donors = donors
        self.choose = choose
        self.reference = reference
        self.at = np.zeros(32,np.int32)
        self.event = [None]*32
        self.route = [BASE]*32
        self.edits = [[] for _ in range(32)]
        self.menus_logged = [{} for _ in range(32)]
        self.aligned = np.zeros(32,np.int32)
        self.donor_rows = Counter()

    def bind(self, orig, env, seats, live):
        obs,self.own,moves = super().bind(orig,env,seats,live)
        return obs,self.own,moves

    def advance(self, orig, env, live, moves, obs):
        for slot in self.own:
            h=slot//8
            if self.event[h] is None and moves[slot]==L.A_UPGRADE and obs["features"][slot,11]>0:
                mask=obs["action_mask"][slot]
                if mask.sum()>1:
                    f=obs["features"][slot]
                    x=wallet_context(f,mask)
                    self.event[h]=dict(at=int(self.at[h]),turn=round(20*float(f[0])),price=round(10*float(f[11])),x=x)
                    self.route[h]=self.choose(x)
        self.at[self.own//8]+=1
        return super().advance(orig,env,live,moves,obs)

    def forward(self,f,ids,mask,hero):
        z=super().forward(f,ids,mask,hero)
        result=z.clone()
        local=z.log_softmax(1).argmax(1).tolist()
        proposals={}
        for j,slot in enumerate(self.slots):
            h=slot//8
            at=int(self.at[h])
            a=local[j]
            if not self.edits[h]:
                sig=fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
                if self.reference is None:
                    self.menus_logged[h][at]=(sig,a)
                else:
                    old,b=self.reference[h][at]
                    if old!=sig or not mask[j,b] or float(z[j,a]-z[j,b])>.0001:
                        raise ValueError("Unmatched pre-intervention public menu or score")
                    self.aligned[h]+=a!=b
                    a=b
            if a!=local[j]:
                result[j,a]=result[j].max()+5
            if self.route[h]==BASE or self.previous[j]:
                continue
            family=next((k for k,(lo,hi) in FAMILIES.items() if lo<=a<hi),None)
            if family is None:
                continue
            lo,hi=FAMILIES[family]
            if int(mask[j,lo:hi].sum())>1:
                proposals.setdefault(self.route[h],[]).append((j,h,at,a,family))
        for donor,items in proposals.items():
            idx=[item[0] for item in items]
            scores=self.donors[donor](*(v[idx] for v in (f,ids,mask,hero)))
            self.donor_rows[donor]+=len(items)
            for target,(_,h,at,a,family) in enumerate(items):
                j=idx[target]
                lo,hi=FAMILIES[family]
                conditional=scores[target,lo:hi].masked_fill(~mask[j,lo:hi],-torch.inf)
                best=lo+int(conditional.argmax())
                if float(scores[target,best]-scores[target,a])>1e-6:
                    result[j,best]=result[j].max()+5
                    self.edits[h].append(dict(at=at,family=family,base=a,executed=best))
        return result


def play(field,cat,actors,donors,s,key,choose,reference=None):
    ctl=Conditional(*actors,donors,choose,reference)
    with exam.assess.pay.track_deployments(cat) as units,exam.assess.assess.count_native_caps() as caps:
        with patch.object(c,"observation",partial(ctl.bind,c.observation)),patch.object(c,"step",partial(ctl.advance,c.step)):
            rows,cost,_=base.play(order.study.engine,field,ctl,key,32,False,s)
    for h,g in enumerate(rows):
        if len(g["actions"])!=ctl.at[h]: raise ValueError("Incorrect native cursor")
        if ctl.event[h] and not any(v["decision"]==ctl.event[h]["at"] and v["price"]==ctl.event[h]["price"] for v in g["upgrades"]):
            raise ValueError("Nominated fee was not submitted")
        g.update(acquisitions=list(units[h].values()),cap_closes=caps[h],first_fee=ctl.event[h],
                 route=ctl.route[h],edits=ctl.edits[h],numerical_alignments=int(ctl.aligned[h]))
    cost["donor_inference_rows"]=dict(ctl.donor_rows)
    return rows,cost,ctl.menus_logged


def check(a,b):
    if a["native_seed"]!=b["native_seed"] or a["first_fee"]!=b["first_fee"]: return False
    if not b["edits"]: return a["actions"]==b["actions"] and a["placement"]==b["placement"]
    first=b["edits"][0]
    at=first["at"]
    return (a["first_fee"] is not None and at>a["first_fee"]["at"] and a["actions"][:at]==b["actions"][:at]
            and a["actions"][at]==first["base"] and b["actions"][at]==first["executed"])


def collect_block(field,cat,actors,donors,s,key):
    rows,cost,menus=play(field,cat,actors,donors,s,key,lambda x:BASE)
    for i,g in enumerate(rows):
        if any(g["actions"][at]!=a for at,(_,a) in menus[i].items()):
            raise ValueError("Reference ledger does not match submitted natural action")
    arms={BASE:rows}
    costs={BASE:cost}
    for role in DONORS:
        if base.paused(): return None
        arm,used,_=play(field,cat,actors,donors,s,key,lambda x:role,menus)
        base.source_parity({BASE:[rows],role:[arm]})
        if not all(check(a,b) for a,b in zip(rows,arm,strict=True)):
            raise ValueError("First fee, genuine edit or unchanged terminal did not match")
        arms[role]=arm
        costs[role]=used
    return dict(arms=arms,costs=costs)


def register():
    donors=mix.read(order.study.OUT/"runs/ordinary/lock-1536.json")
    store.freeze(OUT/"inputs.json",dict(design=r.train.sha(OUT/"protocol.json"),collector=r.train.sha(Path(__file__)),
        fitter=r.train.sha(Path(__file__).with_name("fit_postpaid_targets37.py")),donors=donors,
        library=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),menu=mix.read(fit.OUT/"locked.json"),
        transfer=r.train.sha(fit.OUT/"transfer/validation/results.json"),native=order.study.repair.NEW))


def run(mode):
    register()
    field,cat,_,_=order.study.inputs()
    donors={s:order.study.restore(cat,"ordinary",int(s),1536)[0].eval() for s in DONORS}
    actors={s:mid.actors(cat,s) for s in mid.SEEDS}
    if not (OUT/"engineering.json").exists():
        coverage={}
        for s in mid.SEEDS:
            counts=Counter()
            for key in mid.prior.KEYS[:2]:
                if base.paused(): return
                index=OUT/str(s)/f"fixture-{key}.json"
                if not index.exists():
                    panel=collect_block(field,cat,actors[s],donors,s,key)
                    if panel is None: return
                    ref=mix.read(mid.prior.OUT/"exact-inference"/str(s)/"natural"/f"{key}.json")
                    mid.fit.offline.checked(Path(ref["path"]),ref["sha256"])
                    for a,b in zip(c.read_gz(Path(ref["path"]))["rows"],panel["arms"][BASE],strict=True):
                        if any(a[k]!=b[k] for k in ("actions","sources","upgrades","placement","native_seed","acquisitions","cap_closes")):
                            raise ValueError("The unchanged operating policy did not reproduce")
                    dst=RUN/str(s)/f"fixture-{key}.json.gz"
                    sha=c.gzip_write(dst,panel)
                    diff={role:sum(bool(g["edits"]) for g in panel["arms"][role]) for role in DONORS}
                    diff["between"]=sum(a["actions"]!=b["actions"] for a,b in zip(*(panel["arms"][k] for k in DONORS),strict=True))
                    store.freeze(index,dict(path=str(dst),sha256=sha,changes=diff,costs=panel["costs"]))
                counts.update(mix.read(index)["changes"])
            coverage[str(s)]=dict(counts)
        ok=all(min(v[k] for k in DONORS)>=16 and v["between"]>=8 for v in coverage.values())
        store.freeze(OUT/"engineering.json",dict(qualifies=ok,seeds=coverage,ordinary_per_seed=64))
    if mode=="engineering" or not mix.read(OUT/"engineering.json")["qualifies"]: return
    for i in BLOCKS:
        key=1269735037+64*(i-1)
        for s in mid.SEEDS:
            if base.paused(): return
            dst=OUT/str(s)/f"block-{i:03}.json"
            if dst.exists(): continue
            panel=collect_block(field,cat,actors[s],donors,s,key)
            if panel is None: return
            path=RUN/str(s)/f"block-{i:03}.json.gz"
            sha=c.gzip_write(path,panel)
            store.freeze(dst,dict(key=key,seed=s,path=str(path),sha256=sha,costs=panel["costs"]))
            print(i,s,flush=True)
    store.freeze(OUT/"data-lock.json",{f"{s}/{i}":r.train.sha(OUT/str(s)/f"block-{i:03}.json") for s in mid.SEEDS for i in BLOCKS})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("engineering","collect"))
    mode=parser.parse_args().mode
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
        run(mode)
