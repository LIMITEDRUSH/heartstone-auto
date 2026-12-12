"""Check delayed targets against original observations and test the two distinct scoring contracts."""
from pathlib import Path

from learn_purchase_horizon37 import PurchaseModel, torch
from prepare_purchase_horizon37 import DATA, L, OUT, SEEDS, catalog, digest, extract, frozen, np, read


def check():
    lock,base=read(DATA/"data-lock.json"),catalog()
    receipts={}
    for seed in SEEDS:
        data,counts=extract(seed,1,lock,base)
        source=read(DATA/str(seed)/"data-001.json")
        lookup={root:h for h,root in enumerate(source["ids"])}
        with np.load(source["files"]["actor"]["path"],allow_pickle=False) as raw:
            lanes,at,f,ids,acts=(raw[k] for k in ("lane","at","f","ids","action"))
        for j,(root,step) in enumerate(zip(data["root"],data["at"],strict=True)):
            h=lookup[int(root)]
            where=np.flatnonzero((lanes==h)&(at==step))
            assert len(where)==1
            i=int(where[0])
            p=int(acts[i])-L.A_BUY
            assert np.array_equal(data["item"][j],f[i,slice(*L.F["shop"])].reshape(-1,L.ITEM_F)[p])
            assert data["card"][j]==ids[i,L.C["shop"][0]-L.C["board"][0]+p]
            match=[k for k in np.flatnonzero((lanes==h)&(at>step))
                   if round(20*float(f[k,0]))==int(data["turn"][j])+2 and f[k,L.F["pending"][0]]>0]
            if not match:
                assert data["label"][j]==0
            else:
                seq=match[0]
                buy=base[data["card"][j]]
                total=lambda row,slot: round(float(f[row,L.F["board"][0]+L.MINION_F*slot+1])*10)+round(float(f[row,L.F["board"][0]+L.MINION_F*slot+2])*10)
                has=any(base[ids[seq,x]]==buy for x in range(L.N_BOARD))
                assert data["label"][j]==1+int(has)
                before=sum(total(i,x) for x in range(L.N_BOARD))
                later=sum(total(seq,x) for x in range(L.N_BOARD) if base[ids[seq,x]]!=buy)
                assert np.isclose(np.arcsinh((later-before)/40),data["change"][j],atol=1e-5)
        # Construct all state/card combinations for the first two observed purchases.
        left=torch.tensor([0,0,1,1])
        right=torch.tensor([0,1,0,1])
        d={k:torch.from_numpy(v)[right if k in ("item","card") else left]
           for k,v in data.items() if k in ("item","card","globals","board","hand","board_ids","hand_ids")}
        errors=[]
        for cross in (False,True):
            torch.manual_seed(50773)
            model=PurchaseModel(len(base),cross)
            with torch.no_grad():
                model.head.weight[:,64:].fill_(.25)
                pred=model(d,torch.arange(4))
                err=float((pred[0]-pred[1]-pred[2]+pred[3]).abs().max())
                errors.append(err)
        assert errors[0]<1e-5 and errors[1]>1e-6,errors
        receipts[seed]=dict(checked=len(data["label"]),counts=counts,quadrilateral_error=errors)
    frozen(OUT/"target-fixture.json",dict(code=digest(Path(__file__)),by_seed=receipts,
        scope="One fitting block per seed. Resolve raw native action indices, public item, same-lane T+2 classification "
              "and allied body units independently. Four synthetic state/card crosses check true contextual dependence; "
              "the additive control has zero cross contrast. No held inputs or new games."))


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
