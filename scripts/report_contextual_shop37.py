"""Measure the direct learned change to conditional purchase ranking on real archived shop menus."""
from collections import Counter, defaultdict
from pathlib import Path

import measure_contextual_shop37 as support
import train_contextual_shop37 as study


torch,np,core,r,store=study.torch,study.np,study.compact,study.r,study.store
L=core.L


def measure(cat,s):
    actor,_=study.load(cat,s,study.END);actor.eval()
    counts=Counter();origins=set();changed=set();votes=defaultdict(dict);static=defaultdict(dict)
    spreads=[];branch=actor.entity["buy"];record=[]
    def observe(module,args,out):
        record.append((out-module.original(args[0])).mean(-1).numpy())
    handle=branch.register_forward_hook(observe)
    for block in support.BLOCKS:
        meta=core.mix.read(support.DATA/str(s)/f"block-{block:03d}.json")
        path=Path(meta["arrays"]);r.train.old.expect_sha(path,meta["sha256"])
        with np.load(path) as z:
            teacher=z["reference"];sides=z["side"]
            choose=np.flatnonzero((sides==0)&(np.isfinite(teacher[:,8:16]).sum(1)>=2))
            f,ids,ref,tags=[z[k][choose] for k in ("f","ids","reference","tag")]
        m=np.isfinite(ref)
        # Hero scores and family-size offsets are common to all legal purchases.
        with torch.inference_mode():
            for part in np.array_split(np.arange(len(f)),max(1,int(np.ceil(len(f)/128)))):
                record.clear()
                score=actor(*(torch.from_numpy(v[part]) for v in (f,ids,m)))[:,8:16].numpy()
                delta,=record
                without=score-delta
                for t,j in enumerate(part):
                    root=(block,int(tags[j,0]));origins.add(root);counts["all_multi_buy_menus"]+=1
                    legal=np.flatnonzero(m[j,8:16]);a,b=[legal[np.argsort(-v[t,legal],kind="stable")[:2]]
                                                       for v in (score,without)]
                    spreads.append(float(np.ptp(delta[t,legal])))
                    if score[t,a[0]]-score[t,a[1]]>1e-4 and without[t,b[0]]-without[t,b[1]]>1e-4:
                        counts["both_unique_top"]+=1
                        if a[0]!=b[0]:
                            counts["direct_top_changes"]+=1;changed.add(root)
                    probs=np.exp(ref[j].astype(float)-ref[j].max())
                    if probs[8:16].sum()<.2*probs.sum():continue
                    top=legal[np.argsort(-ref[j,8:16][legal],kind="stable")[:2]]
                    if ref[j,8+top[0]]-ref[j,8+top[1]]<np.log(1.5):continue
                    cards=ids[j,17:25];items=f[j,slice(*L.F["shop"])].reshape(8,L.ITEM_F)
                    if cards[top[0]]==cards[top[1]]:continue
                    low,high=sorted(top,key=lambda v:(int(cards[v]),items[v].tobytes()))
                    key=(int(cards[low]),items[low].tobytes(),int(cards[high]),items[high].tobytes(),int(low),int(high))
                    for v,dest in ((score,votes),(without,static)):
                        margin=float(v[t,low]-v[t,high])
                        if abs(margin)>1e-4:dest[key].setdefault(root,margin>0)
    handle.remove()
    with_result=support.summarize(votes);off_result=support.summarize(static)
    if off_result["reversed_pairs"]:raise ValueError("Additive frozen head reverses exact, nontied local pair")
    return dict(counts=dict(counts),origins=len(origins),origins_direct_top_change=len(changed),
                interaction_logit_span_median_p90_max=np.quantile(spreads,[.5,.9,1.]).tolist(),
                contextual_exact_item_slot_pairs=with_result,disabled_exact_item_slot_pairs=off_result)


def main():
    protocol=study.OUT/"ranking-protocol.json"
    store.freeze(protocol,dict(driver=r.train.sha(Path(__file__)),prior=r.train.sha(study.OUT/"support-protocol.json"),
        specification="At fixed context update 192, use sibling zero of the same 12 fitting blocks. Compare legal buy ranks with the fitted multiplicative term vs the very same weights with only that term subtracted. Family-wide hero/slot-count offsets cancel; do not estimate the entire action choice. Require >1e-4 top margin in both for a decisive top change. Also count actual opposing >1e-4 candidate margins at unchanged cards, full visible features and slots following prior economic top-two menu rules. Descriptive only, no new games or checkpoint selection."))
    if not (study.OUT/"dev/results.json").exists():return
    torch.set_num_threads(1)
    _,_,cat,_,_=r.train.field.inputs()
    store.freeze(study.OUT/"ranking.json",dict(endpoint=r.train.sha(study.OUT/"locked.json"),
                 seeds={s:measure(cat,s) for s in study.SEEDS}))


if __name__=="__main__":main()
