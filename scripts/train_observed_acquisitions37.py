"""Learn a legal shop-target adjustment from recorded transaction associations and native return."""
from pathlib import Path
import argparse
import fit_observed_acquisitions37 as prior
import train_hand_cycle37 as controls

r,mix,c,np=prior.r,prior.mix,prior.c,prior.np
L=r.base.donor.war.L
OUT=prior.OUT/"native"
KEYS={19001:603_270_000,29003:606_270_000}
PAIR={19001:410311,29003:410323}
DOSES=(0.,.5,1.5)
NORMAL=tuple(609_270_000+i*64 for i in range(6))


class Affinity:
    def __init__(self,catalog,features,weights):
        n=max(catalog.cards)+1;dim=len(features.races)+len(prior.TERMS)
        self.tag=np.zeros((n,dim),np.float32)
        self.races=np.zeros((n,len(features.races)),bool)
        self.normal=np.zeros(n,int)
        for i,card in catalog.cards.items():
            k=features.normal[card["id"]]
            self.tag[i]=features.tags[k]
            self.races[i]=[q in features.tribe[k] for q in features.races]
            self.normal[i]=catalog.by_id[k]["cid"]+1
        w=np.array(weights)
        self.simple=w[:2]
        self.linear=self.tag@w[2:].reshape(dim,dim) if len(w)>2 else np.zeros_like(self.tag)
        if self.normal[0] or self.tag[0].any():
            raise ValueError("Padding must have no semantic identity")

    def scores(self,board,shop):
        n=(board>0).sum(1).clip(min=1)
        # Count allies sharing at least one tribe; dual tribes must count once.
        match=(self.races[board][:,:,None,:]&self.races[shop][:,None,:,:]).any(3)
        overlap=match.sum(1)/n[:,None]
        duplicate=((self.normal[board][:,:,None]==self.normal[shop][:,None,:])&(board[:,:,None]>0)).any(1)
        mean=self.tag[board].sum(1)/n[:,None]
        return self.simple[0]*overlap+self.simple[1]*duplicate+np.einsum("bck,bk->bc",self.linear[shop],mean)


class Policy:
    def __init__(self,economic,affinity,dose,count):
        self.economic=economic;self.affinity=affinity;self.dose=dose
        self.support=np.zeros(count,int);self.changed=np.zeros(count,int)

    def __call__(self,f,cards,raw,lanes):
        scores=self.economic(f,cards,raw,lanes)
        root=scores.argmax(1)
        turn=np.rint(20*f[:,0]).astype(int)
        use=np.flatnonzero((root>=L.A_BUY)&(root<L.A_SELL)&np.isin(turn,list(prior.TURNS))&(f[:,L.F["pending"][0]]>0))
        if not len(use):
            return scores
        zone=f[use,slice(*L.F["shop"])].reshape(len(use),L.N_SHOP,L.ITEM_F)
        legal=(zone[:,:,1]>0)&np.isfinite(scores[use,L.A_BUY:L.A_SELL])
        b=cards[use,slice(*L.C["board"])]
        shop=cards[use,slice(*L.C["shop"])]
        # A transaction is reranked only among distinct buyable minion identities.
        orig=root[use]-L.A_BUY
        distinct=(self.affinity.normal[shop]!=self.affinity.normal[shop[np.arange(len(use)),orig]][:,None])&legal
        on=legal[np.arange(len(use)),orig]&distinct.any(1)&(b>0).any(1)
        if not on.any():
            return scores
        idx=use[on];self.support[lanes[idx]]+=1
        q=self.affinity.scores(b[on],shop[on])
        target=np.where(legal[on],scores[idx,L.A_BUY:L.A_SELL]+self.dose*q,-np.inf).argmax(1)+L.A_BUY
        change=target!=root[idx]
        self.changed[lanes[idx[change]]]+=1
        scores[idx[change],target[change]]=scores[idx[change],root[idx[change]]]+1
        return scores


def matches(engine,field,net,policy,key,n,path):
    if not path.exists():
        *_,rows=mix.games.rollout(engine,field[0],net,key,n,policy,trace=True,source_order=field[1])
        if policy is not None:
            for row,s,changed in zip(rows,policy.support,policy.changed,strict=True):
                row.update(eligible_buys=int(s),changed_buys=int(changed))
        c.gzip_write(path,rows)
    return c.read_gz(path)


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw)
        source=mix.read(prior.OUT/"results.json")
        if not source["eligible_for_native"]:
            raise ValueError("No reproducible added information in the observed transactions")
        head=mix.read(r.base.donor.HEAD)
        r.store.freeze(OUT/"protocol.json",dict(implementation=r.train.sha(Path(__file__)),association=r.train.sha(prior.OUT/"results.json"),
            offline_fit=r.train.sha(Path(prior.__file__)),head=head,bank=ref["replay_banks"]["warmstart"],fields=groups,
            initialization=r.train.sha(r.OUT/"protocol.json"),opening_keys=KEYS,pairing_by_seed=PAIR,normal_keys=NORMAL,doses=DOSES,
            motivation="Repeated end-board motifs and one-off shop swaps did not yield replicable gains. Here transactions themselves identify acquired minions by an exact receipt and pre-action entity match; other buys from separate human games supply comparison contexts, never unavailable native-action labels. Does the resulting trigger-specific association add actual cumulative rank beyond the same data's tribe/duplicate fit, when making repeated purchases in natural native play?",
            deployment="Only rerank an already chosen ordinary buy-minion operation if at least two distinct minions are natively legal and the own board is nonempty; only turns 2,3,4,5,7,8,10. All costs, other action families and entity legality stay with the economic model. At a qualifying step compare original buy logits plus fitted association times the locked native dose. No hidden state, inference-time search, historical entity ID or declared human optimality.",
            fit="Per seed use eight 32-hall train blocks and four 32-hall held blocks, new openings. Five policies share each opening and opponent sampler: original, simple at .5/1.5 and full at .5/1.5. For each head choose dose maximizing fit mean -rank+2.1*first, ties select least departure. Retain the fixed dose only with positive raw mean rank gain vs zero and an actual buy rewrite in the four held blocks; else fallback zero. Rotate whole/isolated train-source groups. Report all denominators and record full tapes.",
            screen="If either method retains a nonzero dose for both seeds, evaluate both methods, both economic starts and both original parents on 192 new training-library openings. Only true full association with actual rewrites, positive vs own economic, simple and original parent in both, mean parent gain >=.10, pays naturally, enters 40-source development. No tuning on normal outcomes."))
        if mode=="register":
            return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.19)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda")
        fe=prior.CardFeatures(catalog);experts=controls.experts(catalog,raw)
        models={}
        for s in KEYS:
            values=source["by_pairing"][str(PAIR[s])]["metrics"]
            for k in ("tribe_duplicate","full"):
                coeff=values[k]["weights"];model=Affinity(catalog,fe,coeff);models[s,k]=model
                ids=np.array(list(catalog.cards)[:19])
                for j in range(8):
                    b=ids[j:j+7];t=ids[j+8:j+11]
                    board=[fe.normal[catalog.cards[i]["id"]] for i in b]
                    expected=[fe.features(board,fe.normal[catalog.cards[i]["id"]])[:len(coeff)]@coeff for i in t]
                    if not np.allclose(model.scores(b[None,:],t[None,:])[0],expected,atol=1e-5):
                        raise ValueError("Native card index projection does not reproduce transaction fit")
        if not (OUT/"parity.json").exists():
            checks={}
            for s in KEYS:
                key=mix.DEV_BLOCKS[0];policy=Policy(experts[s],models[s,"full"],0.,32)
                rr=matches(engine,fields[0],net,policy,key,32,OUT/"parity"/f"{s}.json.gz")
                old=c.read_gz(r.opening.OUT/"dev"/f"24-{s}"/f"{key}.json.gz")
                if any((a["actions"],a["placement"],a["native_seed"])!=(b["actions"],b["placement"],b["native_seed"])
                       for a,b in zip(rr,old,strict=True)) or not sum(a["eligible_buys"] for a in rr):
                    raise ValueError("Missing real exposure or zero-dose action parity")
                checks[s]=dict(complete_games=len(rr),eligible_buys=sum(a["eligible_buys"] for a in rr))
            r.store.freeze(OUT/"parity.json",checks)
        arms=[("full",0.)]+[(k,d) for k in ("tribe_duplicate","full") for d in DOSES[1:]]
        for i in range(12):
            for s in KEYS:
                field=fields[0 if i%2==0 else 1+(i//2)%6]
                key=KEYS[s]+i*64
                for k,d in arms:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    matches(engine,field,net,Policy(experts[s],models[s,k],d,32),key,32,OUT/str(s)/f"{k}-{d}"/f"{i:02d}.json.gz")
        chosen={};summaries={}
        for s in KEYS:
            def read(k,d):
                return [c.read_gz(OUT/str(s)/f"{k}-{d}"/f"{i:02d}.json.gz") for i in range(12)]
            initial=read("full",0.)
            for k in ("tribe_duplicate","full"):
                scores=[]
                for d in DOSES:
                    rr=initial if d==0 else read(k,d)
                    gain=r.compare.compare(rr[8:],initial[8:],False)
                    ranks=np.array([x["placement"] for x in sum(rr[:8],[])])
                    scores.append(dict(dose=d,fit_utility=float((-ranks+2.1*(ranks==1)).mean()),
                        held_rank=r.compare.interval(gain),held_changed=sum(x["changed_buys"] for x in sum(rr[8:],[]))))
                best=max(scores,key=lambda x:x["fit_utility"])
                chosen[s,k]=best["dose"] if best["held_rank"]["estimate"][0]>0 and best["held_changed"] else 0.
                summaries[f"{s}-{k}"]=dict(chosen=chosen[s,k],doses=scores)
        r.store.freeze(OUT/"fitted.json",summaries)
        if not any(all(chosen[s,k] for s in KEYS) for k in ("tribe_duplicate","full")):
            r.store.freeze(OUT/"results.json",dict(eligible_for_40=False,normal_started=False,reason="No two-seed retained training dose"))
            return
        runs={};absolute={};paired={}
        for s in KEYS:
            for k in ("parent","economic","tribe_duplicate","full"):
                model=net
                if k=="parent":
                    p,h=parents[s];r.train.old.expect_sha(Path(p),h);model=c.load_policy(p,"cuda")
                rows=[]
                for key in NORMAL:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    pol=None if k=="parent" else Policy(experts[s],models[s,k if k!="economic" else "full"],chosen.get((s,k),0.),32)
                    rows.append(matches(engine,fields[0],model,pol,key,32,OUT/"normal"/f"{s}-{k}"/f"{key}.json.gz"))
                runs[s,k]=rows;absolute[f"{s}-{k}"]=mix.dev.score(sum(rows,[]))
        for s in KEYS:
            paired[s]={f"{ss}-{k}":r.compare.interval(r.compare.compare(runs[s,"full"],runs[ss,k],False))
                       for ss,k in [*((j,"parent") for j in KEYS),(s,"economic"),(s,"tribe_duplicate")]}
        go=all(chosen[s,"full"] and absolute[f"{s}-full"]["paid_games"] and sum(v["changed_buys"] for v in sum(runs[s,"full"],[])) and
               min(paired[s][f"{s}-{k}"]["estimate"][0] for k in ("parent","economic","tribe_duplicate"))>0 for s in KEYS)
        go=go and np.mean([paired[s][f"{s}-parent"]["estimate"][0] for s in KEYS])>=.10
        r.store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,eligible_for_40=bool(go),normal_started=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["register","train"])
    main(parser.parse_args().mode)
