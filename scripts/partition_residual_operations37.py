"""Attribute a learned economic residual before and after its first autonomous paid investment."""
from pathlib import Path
import argparse

import train_economic_residual37 as r

c,mix,np=r.c,r.mix,r.np
OUT=mix.research.OUT/"residual-investment-phases-v1"
KEYS=tuple(719_810_000+i*64 for i in range(8))
ARMS=((False,False),(True,False),(False,True),(True,True))


class Switch:
    def __init__(self,net,count):
        self.economic=net.expert
        self.cache=[]
        self.paid=np.zeros(count,bool)
        self.choices=np.zeros((count,2),int)

    def initial(self,*args):
        raw=self.economic(*args)
        self.cache.append(raw/r.base.TEMPERATURE)
        return raw

    def start(self,before,after):
        self.before,self.after=before,after
        self.paid[:]=False
        self.choices[:]=0
        self.cache.clear()

    def __call__(self,f,ids,full,lanes):
        # The native evaluator pads the last network call only. Remove padding AFTER joining.
        initial=np.concatenate(self.cache)[:len(lanes)]
        self.cache.clear()
        if not np.array_equal(np.isfinite(initial),np.isfinite(full)):
            raise ValueError("Reference and learned heads have different action support")
        stage=self.paid[lanes].copy()
        enabled=np.where(stage,self.after,self.before)
        scores=np.where(enabled[:,None],full,initial)
        self.choices[lanes,stage.astype(int)]+=full.argmax(1)!=initial.argmax(1)
        self.paid[lanes]|=(scores.argmax(1)==3)&(f[:,11]>0)
        return scores


def prefix_pairs(a,b):
    if [v["native_seed"] for v in a]!=[v["native_seed"] for v in b]:
        raise ValueError("Different openings for the post-investment comparison")
    paid=after_changed=no_pay=0
    for x,y in zip(a,b,strict=True):
        def first(row):
            return next((v for v in row["upgrades"] if v["price"]>0),None)
        p=first(x)
        if p!=first(y):
            raise ValueError("Post-payment switch changed the first investment")
        if p is None:
            no_pay+=1
            if any(x[k]!=y[k] for k in ("actions","placement","sources")):
                raise ValueError("Changed a game with no paid investment")
        else:
            j=p["decision"]+1
            if x["actions"][:j]!=y["actions"][:j]:
                raise ValueError("Changed actions before payment")
            paid+=1
            after_changed+=x["actions"][j:]!=y["actions"][j:]
    return dict(paid=paid,unchanged_unpaid=no_pay,changed_suffix=after_changed)


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0];head=mix.read(r.base.donor.HEAD)
        weights={s:mix.read(r.OUT/f"weight-{s}-400000.json") for s in parents}
        r.store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),weights=weights,
            original=r.train.sha(r.OUT/"protocol.json"),closed_development=r.train.sha(r.OUT/"retired.json"),keys=KEYS,
            version=engine.build_info()["source_hash"],training_bank=ref["replay_banks"]["warmstart"],head=head,
            motivation="At the locked 400k checkpoint the residual PPO increment was +.250 places for 29003 and -.026 for 19001 on exposed ordinary training-bank starts. This failed the original two-seed 40-source entry gate, which remains closed. Is there reproducible evidence for a phase-specific learned operating benefit?",
            intervention="256 new ordinary training-library openings, same source draws and native opening in all eight arms. For each training seed independently cross original economic vs fully trained residual BEFORE and including first voluntary positive-cost upgrade, and original economic vs trained afterward. On every actual public decision all legal actions are available. Free upgrades never start the post-payment phase. In the no-paid subset paired post arms must remain identical. Reproduce both exact endpoints on 32 known openings before new arms. No new training, no use of 40 or 39.",
            analysis="Report four absolute means and event rates by seed. For each fixed pre policy, actual incremental post effect is pre-matched base-post rank minus learned-post rank, keeping no-pay as zero. Also compare pre changes and interaction. Primary mean of the two post contrasts, paired by native opening with two training seeds reported separately and pooled equally. Do not search over subsets of paid games, or retry the earlier screen. Consider post-only training only if each seed has positive marginal post effect, pooled point >=.10 and its fixed-library 95% lower bound >0, with actual suffix rewrites in both pre arms."))
        if register:
            return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.23)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        estimates={};marginal={};prefixes={};absolute={}
        for s in parents:
            weight=weights[s]
            r.train.old.expect_sha(Path(weight["path"]),weight["sha256"])
            net=r.build(catalog,raw,s,fixed,weight["path"]).eval()
            switch=Switch(net,32);net.expert=switch.initial
            fixture=OUT/f"parity-{s}.json"
            if not fixture.exists():
                key=mix.DEV_BLOCKS[0];receipt=[]
                for enabled,folder in ((False,r.opening.OUT/"dev"/f"24-{s}"),(True,r.OUT/"dev"/f"400000-{s}")):
                    switch.start(enabled,enabled)
                    *_,rows=mix.games.rollout(engine,field[0],net,key,32,switch,trace=True,source_order=field[1])
                    old=c.read_gz(folder/f"{key}.json.gz")
                    if any(any(x[k]!=y[k] for k in ("actions","placement","native_seed","upgrades"))
                           for x,y in zip(rows,old,strict=True)):
                        raise ValueError("Switch endpoints do not match the original native action tapes and ranks")
                    receipt.append(sum(len(v["actions"]) for v in rows))
                r.store.freeze(fixture,dict(games_per_endpoint=32,base_and_learned_decisions=receipt))
            runs={}
            for pre,post in ARMS:
                label=f"{int(pre)}{int(post)}"
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    path=OUT/str(s)/label/f"{key}.json.gz"
                    if not path.exists():
                        switch.start(pre,post)
                        *_,rows=mix.games.rollout(engine,field[0],net,key,32,switch,trace=True,source_order=field[1])
                        for row,counts in zip(rows,switch.choices,strict=True):
                            row["base_vs_residual_disagreements_before_after"]=counts.tolist()
                        c.gzip_write(path,rows)
                    runs.setdefault(label,[]).append(c.read_gz(path))
            absolute[s]={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
            def diff(a,b):
                return r.compare.compare(runs[a],runs[b],False)
            post0,post1=diff("01","00"),diff("11","10")
            contrasts=dict(post_under_base_pre=post0,post_under_learned_pre=post1,
                pre_under_base_post=diff("10","00"),pre_under_learned_post=diff("11","01"),
                combined=diff("11","00"),interaction=post1-post0,marginal_post=(post0+post1)/2)
            estimates[s]={k:r.compare.interval(v) for k,v in contrasts.items()}
            marginal[s]=contrasts["marginal_post"]
            prefixes[s]={k:prefix_pairs(sum(runs[k+"0"],[]),sum(runs[k+"1"],[])) for k in ("0","1")}
        pooled=r.compare.interval(np.mean(list(marginal.values()),axis=0))
        go=all(x[:,0].mean()>0 for x in marginal.values()) and all(
            row["changed_suffix"]>0 for v in prefixes.values() for row in v.values()) and pooled["estimate"][0]>=.10 and pooled["interval"][0][0]>0
        r.store.freeze(OUT/"results.json",dict(absolute=absolute,paired=estimates,pooled_marginal_post=pooled,
            prefix_checks=prefixes,new_normal_terminal_games=len(KEYS)*32*8,eligible_for_post_only_training=bool(go),
            columns=["rank_gain","first_delta","top4_delta","eighth_delta"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
