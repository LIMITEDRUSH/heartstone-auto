"""Measure actual purchase, sale, deployment and raw rank for learned tech trades."""
import argparse
from collections import Counter
from pathlib import Path

import train_native_tech_trades37 as training
import evaluate_operating_donor37 as metrics

mix,c,np,study,L=training.mix,training.c,training.np,training.study,training.capture.L
OUT=training.OUT


def minion(row):
    return dict(atk=round(10*float(row[1])),hp=round(10*float(row[2])),golden=bool(row[5]),
                kw=sum(int(v)<<i for i,v in enumerate(row[8:21])))


class Trade:
    def __init__(self,expert,learner,supported,static,n):
        self.expert,self.learner,self.supported,self.static=expert,learner,supported,static
        self.paid=np.zeros(n,bool)
        self.attempted=np.zeros(n,bool)
        self.pending=[None]*n
        self.events=[[] for _ in range(n)]

    def __call__(self,f,ids,logits,lanes):
        out=self.expert(f,ids,logits,lanes)
        greedy=out.argmax(1)
        for j,lane in enumerate(lanes):
            t=round(20*float(f[j,0]))
            a=int(greedy[j])
            log=self.events[lane]
            ordinary=bool(f[j,L.F["pending"][0]])
            board=ids[j,slice(*L.C["board"])]
            hand=ids[j,slice(*L.C["hand"])]
            size=int(np.count_nonzero(board))
            plan=self.pending[lane]
            if plan is not None:
                self.pending[lane]=None
                role,turn,cid,slot,old=plan
                if t!=turn:
                    log.append([t,"turn_changed"])
                elif role=="observe":
                    log.append([t,"seen_at_slot" if board[slot]==cid else "unconfirmed",slot])
                elif not ordinary or tuple(board[:size])!=old:
                    log.append([t,"prompt_or_board_changed"])
                else:
                    target=np.flatnonzero(hand==cid)
                    if len(target)!=1:
                        log.append([t,"ambiguous_or_missing_hand"])
                    elif role=="sell" and np.isfinite(out[j,L.A_SELL+slot]):
                        a=L.A_SELL+slot
                        log.append([t,"sell",slot,int(board[slot])])
                        self.pending[lane]=("play",t,cid,slot,old[:slot]+old[slot+1:])
                    elif role=="play" and size<L.N_BOARD:
                        play=L.A_PLAY+int(target[0])*L.N_POS+slot
                        if np.isfinite(out[j,play]):
                            a=play
                            log.append([t,"play",int(target[0]),slot])
                            self.pending[lane]=("observe",t,cid,slot,None)
                        else:
                            log.append([t,"unavailable_position"])
                    else:
                        log.append([t,"unavailable_sale_or_play"])
            elif (self.paid[lane] and not self.attempted[lane] and t>=7 and ordinary and a!=L.A_UPGRADE):
                shop=ids[j,slice(*L.C["shop"])]
                candidates=[(i,int(cid)) for i,cid in enumerate(shop) if cid in self.supported
                            and np.isfinite(out[j,L.A_BUY+i])]
                if candidates:
                    self.attempted[lane]=True
                    fb=f[j,slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
                    fs=f[j,slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
                    own=[minion(v) for v in fb[:size]]
                    offers=[dict(slot=i,id=self.supported[cid],minion=minion(fs[i,9:]))
                            for i,cid in candidates if cid not in hand and (board==cid).sum()<2]
                    # Triple or pre-existing same-card hand copies can change the target.
                    legal=np.isfinite(out[j,L.A_SELL:L.A_ACTIVATE])
                    opts=list(training.options(own,offers,legal,t,round(float(f[j,10])*6)))
                    pick=0
                    if opts:
                        if self.static:
                            pick=1+int(np.argmin([own[m["out"]]["atk"]+own[m["out"]]["hp"]
                                if m["out"]>=0 else 0 for m,_,_ in opts]))
                        else:
                            pick=training.select([v for _,_,v in opts],self.learner)
                    if pick:
                        m=opts[pick-1][0];i=m["shop_slot"];cid=int(shop[i])
                        slot=int(m["out"]) if size==L.N_BOARD else size
                        a=L.A_BUY+i
                        self.pending[lane]=("sell" if size==L.N_BOARD else "play",t,cid,slot,tuple(board[:size]))
                        log.append([t,"buy",i,cid,slot])
                    else:
                        log.append([t,"keep" if opts else "ineligible_hand_or_sale"])
            if not np.isfinite(out[j,a]):
                raise ValueError("Proposed tech action outside original legal support")
            if a!=greedy[j]:
                out[j,a]=out[j,greedy[j]]+1
            if a==L.A_UPGRADE and f[j,11]>0:
                self.paid[lane]=True
        return out


def main(register):
    dest=OUT/"transfer"
    dest.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(dest):
        local=mix.read(OUT/"local-results.json")
        if not local["passed_both"]:
            raise ValueError("Both local combat fits must first qualify")
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field,order=mix.fields(bank,raw)[0][0]
        h=mix.read(study.donor.HEAD)
        support=set.intersection(*(set(v["offers"]) for v in local["by_seed"].values()))
        supported={catalog.by_id[name]["cid"]+1:name for name in sorted(support)}
        files={s:OUT/str(s)/"model.json" for s in parents}
        base_files={s:study.opening.OUT/str(s)/"gen-024.json" for s in parents}
        spec=dict(code=study.train.sha(Path(__file__)),learning=study.train.sha(OUT/"learning-protocol.json"),
            local=study.train.sha(OUT/"local-results.json"),bank=ref["replay_banks"]["warmstart"],
            native=engine.build_info()["source_hash"],normal_dev=mix.DEV_BLOCKS,blocks_per_model=6,halls_per_block=32,
            learned={s:study.train.sha(f) for s,f in files.items()},economic={s:study.train.sha(f) for s,f in base_files.items()},
            base_head=h,composition=study.train.sha(study.donor.ANCHOR),
            timing=study.train.sha(study.opening.OUT/"training-source-timing.json"),supported=sorted(support),
            attribution="Once per normal game on first affordable supported ordinary offer at turn >=7 after actual autonomous payment. Protect the economic model's current upgrade. Compare the fitted trade, a static always-take weakest-body control and the original economic model on matched 192 previously used training-bank development starts. Buying, any sale and placement must all be separately legal. Prompts, identity ambiguity or a changed hand/board can end the transaction. Native costs, reward and competition unchanged.",
            decision="For 40-source development require both learned policies to complete actual transactions, show positive rank gain against their own starting economic model and positive gain over own original 6M parent, group-equal gain vs originals >=.10. Report relative to static control. No sealed or automatic promotion.")
        study.store.freeze(dest/"protocol.json",spec)
        if register or (dest/"results.json").exists():
            return
        study.donor.torch.set_num_threads(1);study.donor.torch.cuda.set_per_process_memory_fraction(.22)
        study.train.old.expect_sha(Path(h["path"]),h["sha256"])
        net=c.load_policy(h["path"],"cuda")
        prior=study.donor.war.Composition(catalog,raw);weights=mix.read(study.donor.ANCHOR)["weights"]
        timing=mix.read(study.opening.OUT/"training-source-timing.json")["median_first_observed_turn"]
        result={}
        for s in parents:
            model=mix.read(files[s]);expert=study.stage.economy.Economy(prior,weights,timing,mix.read(base_files[s])["params"])
            rows={}
            for name in ("learned","static"):
                records=[]
                for key in mix.DEV_BLOCKS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    path=dest/f"{s}-{name}"/f"{key}.json.gz"
                    if not path.exists():
                        rule=Trade(expert,model,supported,name=="static",32)
                        _,_,rr=mix.games.rollout(engine,field,net,key,32,rule,trace=True,source_order=order)
                        for i,r in enumerate(rr):
                            if rule.paid[i]!=any(u["price"]>0 for u in r["upgrades"]):
                                raise ValueError("Incorrect post-payment trigger")
                            r["tech_events"]=rule.events[i]
                        c.gzip_write(path,rr)
                    records.extend(c.read_gz(path))
                rows[name]=records
            refs={f"parent-{j}":mix.OUT/"dev"/f"parent-{j}" for j in parents}
            refs.update(economic=study.opening.OUT/"dev"/f"24-{s}",donor=study.donor.INITIAL)
            rows.update({name:sum((c.read_gz(p/f"{k}.json.gz") for k in mix.DEV_BLOCKS),[]) for name,p in refs.items()})
            comp={k:metrics.interval(metrics.compare([rows["learned"]],[r],False)) for k,r in rows.items() if k!="learned"}
            counts={k:dict(Counter(e[1] for r in rows[k] for e in r["tech_events"])) for k in ("learned","static")}
            result[s]=dict(absolute={k:study.donor.dev.score(r) for k,r in rows.items()},comparisons=comp,events=counts)
            print(s,"rank",result[s]["absolute"]["learned"]["rank"],"events",counts["learned"],flush=True)
        gains=[v["comparisons"][f"parent-{s}"]["estimate"][0] for s,v in result.items()]
        gate=all(v["events"]["learned"].get("seen_at_slot",0)>0 and v["comparisons"]["economic"]["estimate"][0]>0
                 for v in result.values()) and min(gains)>0 and np.mean(gains)>=.1
        study.store.freeze(dest/"results.json",dict(by_seed=result,eligible_40=bool(gate),
            columns=["rank_gain","first_delta","top4_delta","eighth_delta"],new_complete_games=768,
            independent_normal_starts=192))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
