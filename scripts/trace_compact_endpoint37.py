"""Apply the existing payment and entity-follow-up definitions to the closed 384-update pair."""
from pathlib import Path

import trace_compact_deployments37 as follow


prior, base, c, mix, r, store = follow.prior, follow.core, follow.c, follow.mix, follow.r, follow.store
OUT = base.OUT / "online" / "endpoint-entities"
I = 384


def main():
    screen=base.OUT/"online/closed.json"
    gate=mix.read(screen)
    if gate["i"]!=I:raise ValueError("Unexpected selected endpoint")
    paths={(s,key):base.OUT/f"dev-{I:03}"/str(s)/f"{key}.json.gz" for s in base.KEYS for key in mix.DEV_BLOCKS}
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),lock=r.train.sha(screen),
        payments=r.train.sha(Path(prior.__file__)),followup=r.train.sha(Path(follow.__file__)),
        tapes={f"{s}/{key}":r.train.sha(p) for (s,key),p in paths.items()},
        design="Closed endpoints only. Use all 192 already observed ordinary development trajectories per seed. "
               "Apply exactly the previous two independent functions and entity-matching contracts. "
               "No new openings, filters, outcomes, reward, deployment rule or checkpoint selection."))
    base.torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover():
        eng, bank, cat, _, _=r.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        seeds={}
        for s in base.KEYS:
            model,_=base.restore(cat,s,I)
            pays=[];units=[]
            for key in mix.DEV_BLOCKS:
                if base.paused():return
                archive=c.read_gz(paths[s,key])
                acquisitions=OUT/str(s)/"payments"/f"{key}.json.gz"
                if not acquisitions.exists():
                    c.gzip_write(acquisitions,prior.replay(eng,field,cat,model,key,archive))
                traces=c.read_gz(acquisitions)["rows"]
                end=OUT/str(s)/"deployments"/f"{key}.json.gz"
                if not end.exists():c.gzip_write(end,follow.replay(eng,field,key,archive,traces))
                pays.extend(traces);units.extend(c.read_gz(end)["rows"])
            if len(pays)!=192 or len({x["native_seed"] for x in pays})!=192:
                raise ValueError("Missing original development starts")
            seeds[s]=dict(payments=prior.describe(pays),deployments=follow.describe(units))
        store.freeze(OUT/"results.json",dict(seeds=seeds,new_openings=0))


if __name__=="__main__":main()
