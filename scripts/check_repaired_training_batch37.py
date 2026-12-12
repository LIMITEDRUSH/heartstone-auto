"""Complete the previously stuck, unmodified training batch on the corrected native binary."""
from pathlib import Path

import continue_reflector_rules37 as study


def main():
    base,c,r,mix,store=study.base,study.c,study.r,study.mix,study.store
    out=study.control.OUT/"recovery-0579"
    if (out/"completed-batch-new-native.json").exists():return
    study.torch.set_num_threads(1)
    with mix.research.run_lock(out),base.p.replay.recover.deferred_opponent_discover():
        field,catalog,_,_=study.inputs()
        seed,update=19001,579
        key=base.KEYS[seed]+128*update
        old,_=study.control.restore(catalog,seed,update-1)
        blocked=mix.read(out/"blocked.json")
        assert study.control.state_at(seed,update-1)==blocked["checkpoints"][str(seed)]
        rows,cost,data=base.play(study.engine,field,old,key,32,True,seed)
        assert len(rows)==len(set(g["native_seed"] for g in rows))==32
        assert rows[3]["native_seed"]==14007272080183665583
        assert all(g["placement"] in range(1,9) and g["sources"] for g in rows)
        assert len(data["rank"])==len(data["action"])
        tape=c.gzip_write(out/"complete-batch-new-native.json.gz",rows)
        store.freeze(out/"completed-batch-new-native.json",dict(native=study.repair.NEW,s=seed,update=update,
            original_checkpoint=blocked["checkpoints"][str(seed)],collector=r.train.sha(Path(base.__file__)),
            forensic_lane=3,actions=len(rows[3]["actions"]),rank=rows[3]["placement"],cost=cost,
            decisions=len(data["rank"]),verified_terminals=len(rows),tape=tape,key=key,optimizer_steps=0,
            scope="Replay of blocked original update 579 from the old 578 collector state, on the corrected native build. Engineering only. No training credit or testing weight attributed to this run."))


if __name__=="__main__":main()
