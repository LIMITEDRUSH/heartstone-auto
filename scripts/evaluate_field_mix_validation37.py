"""Use the frozen 40-source assessment after the new 192-game screening gate."""
import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_operating_validation37 as val
import train_recruit_field_mix37 as mix


def candidate(kind, level, seed):
    if kind=="anchored-recruit":
        import train_anchored_recruit37 as joint
        stats=mix.read(joint.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        meta=mix.read(joint.OUT/f"weight-{seed}-{level}.json")
        mix.train.old.expect_sha(joint.donor.ANCHOR,meta["required_composition_sha"])
        if meta["temperature"]!=joint.TEMPERATURE:
            raise ValueError("Deployment temperature differs from training")
        _,_,catalog,_,_=mix.train.field.inputs()
        prior=joint.donor.war.Composition(catalog,mix.read(mix.c.direct.pilot.DATA/"banks/train.json"))
        weights=mix.np.asarray(mix.read(joint.donor.ANCHOR)["weights"])
        def score(f,cards,logits,lanes):
            return prior.project(f,cards,logits,mix.np.broadcast_to(weights,(len(f),len(weights))))/joint.TEMPERATURE
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],meta,score,meta["required_composition_sha"]
    if kind=="late-conversion":
        import train_late_conversion37 as late
        stats=mix.read(late.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        spec=mix.read(late.OUT/"protocol.json")
        ck=late.RUN/str(seed)/f"block-{level:03d}.pt"
        rc=mix.c.read_gz(late.OUT/str(seed)/f"block-{level:03d}.json.gz")
        mix.train.old.expect_sha(ck,rc["sha256"])
        mix.train.old.expect_sha(late.donor.ANCHOR,spec["composition"])
        _,_,catalog,_,_=mix.train.field.inputs()
        prior=late.donor.war.Composition(catalog,mix.read(mix.c.direct.pilot.DATA/"banks/train.json"))
        net=late.new_actor(seed)
        net.load_state_dict(late.torch.load(ck,weights_only=True,map_location="cpu")["actor"])
        rule=late.LatePolicy(prior,mix.read(late.donor.ANCHOR)["weights"],net.eval())
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],spec["head"],rule,rc["sha256"]
    if kind=="full-board":
        import train_full_board37 as board
        stats=mix.read(board.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        state=board.OUT/str(seed)/f"gen-{level:03d}.json"
        record=mix.read(state)
        if not stats["learned_candidate"] or not record["accepted"]:
            raise ValueError("A retained common donor cannot count as two trained candidates")
        spec=mix.read(board.OUT/"protocol.json")
        mix.train.old.expect_sha(board.ANCHOR,spec["composition"])
        _,_,catalog,_,_=mix.train.field.inputs()
        prior=board.war.Composition(catalog,mix.read(mix.c.direct.pilot.DATA/"banks/train.json"))
        anchor=mix.read(board.ANCHOR)["weights"]
        controller=None
        def score(f,cards,logits,lanes):
            nonlocal controller
            if controller is None or (len(lanes)==32 and (f[:,0]==0).all()):
                controller=board.policy.TransactionPolicy(prior,anchor,record["params"],32)
            return controller(f,cards,logits,lanes)
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],spec["head"],score,mix.train.sha(state)
    if kind=="turn-credit":
        import train_turn_credit37 as credit
        stats=mix.read(credit.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        protocol=mix.read(credit.OUT/"protocol.json")
        head=protocol["heads"][str(seed)]
        pair=mix.c.read_gz(credit.OUT/str(seed)/f"block-{level:03d}.json.gz")
        path=credit.RUN/str(seed)/f"block-{level:03d}.pt"
        mix.train.old.expect_sha(path,pair["sha256"])
        mix.train.old.expect_sha(credit.ANCHOR,protocol["anchor_sha"])
        _,_,catalog,_,_=mix.train.field.inputs()
        prior=credit.war.Composition(catalog,mix.read(mix.c.direct.pilot.DATA/"banks/train.json"))
        network=credit.actor.Actor()
        network.load_state_dict(credit.torch.load(path,weights_only=True,map_location="cpu")["actor"])
        rule=credit.actor.RecruitPolicy(prior,mix.read(credit.ANCHOR)["weights"],network.eval())
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],head,rule,pair["sha256"]
    if kind=="shop-target":
        import train_shop_targets37 as shop
        stats=mix.read(shop.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        meta=mix.read(shop.OUT/"protocol.json")["heads"][str(seed)]
        path=shop.OUT/str(seed)/f"policy-{level:03d}.json"
        target=None
        def score(f,cards,logits,lanes):
            nonlocal target
            if target is None:
                _,_,catalog,_,_=mix.train.field.inputs()
                prior=shop.war.Composition(catalog,mix.read(mix.c.direct.pilot.DATA/"banks/train.json"))
                mix.train.old.expect_sha(Path(meta["path"]),meta["sha256"])
                net=mix.c.load_policy(meta["path"],"cuda")
                target=shop.TargetRule(mix.read(path),shop.Offers(net,prior))
            return target(f,cards,logits,lanes)
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],meta,score,mix.train.sha(path)
    if kind=="turn-options":
        import train_recruit_turn_options37 as turn
        stats=mix.read(turn.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        parent,digest=mix.c.direct.get_weight("original",seed,mix.train.START)
        path=turn.OUT/str(seed)/f"policy-{level:03d}.json"
        policy=mix.read(path)
        spec=mix.read(turn.OUT/"protocol.json")
        models=None
        router=None
        def score(f,cards,logits,lanes):
            nonlocal models,router
            if models is None:
                _,_,catalog,_,_=mix.train.field.inputs()
                prior=turn.expert.Composition(catalog,mix.read(mix.c.direct.pilot.DATA/"banks/train.json"))
                head=spec["weights"][str(seed)]
                mix.train.old.expect_sha(Path(head["path"]),head["sha256"])
                ep=turn.expert.OUT/str(seed)/"gen-048.json"
                mix.train.old.expect_sha(ep,spec["composition"][str(seed)])
                models=mix.c.load_policy(head["path"],"cuda"),mix.np.array(mix.read(ep)["weights"]),prior
            if router is None or (len(lanes)==32 and (f[:,0]==0).all()):
                router=turn.Controller(32,models,policy)
            return router(f,cards,logits,lanes)
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],dict(path=str(parent),sha256=digest),score,mix.train.sha(path)
    if kind=="investment-gate":
        import train_investment_gate37 as invest
        stats=mix.read(invest.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        parent,digest=mix.c.direct.get_weight("original",seed,mix.train.START)
        w=invest.OUT/str(seed)/f"policy-{level:03d}.json"
        gate=invest.Gate(mix.read(w))
        delegate=invest.controller(gate,32)
        def score(f,cards,logits,lanes):
            nonlocal delegate
            if len(lanes)==32 and (f[:,0]==0).all():
                delegate=invest.controller(gate,32)
            return delegate(f,cards,logits,lanes)
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],dict(path=str(parent),sha256=digest),score,mix.train.sha(w)
    if kind!="field-mix":
        raise ValueError("Wrong checkpoint family")
    stats=mix.read(mix.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
    meta=mix.read(mix.OUT/f"weight-{seed}-{level}.json")
    return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],meta,None,None


def main(kind,level):
    rows=[candidate(kind,level,s) for s in mix.SEEDS]
    if not all(r[0]["paid_games"] and r[1]>0 for r in rows) or sum(r[1] for r in rows)/len(rows)<.10:
        raise ValueError("Field-mix transfer screening gate has not cleared")
    dest=val.OUT/f"{kind}-{level}"
    filename="training-protocol.json" if kind=="anchored-recruit" else "protocol.json"
    protocol=val.dev.research.OUT/f"{kind}-v1"/filename
    val.store.freeze(dest/"eligibility.json",dict(gains=[r[1] for r in rows],criterion="both > 0 with paid and mean >= .10",
                    training=mix.train.sha(protocol),evaluation=mix.train.sha(Path(val.__file__)),
                    driver=mix.train.sha(Path(__file__)),status="development reuse of previously exposed source field"))
    with patch.object(val,"candidate",candidate):
        val.main(kind,level)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int)
    parser.add_argument("--kind",choices=("field-mix","investment-gate","turn-options","shop-target","turn-credit","full-board","late-conversion","anchored-recruit"),default="field-mix")
    args=parser.parse_args()
    main(args.kind,args.level)
