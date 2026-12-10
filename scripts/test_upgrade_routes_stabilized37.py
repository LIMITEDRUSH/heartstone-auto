"""Follow-up route test with a stabilization turn and a reserved purchase budget."""
import argparse
from pathlib import Path

import report_upgrade_routes37 as report
import test_upgrade_routes37 as t


BASE=t.OUT
DEST=BASE/"stabilized"
ORIGINAL_CONTROLLER=t.coaching.choose_action


def staged_controller(f,cards,mask,scores,catalog,traits,profile,state,allow_upgrade):
    if profile!="staged":
        return ORIGINAL_CONTROLLER(f,cards,mask,scores,catalog,traits,profile,state,allow_upgrade)
    turn,tier,gold=(t.recruit._int(f[i],scale) for i,scale in ((0,20),(10,6),(7,10)))
    price=t.recruit._int(f[11],10)
    life=t.recruit._int(f[5],40)+t.recruit._int(f[6],20)
    if turn!=state.get("safety_turn"):
        state["recent_loss"]=max(0,state.get("last_life",life)-life)
        state["safety_turn"]=turn
    if tier!=state.get("observed_tier"):
        state.update(observed_tier=tier,tier_since=turn)
    state["last_life"]=life
    board=t.recruit._cards(cards,"board")
    size=int(t.np.count_nonzero(board))
    raw=t.recruit._rows(f,"board")
    power=sum(t.recruit._int(row[1],10)+t.recruit._int(row[2],10)
              for key,row in zip(board,raw,strict=True) if key)
    if tier==1:
        ready=life>=26 and size>=5 and state["recent_loss"]<=5 and gold-price>=4
    else:
        # Preserve at least one recruit round to field the new shop's cards before climbing again.
        reserve=4 if price==0 else 5
        ready=(turn>state["tier_since"] and life>=28 and size>=6 and state["recent_loss"]<=4
               and gold-price>=reserve and power>=turn*10)
    return ORIGINAL_CONTROLLER(f,cards,mask,scores,catalog,traits,"balanced",state,allow_upgrade and ready)


def protocol():
    engine=t.c.direct.run.exam.full_environment()
    banks, provenance,catalog=t.fnd.banks(engine)
    catalog.by_id={x["id"]:x for x in catalog.cards.values()}
    base=t.read(BASE/"protocol.json")
    paths={s:t.c.direct.get_weight("original",s,t.prior.BUDGET) for s in t.MODELS}
    if (provenance["warmstart"]!=base["training_bank"] or engine.build_info()["source_hash"]!=base["native"]
            or any(paths[s][1]!=base["weights"][str(s)] for s in t.MODELS)):
        raise ValueError("Unexpected stabilized-route inputs")
    base.update(source_seeds=t.STARTS,halls_per_weight=t.HALLS,stratum_quota=t.PER_GROUP,arms=list(t.ARMS),
                root_action="Same root and two-recruit hold constraint as the preceding trial. Balanced is the "
                "existing comparator. Stabilized uses five recruit rounds. Once on a higher tier it spends "
                "one recruit round there before the next upgrade. It uses only visible life loss, current "
                "warband power and remaining budget to decide whether subsequent upgrades are affordable.",
                prior_protocol_sha256=t.store.FINGERPRINT(BASE/"protocol.json"),
                goal="Follow-up on new original lobbies and new random keys. Test whether preserving tempo "
                     "and one stabilization turn improves subsequent recruit execution and final placement.",
                source_sha256=base["source_sha256"]|{Path(__file__).name:t.store.FINGERPRINT(Path(__file__))})
    t.store.freeze(DEST/"protocol.json",base)
    return engine,banks["warmstart"],catalog,paths,t.store.FINGERPRINT(DEST/"protocol.json")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("smoke","run","report"))
    cli.add_argument("--export-teaching",action="store_true")
    args=cli.parse_args()
    t.OUT=DEST
    t.HALLS,t.PER_GROUP=48,4
    t.STARTS={19001:1_896_000_000,29003:1_897_000_000}
    t.ARMS=("hold-model","up-model","hold-balanced","up-balanced","hold-staged","up-staged")
    t.key=lambda *args:t.fnd.keyed("teaching-upgrade-stabilized",*args)
    t.items_and_bank=protocol
    t.coaching.PROFILES=("balanced","staged")
    t.coaching.HORIZON["staged"]=5
    t.coaching.choose_action=staged_controller
    report.LABELS.update({"hold-staged":"留本／先稳场","up-staged":"升本／先稳场"})
    if args.mode=="report":
        import sys

        sys.argv=sys.argv[:1]+(["--export-teaching"] if args.export_teaching else [])
        report.main()
    else:
        t.run(args.mode=="smoke")


if __name__=="__main__":
    main()
