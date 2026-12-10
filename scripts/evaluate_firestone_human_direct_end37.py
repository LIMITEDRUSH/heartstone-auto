"""Run the immutable human-route evaluator with a separately signed T2 End rule."""
import argparse
from itertools import product
from unittest.mock import patch

import evaluate_firestone_human_route37 as evaluator
import firestone_early_open_shop_direct_end37 as rule


c, fnd, routes = evaluator.c, evaluator.fnd, evaluator.routes
OUT = evaluator.PROJECT / "evaluation-direct-end"
OLD = evaluator.PROJECT / "evaluation"
ARENA = 2_078_000_000
PHASES = {
    "pilot": ({19001: 2_074_000_000, 29003: 2_075_000_000}, 128, 2, tuple(range(2001, 2005))),
    "confirm": ({19001: 2_076_000_000, 29003: 2_077_000_000}, 256, 8, tuple(range(2101, 2109))),
}
PROOFS = (
    "human/reconstruction-v2/protocol.json",
    "human/reconstruction-v2/summary.json",
    "human/reconstruction-v2/candidate-routes.json",
    "mapping/reconstruction-v2/mapping-evidence.json",
    "mapping/reconstruction-v2/mapped-actions.json.gz",
    "mapping/reconstruction-v2/early-route-original-xml.json.gz",
    "mapping/native-action-checks.json",
    "mapping/native-shop-close-checks.json",
)
native_base = evaluator.native_self
audit_base = evaluator.audit_native


def native_state(env,lane):
    result = native_base(env,lane)
    game = c.orjson.loads(env.save(lane))["game"]
    return dict(result, game_turn=game["turn"], ended_turn=game["players"][0]["ended_turn"])


def key(*tokens):
    return fnd.keyed("firestone-direct-end-transfer-v1",*tokens)


def historical():
    protocol = routes.read(OLD/"protocol.json")
    ids = set()
    for starts, halls, _, _ in protocol["phases"].values():
        for start in starts.values():
            ids |= c.direct.audit.episode_seeds(start,halls,halls)
    proposed = set()
    for starts, halls, _, _ in PHASES.values():
        for start in starts.values():
            batch = c.direct.audit.episode_seeds(start,halls,halls)
            if batch & (ids|proposed):
                raise ValueError("Direct-End capture seed schedule overlaps V1 or another capture")
            proposed |= batch
    if ARENA == protocol["arena"]:
        raise ValueError("Direct-End arena must differ from V1")
    return ids


def smoke():
    """Use a verified V1 archived ordinary state to test actual End and the T3 replacement."""
    rules = rule.L
    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, _ = evaluator.prior.inputs()
    rule.verify_engine(engine)
    seed = routes.MODELS[0]
    parent = OLD/"pilot"/f"roots-{seed}.json"
    manifest = routes.read(parent)
    archive_path = OLD/"pilot"/f"states-{seed}.json.gz"
    if (manifest["protocol_sha256"] != evaluator.sha(OLD/"protocol.json")
            or manifest["archive_sha256"] != evaluator.sha(archive_path)):
        raise ValueError("Smoke source differs from V1 train fixture")
    archive = c.read_gz(archive_path)
    model = c.load_policy(paths[seed][0],"cpu")
    env = fnd.env_at(engine,1,2_079_000_000)
    for entry in manifest["items"]:
        stored = archive[entry["id"]]
        seal = fnd.fork.rerandomized_data(stored,entry,0)
        seats = c.MappedSeats(env,bank,[seal["logical_hall"]],[seal["sampler_seed"]])
        filt = c.action_filter(model,env.n_slots)
        fnd.fork.install(env,0,seal,seats,filt)
        live = evaluator.np.ones(1,bool)
        obs, own, _ = c.observation(env,seats,live)
        mask, scores = evaluator.cpu_scores(model,obs,own,filt)
        if len(own)!=1:
            continue
        f,cards,legal = (obs[name][0] for name in ("features","cards","action_mask"))
        view = evaluator.observations(f,cards,mask[0],scores[0])
        view["native"] = native_state(env,0)
        context = rule.eligible(view,catalog)
        if context is None:
            continue
        snap,digest = fnd.snapshot_payload(env,0,filt,seats)
        meta = dict(entry,id="direct-end-cpu-smoke",context=context,state_sha256=digest,
                    feature_sha256=c.array_sha(f),cards_sha256=c.array_sha(cards),native_mask_sha256=c.array_sha(legal),
                    effective_mask_sha256=c.array_sha(mask[0]),score_sha256=c.array_sha(scores[0]))
        futures = (2198,2199)
        configs = list(product((meta,),futures,rule.ARMS))
        with patch.object(c,"policy_scores",evaluator.cpu_scores):
            rows = evaluator.rollout(engine,model,bank,catalog,rule,{meta["id"]:snap},configs)
        table = evaluator.index_rows(rows,[meta],futures,rule)
        for future in futures:
            for arm in ("route","upgrade-and-end-only"):
                row = table[meta["id"],future,arm]
                if row["actions"][:2] != [rules.A_UPGRADE,rules.A_END] or not all(x["proof"]["verified"] for x in row["deliveries"][:2]):
                    raise ValueError("Native immediate End was not confirmed in both matched arms")
        route = [x for x in rows if x["arm"] == "route" and x["path_status"] == "complete"]
        if not route or any(r["deliveries"][1]["proof"].get("T2_to_T3_overlap") != []
                            or r["deliveries"][1]["proof"].get("T3_kept_slots") != 0 for r in route):
            raise ValueError("CPU fixture did not prove exact clean T3 purchase and deployment")
        print(f"CPU verified four-arm restoration, exact T2 Upgrade→End, fresh T3 shop and {len(route)} delivered Buy→Play paths",flush=True)
        return
    raise ValueError("No eligible unfrozen CPU smoke root")


def run(mode):
    prior = historical()

    def audit(manifests, seen):
        seen.update(prior)
        return audit_base(manifests,seen)

    with patch.multiple(evaluator,OUT=OUT,ARENA=ARENA,PHASES=PHASES,key=key,native_self=native_state,audit_native=audit):
        if mode=="smoke":
            smoke()
        else:
            evaluator.run(mode,rule.__name__,[str(evaluator.PROJECT / p) for p in PROOFS])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","prepare","capture","pilot","run"))
    run(parser.parse_args().mode)
