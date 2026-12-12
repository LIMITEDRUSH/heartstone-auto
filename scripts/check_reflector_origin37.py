"""Replay both binaries on the exact pending batch and verify caster attribution with a targeted buff."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("E:/TavernGym-runs/policy-research/engine-reflector-v2")
ORIGINAL = Path.home()/".local/share/heartstone-37.2/.venv/Lib/site-packages"
OLD, NEW = "6c2afe6701810e7c", "74880296a1588459"


def native(corrected):
    site = ROOT/"site" if corrected else ORIGINAL
    sys.path.insert(0,str(site))
    import taverngym
    expected = NEW if corrected else OLD
    if (taverngym.build_info()["source_hash"] != expected or
            not Path(taverngym.__file__).resolve().is_relative_to(site.resolve())):
        raise RuntimeError("Unexpected native package or fingerprint")
    return taverngym


def digest(obj):
    data = json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    return hashlib.sha256(data).hexdigest()


def main(corrected):
    gym = native(corrected)
    import numpy as np
    import trace_long_update_stall37 as trace
    from continue_compact_native37 import store
    out = trace.study.OUT/"recovery-0579"
    blocked = json.loads((out/"blocked.json").read_bytes())
    verify = trace.r.train.old.expect_sha
    verify(trace.ROOT/"lanes.bin",blocked["lane_archive"]["sha256"])
    verify(trace.ROOT/"pending.json",blocked["pending"])
    pending = json.loads((trace.ROOT/"pending.json").read_bytes())
    states = trace.load_lanes()
    def move(state,moves):
        env = gym.BatchEnv(1,seed=0,controlled=tuple(range(8)),
                           config=trace.mix.dev.exam.fnd.store.old.full_rules(),threads=1)
        env.load(0,state)
        reward,done,info = env.step(np.array(moves,dtype=np.int64))
        after = json.loads(env.save(0))
        flags = dict(reward=reward.tolist(),done=done.tolist(),rejected=info["rejected"].tolist(),
                     placement=info["placement"].tolist())
        return after,flags
    unaffected = {}
    for i,state in enumerate(states):
        if i == 3: continue
        post,flags = move(state,pending["actions"][8*i:8*i+8])
        unaffected[str(i)] = dict(state=digest(post),flags=flags,live=pending["live"][i])
    record = out/"other-lanes-original.json"
    if not corrected:
        store.freeze(record,unaffected)
        return
    if unaffected != json.loads(record.read_bytes()):
        raise ValueError("Unrelated native transitions or flags changed")
    state = states[3]
    pre = json.loads(state)
    player = pre["game"]["players"][0]
    moves = pending["actions"][24:32]
    assert moves[0] == 34 and not pre["game"]["cfg"]["effect_casts_count"]
    target = player["pending"][-1]["Target"]
    assert target["options"][4] == 415 and target["cont"]["HandSpell"]["hid"] == 1204
    post,flags = move(state,moves)
    final = post["game"]["players"][0]
    assert not any(flags["rejected"]) and not final["pending"] and all(h["hid"]!=1204 for h in final["hand"])
    assert final["stats"]["tavern_spells_cast"] == player["stats"]["tavern_spells_cast"]+1
    before = [m["card"] for m in player["board"]]
    after = [m["card"] for m in final["board"]]
    assert [i for i,(x,y) in enumerate(zip(before,after,strict=True)) if x!=y]==[1,4]
    # On the same board choose a third target, separate from both Reflectors' left neighbours.
    hand = next(item for item in player["hand"] if item["hid"]==1204)
    banana = next(x for x in json.loads(gym.catalog_json()) if x["id"]=="BG28_897")
    hand["item"]["Spell"]["card"] = banana["cid"]
    assert player["stats"]["spell_atk"]==player["stats"]["spell_hp"]==0
    post2,flags2 = move(json.dumps(pre),[36,*moves[1:]])
    final2 = post2["game"]["players"][0]
    assert not any(flags2["rejected"])
    increments = [[b[k]-a[k] for k in ("atk","hp")] for a,b in zip(player["board"],final2["board"],strict=True)]
    assert increments == [[0,0],[4,4],[0,0],[0,0],[2,2],[0,0],[2,2]],increments
    for key in ("spells_cast","tavern_spells_cast","spells_cast_turn","tavern_spells_cast_turn"):
        assert final2["stats"][key]-player["stats"][key]==1
    archive = out/"lane-03-training-fixture.json.gz"
    payload = gzip.compress(state.encode(),mtime=0)
    if archive.exists():
        assert gzip.decompress(archive.read_bytes()) == state.encode()
    else:
        store.durable(archive,lambda fd: fd.write(payload))
    store.freeze(out/"transition-check.json",dict(old=OLD,corrected=NEW,lane=3,actions=moves,
        unchanged_other_transitions=len(unaffected),old_transitions=trace.r.train.sha(record),
        original_snapshot=hashlib.sha256(state.encode()).hexdigest(),saved_fixture=trace.r.train.sha(archive),
        actual_transform=dict(before=before,after=after,post_state=digest(post),flags=flags),
        fixture_buff=dict(target=target["options"][6],stat_changes=increments,player_cast_counter_increment=1),
        scope="Exact pending action completed; all other 31 single-lane native states, ranks, rewards and rejection flags matched, including inactive lanes. Training-side engineering only."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version",choices=("original","corrected"))
    main(parser.parse_args().version=="corrected")
