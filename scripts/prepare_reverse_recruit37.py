"""Recover successively earlier recruit boundaries from paired, variance-checked training trajectories."""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import qualify_native_first_prefix37 as prefixes

order, base, mix, store, r, c = prefixes.order, prefixes.base, prefixes.mix, prefixes.store, prefixes.r, prefixes.c
OUT = order.OUT.parent/"reverse-recruit-v1"
RUN = order.RUN.parent/OUT.name
TURNS = (11,9,7,5,3)
SEEDS = (19001,29003)


def register():
    source=mix.read(prefixes.OUT/"pairs.json")
    manifest=[]
    for seed in SEEDS:
        for pair in source["pairs"][str(seed)]:
            ref=prefixes.OUT/str(seed)/f"futures-{pair['i']:03}-{pair['h']:02}.json.gz"
            record=c.read_gz(ref)
            if pair!=record["pair"]: raise ValueError("Unmatched historical prefix outcome")
            support={row["role"]:row for row in record["origins"]}
            if not all(support[role]["reached"] for role in prefixes.ROLES): continue
            other=next(role for role in prefixes.ROLES if role!=pair["winner"])
            manifest.append(dict(generator=seed,pair=pair,alternate=other,historical=r.train.sha(ref),
                paid={arm:support[role]["paid"] for arm,role in (("winner",pair["winner"]),("sibling",other))}))
    store.freeze(OUT/"origins.json",dict(prior=mix.read(prefixes.OUT/"results.json"),rows=manifest,
        original_archive=r.train.sha(prefixes.OUT/"pairs.json")))
    store.freeze(OUT/"data-protocol.json",dict(code=r.train.sha(Path(__file__)),origins=r.train.sha(OUT/"origins.json"),
        capture=r.train.sha(Path(prefixes.__file__)),rules=order.study.repair.NEW,source_count=185,turns=TURNS,
        purpose="The prior paid-only source-generator qualification failed and remains closed. Its independent "
                "renewals nevertheless show 24/224 and 41/208 firsts from all originally winning prefixes with "
                "the fixed sampled continuer, vs 5/224 and 0/208 from matched other prefixes. Use a shared "
                "curriculum of both generators' actually reached precombat histories to train both learners. "
                "Selection uses BOTH branches alive at the T11 boundary only, includes paid and unpaid and all "
                "independent-future failures. No original action/outcome preference label, no claim of paid "
                "causation. The paired control samples the sibling from the exact same original lobby. "
                "Earlier snapshots are used to move the start backwards during training; no terminal bonus "
                "for tier or resemblance to a historical board. Eventually both arms train exclusively on new "
                "normal lobbies. Only fresh ordinary play can establish transfer. No protected sources.",
        procedure="Validate each original native seed, entire action prefix, source stream, actual placement and "
                  "all original rollout files' SHA256. Capture first ready learning-seat action of each specified "
                  "turn BEFORE its recorded-opponent draws. Preserve complete native/outer state privately for "
                  "restoration. No stored future, winner identity or original action is supplied to the actor."))


def collect():
    if (OUT/"data-lock.json").exists(): return
    source=mix.read(prefixes.OUT/"pairs.json")
    rows=mix.read(OUT/"origins.json")["rows"]
    field=order.study.inputs()[0]
    parents=defaultdict(list)
    for row in rows: parents[row["generator"],row["pair"]["i"]].append(row["pair"])
    refs={}
    for (s,i),pairs in parents.items():
        dest=OUT/"captures"/str(s)/f"{i:03}.json"
        if not dest.exists():
            p=mix.read(prefixes.OUT/str(s)/f"prefixes-{i:03}.json")
            original=Path(p["path"])
            r.train.old.expect_sha(original,p["sha256"])
            old=c.read_gz(original)
            choices={}
            for t in TURNS:
                if base.paused(): return
                if t==11:
                    states={role:[next(n for n in old[role] if n["pair"]==pair) for pair in pairs] for role in prefixes.ROLES}
                else:
                    with patch.object(prefixes,"TURN",t):
                        states={role:prefixes.capture(field,s,i,role,pairs,source) for role in prefixes.ROLES}
                for role in prefixes.ROLES:
                    for pair,st in zip(pairs,states[role],strict=True):
                        if not st["reached"] or st["pair"]!=pair or st["seal"]["native"]["game"]["turn"]!=t:
                            raise ValueError("Missing paired, previously reached boundary")
                        choices[f"{pair['h']}/{role}/{t}"]=st
            path=RUN/"captures"/str(s)/f"{i:03}.json.gz"
            digest=c.gzip_write(path,choices)
            store.freeze(dest,dict(file=dict(path=str(path),sha256=digest),snapshots=len(choices),original=p["sha256"]))
        refs[f"{s}/{i}"]=r.train.sha(dest)
    store.freeze(OUT/"data-lock.json",dict(archives=refs,pairs=len(rows),snapshots=len(rows)*2*len(TURNS),
        protocol=r.train.sha(OUT/"data-protocol.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","prepare"))
    mode=cli.parse_args().mode
    register()
    if mode=="prepare":
        prefixes.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            collect()
