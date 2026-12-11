"""Paired visible-only greedy development games on the preregistered normal training field."""
from collections import Counter
from pathlib import Path
import time

import evaluate_focused_operations37 as exam
import train_operating_policy37 as research

np, torch, store, c = research.np, research.torch, research.store, exam.c
OUT = research.OUT / research.CONFIG / "dev"
BLOCKS = (1590000000,1590000064,1590000128)


def score(rows):
    ranks = np.array([r["placement"] for r in rows])
    paid = [r for r in rows if any(u["price"]>0 for u in r["upgrades"])]
    def continued(r):
        first = next(u for u in r["upgrades"] if u["price"]>0)
        actions = r["actions"][first["decision"]+1:]
        return any(exam.L.A_BUY <= a < exam.L.A_SELL for a in actions) and any(
            exam.L.A_PLAY <= a < exam.L.A_MOVE and a!=196 for a in actions)
    return dict(games=len(rows),rank=float(ranks.mean()),first=int((ranks==1).sum()),top4=int((ranks<=4).sum()),
                eighth=int((ranks==8).sum()),paid_games=len(paid),paid=sum(u["price"]>0 for r in rows for u in r["upgrades"]),
                free=sum(u["price"]==0 for r in rows for u in r["upgrades"]),
                paid_then_buy_and_play_or_magnetize=sum(continued(r) for r in paid),
                peak_end_tier=dict(Counter(max((e["tier"] for e in r["end_turn"]),default=1) for r in rows)))


def compare(rows, controls):
    if [(r["native_seed"],r["root_sha256"]) for r in rows] != [(r["native_seed"],r["root_sha256"]) for r in controls]:
        raise ValueError("Unpaired native roots")
    d = np.array([b["placement"]-a["placement"] for a,b in zip(rows,controls,strict=True)])
    rng = np.random.default_rng(1591000000)
    draws = rng.choice(d,(10000,len(d)),replace=True).mean(1)
    return dict(gain=float(d.mean()),fixed_bank_lobby_95=np.quantile(draws,[.025,.975]).tolist())


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    with research.run_lock(OUT):
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.25)
        engine, bank, catalog, parents, ref = research.train.field.inputs()
        protocol = dict(block_seeds=BLOCKS, games_per_block=32, role="training bank development only",
                        sha=research.train.sha(Path(__file__)),rollout_sha=research.train.sha(Path(exam.__file__)),
                        parents={str(s):h for s,(_,h) in parents.items()}, increments=research.MILESTONES,
                        arm="normal first episode, fixed greedy BF16, trainer filter; no forced actions",
                        uncertainty="paired matched lobby percentile 95%, conditional on fixed field")
        store.freeze(OUT/"protocol.json",protocol)
        labels = [("parent",s) for s in research.SEEDS] + [(n,s) for n in research.MILESTONES for s in research.SEEDS]
        scores, baselines = {}, {}
        for level, seed in labels:
            if (research.RUN/"pause.requested").exists():
                return
            if level=="parent":
                weight, digest = parents[seed]
            else:
                receipt = research.OUT / research.CONFIG / f"weight-{seed}-{level}.json"
                while not receipt.exists():
                    if (research.RUN/"pause.requested").exists():
                        return
                    time.sleep(5)
                meta=research.train.base.read(receipt)
                weight,digest=Path(meta["path"]),meta["sha256"]
            research.train.old.expect_sha(weight,digest)
            model = c.load_policy(weight,"cuda")
            label = f"{level}-{seed}"
            rows = []
            for start in BLOCKS:
                if (research.RUN/"pause.requested").exists():
                    return
                path = OUT / label / f"{start}.json.gz"
                if path.exists():
                    block = c.read_gz(path)
                else:
                    roots = exam.cold_capture(engine,bank,model,19001,count=32,start=start)
                    block = exam.rollout(engine,model,bank,catalog,roots["items"],roots["states"],label,digest,"cuda")
                    c.gzip_write(path,block)
                if len(block)!=32 or len({r["native_seed"] for r in block})!=32 or any(
                        r["policy_sha256"]!=digest or r["illegal"] or r["rejected"] or not 1<=r["placement"]<=8 for r in block):
                    raise ValueError("Invalid development block")
                rows.extend(block)
            if len({r["native_seed"] for r in rows})!=len(rows):
                raise ValueError("Overlapping blocks")
            if level=="parent":
                baselines[seed]=rows
            metrics=score(rows)
            metrics["vs_parent"]={str(s):compare(rows,v) for s,v in baselines.items()}
            scores[label]=metrics
            store.save_json(OUT/"results.json",scores)
            print(label,metrics,flush=True)
            del model


if __name__=="__main__":
    run()
