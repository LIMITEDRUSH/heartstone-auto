"""Train a native full-game strategy that can rank the same purchases differently across boards."""
import argparse
import time
from pathlib import Path

import train_compact_native37 as compact


torch, np, c, r, mix, store = compact.torch, compact.np, compact.c, compact.r, compact.mix, compact.store
OUT = compact.OUT.parent / "contextual-shop-policy-v1"
RUN = compact.RUN.parent / OUT.name
SEEDS = tuple(compact.KEYS)
END = 192


class ContextBuy(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.item = torch.nn.Linear(32, 16, bias=False)
        self.context = torch.nn.Linear(32, 16, bias=False)
        self.score = torch.nn.Linear(16, 1, bias=False)
        torch.nn.init.zeros_(self.score.weight)

    def forward(self, visible):
        item, context = visible.split(32, dim=-1)
        delta = self.score(self.item(item).tanh() * self.context(context).tanh())
        return self.original(visible) + delta


def load(cat, seed, i, contextual=True):
    actor, _ = compact.restore(cat, seed, 0)
    if contextual:
        torch.manual_seed(seed + 37372)
        actor.entity["buy"] = ContextBuy(actor.entity["buy"])
    opt = torch.optim.AdamW(actor.parameters(), lr=.00018, weight_decay=.0002)
    if i:
        receipt = read_step(seed, i, contextual)["checkpoint"]
        path = Path(receipt["path"])
        r.train.old.expect_sha(path, receipt["sha256"])
        st = torch.load(path, map_location="cpu", weights_only=True)
        if st["s"] != seed or st["i"] != i or st["next_key"] != compact.KEYS[seed]+128*(i+1):
            raise ValueError("Wrong paired training position")
        actor.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
    return actor, opt


def step_file(s, i, contextual):
    return OUT / str(s) / ("context" if contextual else "matched") / f"update-{i:03d}.json"


def read_step(s, i, contextual):
    if not contextual:
        ref = compact.OUT / str(s) / f"online-{i:03d}.json"
        if ref.exists():
            return mix.read(ref)
    return mix.read(step_file(s, i, contextual))


def engineering(engine, field, cat):
    result = {}
    for s in SEEDS:
        model, opt = load(cat, s, 0)
        original, _ = compact.restore(cat, s, 0)
        key = compact.KEYS[s] - 768
        rows, cost, data = compact.play(engine, field, model, key, 8, True, s)
        original_rows, _, base = compact.play(engine, field, original, key, 8, True, s)
        if rows != original_rows or not torch.equal(data["lp"], base["lp"]):
            raise ValueError("Expanded initialization changes actions, sources, rank or action probability")
        plus = model.entity["buy"]
        # Conditional margins of the old buy head cancel across contexts for unchanged items.
        g = torch.Generator().manual_seed(s)
        items = torch.randn(2, 32, generator=g)
        ctx = torch.randn(2, 32, generator=g)
        x = torch.cat((items.expand(2, -1, -1), ctx[:, None].expand(-1, 2, -1)), -1)
        def interaction():
            scores = plus(x).mean(-1)
            return float(((scores[0, 0]-scores[0, 1])-(scores[1, 0]-scores[1, 1])).detach())
        before = interaction()
        met = compact.update(model, opt, data, key, 8)
        after = interaction()
        if abs(before) > .00001 or abs(after-before) <= .000001 or not torch.count_nonzero(plus.score.weight):
            raise ValueError("Terminal gradient failed to enable conditional purchase ranking")
        result[s] = dict(identical_native_origins=8, source_and_actions_identical=True, same_chosen_logps=True,
                         cost=cost, effective_decisions=met["decisions"], fixture_margin_change=after-before,
                         learned_projection_norm=float(plus.score.weight.detach().norm()))
    store.freeze(OUT/"engineering.json", result)


def train_step(engine, field, cat, s, i, contextual):
    dest = step_file(s, i, contextual)
    if dest.exists():
        return
    key = compact.KEYS[s]+128*i
    started = time.monotonic()
    actor, opt = load(cat, s, i-1, contextual)
    rows, cost, data = compact.play(engine, field, actor, key, 32, True, s)
    met = compact.update(actor, opt, data, key, 32)
    role = dest.parent.name
    path = RUN / str(s) / role / f"update-{i:03d}.pt"
    store.durable(path, lambda fd:torch.save(dict(model=actor.state_dict(), optimizer=opt.state_dict(),
                        s=s, i=i, next_key=key+128, role=role), fd))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tape = c.gzip_write(dest.with_suffix(".json.gz"), rows)
    store.freeze(dest, dict(i=i,key=key,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),tape=tape,
                 cost=cost,absolute=mix.dev.score(rows),seconds=time.monotonic()-started,**met))
    print(s, role, i, met["decisions"], flush=True)


def screen(engine, field, cat):
    reference = mix.research.OUT/"recorded-close-v1/matched-field/original"
    runs = {}
    for s in SEEDS:
        for role in ("parent", "economic"):
            runs[f"{s}-{role}"] = [c.read_gz(reference/f"{role}-{s}"/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
        for role, epoch in (("start", 0), ("matched", END), ("context", END)):
            model, _ = load(cat, s, epoch, role == "context")
            runs[f"{s}-{role}"] = rows = []
            for k in mix.DEV_BLOCKS:
                if compact.paused():
                    return
                cached = compact.OUT/f"dev-{epoch:03d}"/str(s)/f"{k}.json.gz"
                dest = OUT/"dev"/f"{s}-{role}"/f"{k}.json.gz"
                if role != "context" and cached.exists():
                    dest = cached
                elif not dest.exists():
                    c.gzip_write(dest, compact.play(engine, field, model, k, 32, False, s)[0])
                rows.append(c.read_gz(dest))
    compact.source_parity(runs)
    outcomes = {k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    pairs, gains, ok = {}, [], []
    for s in SEEDS:
        label = f"{s}-context"
        refs = [f"{t}-parent" for t in SEEDS] + [f"{s}-{k}" for k in ("economic","matched","start")]
        pairs[label] = {k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
        gains.append(pairs[label][f"{s}-parent"]["estimate"][0])
        ok.append(all(v["estimate"][0]>0 for v in pairs[label].values()) and outcomes[label]["first"]>=1
                  and outcomes[label]["paid_then_buy_and_play_or_magnetize"]>=16)
    store.freeze(OUT/"dev/results.json", dict(absolute=outcomes, paired=pairs,
                 qualifies=bool(all(ok) and np.mean(gains)>=.1)))


def main(mode):
    if not mix.read(OUT/"support.json")["eligible"]:
        raise ValueError("Support condition failed")
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),support=r.train.sha(OUT/"support.json"),
        original=r.train.sha(compact.OUT/"online-protocol.json"), initialization=r.train.sha(compact.OUT/"student-lock.json"),
        seeds=SEEDS, updates=END, roots_per_update=32, keys=compact.KEYS, development=mix.DEV_BLOCKS,
        design="Fixed 192 ordinary complete-game updates per seed. Add a 16-dimensional multiplicative interaction between an item's learned visible representation and the shared public board/hand/shop/choice context to the original buy score only. Zero final projection. The full independent actor remains trainable and operates the whole game. Exact same initial policy, native origins, policy RNG schedule, terminal utility, critic, samples per origin, optimizer and native action filters as the previous separable compact actor. No labels from teacher disagreements; only actual raw-placement-derived terminal training. Match saved control weights at update 192, or continue that arm separately to 192 if the original branch stops earlier. No restarting an existing training arm.",
        gate="Use all 192 paired normal development starts at fixed endpoint. Each seed must improve in mean rank over BOTH original parents, its own economic strategy, its own initialization and its same-budget static-order arm. Mean own-parent improvement >=.10; >=1 first and >=16 paid followed by buying and playing or magnetizing in each. Only then lock and test fresh 256 normal roots before 40-source development. Report raw scores and root intervals. No interim checkpoint selection; the structural support and fixture do not establish game benefit."))
    if mode == "register":
        return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),compact.p.replay.recover.deferred_opponent_discover():
        engine, bank, cat, _, ref = r.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        field = mix.fields(bank,raw)[0][0]
        store.freeze(OUT/"inputs.json",dict(native=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"],
                                          starting_weights=mix.read(compact.OUT/"student-lock.json"), filter=compact.p.FILTER))
        if not (OUT/"engineering.json").exists():
            engineering(engine, field, cat)
        for i in range(1,END+1):
            for s in SEEDS:
                if compact.paused():
                    return
                train_step(engine, field, cat, s, i, True)
        original_closed = (compact.OUT/"online/closed.json").exists()
        for i in range(1,END+1):
            for s in SEEDS:
                if (compact.OUT/str(s)/f"online-{i:03d}.json").exists():
                    continue
                if not original_closed or compact.paused():
                    return
                train_step(engine, field, cat, s, i, False)
        store.freeze(OUT/"locked.json",{f"{s}-{role}":read_step(s, END, role=="context")["checkpoint"]
                     for s in SEEDS for role in ("context","matched")})
        screen(engine, field, cat)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register","train"))
    main(cli.parse_args().mode)
