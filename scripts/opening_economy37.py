"""Initialize a contextual economic policy from training-only observed investment times."""
from collections import defaultdict
from pathlib import Path

import train_full_board37 as donor

np, mix, L = donor.np, donor.mix, donor.war.L
NAMES = ("tier1", "tier2", "tier3", "tier4", "tier5", "timing", "reserve", "health",
         "board_fill", "body", "native_margin", "strong_offer", "shop_tier", "growth",
         "late_card", "spell_buy", "sell_replacement", "refresh_low_shop", "deploy")
CENTER = np.array([.50]*5 + [1.2, .45, .7, .5, .35, .12, -.4, .7, .55, .45, .12, .3, .65, .4])
SCALE = np.array([1.0]*5 + [.5, .65, .8, .8, .65, .22, .65, .8, .7, .7, .6, .7, .8, .8])
OUT = mix.research.OUT / "opening-economy-v1"


def training_examples():
    prepared = mix.research.OUT.parent / "partial-behavior-offline-2026-12-11"
    rows_file = prepared / "prepared/train-rows.json"
    tensor_file = prepared / "prepared/train-tensors.npz"
    roster_file = prepared / "split-manifest.json"
    rows = mix.read(rows_file)
    sources = {s["source_game"] for s in mix.read(roster_file)["sources"] if s["partition"] == "train"}
    if {r["source_game"] for r in rows} != sources or len(sources) != 129:
        raise ValueError("Unexpected training sources")
    first = defaultdict(dict)
    opportunities = defaultdict(set)
    upgrades = defaultdict(set)
    with np.load(tensor_file) as archive:
        for row, (turn, tier, *_), target in zip(rows, archive["step_ids"][1:], archive["family_y"], strict=True):
            if turn != row["turn"] or (target == 9) != (row["family"] == "upgrade"):
                raise ValueError("Training decision labels are misaligned")
            if not 1 <= tier <= 5:
                continue
            source = row["source_game"]
            cell = (int(turn), int(tier))
            opportunities[cell].add(source)
            if row["family"] == "upgrade":
                upgrades[cell].add(source)
                first[tier][source] = min(int(turn), first[tier].get(source, 11))
    if any(len(first[tier]) < 20 for tier in range(1, 6)):
        raise ValueError("Insufficient recorded timing support")
    return dict(training_sources=sorted(sources), decisions=len(rows),
                inputs={p.name:donor.train.sha(p) for p in [rows_file,tensor_file,roster_file]},
                # Each source contributes at most once per from-tier. A missing event has no target.
                observed_upgrade_sources=[len(first[t]) for t in range(1,6)],
                median_first_observed_turn=[float(np.median(list(first[t].values()))) for t in range(1,6)],
                cells=[dict(turn=t,tier=j,sources=len(ids),observed_upgrade_sources=len(upgrades[t,j]))
                       for (t,j),ids in sorted(opportunities.items())],
                scope="Observed action family and pre-action tier. Exact historical gold, legality, optimal timing and causal benefit unknown. No missing event imputed as a stay decision.")


class Economy:
    def __init__(self, prior, anchor, timing, params):
        self.prior = prior
        self.anchor = np.asarray(anchor)
        self.timing = np.asarray(timing)
        self.params = np.atleast_2d(params)

    def __call__(self, f, cards, logits, lanes):
        w = np.broadcast_to(self.params, (len(f),len(NAMES))) if len(self.params) == 1 else self.params[lanes]
        n = len(f)
        turn = np.rint(f[:,0]*20)
        tier = np.rint(f[:,10]*6).astype(int)
        high = np.clip((tier-1)/2,0,1)
        board = f[:,slice(*L.F["board"])].reshape(n,L.N_BOARD,L.MINION_F)
        shop = f[:,slice(*L.F["shop"])].reshape(n,L.N_SHOP,L.ITEM_F)
        hand = f[:,slice(*L.F["hand"])].reshape(n,L.N_HAND,L.ITEM_F)
        table = np.broadcast_to(self.anchor,(n,len(self.anchor))).copy()
        for j,k in ((1,12),(2,13),(3,14),(10,16),(11,16),(13,18)):
            table[:,j] += w[:,k]*high
        out = self.prior.project(f,cards,logits,table)
        minions = shop[:,:,1] > 0
        spells = (shop[:,:,0]>0) & ~minions
        out[:,L.A_BUY:L.A_SELL] += (w[:,15]*high)[:,None] * spells
        level = np.where(minions, np.rint(shop[:,:,13]*6), 0)
        low = level.max(1) < tier
        out[:,L.A_REFRESH] += w[:,17]*high*low*(f[:,7]>=.399)*(hand[:,:,0].sum(1)<9)
        # Only score voluntary positive-cost investment on the native legal support.
        # The learned margin competes with the best currently possible other action.
        u = L.A_UPGRADE
        eligible = np.flatnonzero(np.isfinite(out[:,u]) & (f[:,11]>0) & (tier>=1) & (tier<=5))
        if len(eligible):
            k = eligible
            other = out[k].copy()
            other[:,u] = -np.inf
            best = other.max(1)
            if not np.isfinite(best).all():
                raise ValueError("Expected an investment alternative")
            body = np.log1p(np.maximum(0, 10*board[k,:,1:3].sum((1,2)))) - np.log1p(3*turn[k]**1.5)
            reserve = np.clip((f[k,7]-f[k,11])*2,0,2)
            hp = f[k,5]+.5*f[k,6]-.6
            gap = np.clip(turn[k]-self.timing[tier[k]-1],-4,4)
            offer = (~low[k]) & (other[:,L.A_BUY:L.A_SELL].max(1) >= best-.5)
            margin = (w[k,tier[k]-1]+w[k,5]*gap+w[k,6]*reserve+w[k,7]*hp
                      +w[k,8]*(board[k,:,0].mean(1)-.45)+w[k,9]*np.clip(body,-2,2)
                      +w[k,10]*np.clip(out[k,u]-best,-5,5)+w[k,11]*offer)
            out[k,u] = best+margin
        return out
