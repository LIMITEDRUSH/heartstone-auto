"""Adapt the published iteration-750 recruit actor using only native public observation v1."""
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import collect_goal_recruit37 as data

r, np, torch, L = data.r, data.np, data.r.torch, data.L
REFERENCE = data.mix.research.RUN.parent / "external-references"
REPO = REFERENCE / "asd-inference"
WEIGHT = REFERENCE / "policy-0750.pt"
REV = "9b96cf0c8788d8f3f6caf65b1408b11f8fbee3b3"
DIGEST = "eb2cb3de029705beaa278f079a676999e17b43a2c789fc36da7a2b2547b844b8"
HF_REV = "a6d208c5c248d314f89fc05ed55f78d522f5c53b"
FLOAT_BLOCKS = dict(g2=74, board_x=63, board_att_n=42, hand_att_n=20, shop_att_n=16,
                    choice_att_n=32, oppb_att_n=147, effects_n=8, counters_n=6, levels_n=4,
                    sched_f=12, quest_data=3, last_combat=2, opp_sum=245, phase=2, item_key=82, cond=32)
CARD_BLOCKS = dict(board_att=42, hand_att=20, shop_att=16, choice_att=32, oppb_att=147,
                   opp_trinkets=28, opp_power=7, effects=8, counters=6, levels=4, sched=4,
                   last_spell=1, goal_cards=8)


def historical_tables():
    # Start a fresh isolated interpreter to read the pinned historical wheel. The live
    # rollout uses another wheel in its own process and must never switch native ABIs.
    program = """
import io, json, sys, numpy as np, taverngym as tg
assert tg.game_version() == '36.6.3.253932' and tg.build_info()['source_hash']=='c807e9aa1a6746ee'
assert tg.N_CARDS == 3984
width, raw = tg.card_static()
static = np.frombuffer(raw,'<f4').reshape(tg.N_CARDS,width)
ids = [''] + [tg.card_info(i)[0] for i in range(1,tg.N_CARDS)]
b = io.BytesIO()
np.savez_compressed(b, static=static, ids=np.asarray(ids), layout=json.dumps(dict(tg.layout())))
sys.stdout.buffer.write(b.getvalue())
"""
    raw = subprocess.check_output([sys.executable, "-I", "-c", program])
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        ids, table = archive["ids"].tolist(), archive["static"].copy()
        layout = json.loads(str(archive["layout"]))
    layout.update(OBS2_FLOATS=4017, OBS2_CARDS=447, X_MINION=9, OPP_SUM_F=35,
                  K_ATT_BOARD=6, K_ATT_ITEM=2, K_ATT_OPP=3)
    spec = SimpleNamespace(N_CARDS=len(ids), layout=lambda: layout.items(),
                           card_static=lambda: (table.shape[1], table.tobytes()),
                           obs2_blocks=lambda: (FLOAT_BLOCKS.items(), CARD_BLOCKS.items()))
    return ids, spec


def projection():
    indices = list(range(L.F["board"][0]))
    for zone, count, width, offset in (("board", 7, 34, 0), ("hand", 10, 43, 9),
                                       ("shop", 8, 43, 9), ("choice", 16, 43, 9),
                                       ("opp", 7, 9, None), ("opp_board", 49, 34, 0)):
        start, end = L.F[zone]
        if end - start != count * width:
            raise ValueError(f"Changed native observation layout at {zone}")
        keep = range(width) if offset is None else [*range(offset + 20), *range(offset + 21, offset + 32)]
        indices.extend(start + i * width + col for i in range(count) for col in keep)
    if len(indices) != 3227 or len(set(indices)) != 3227:
        raise ValueError("Historical v1 float projection changed")
    return np.asarray(indices)


class Model:
    def __init__(self, engine, device):
        if engine.build_info()["source_hash"] != "6c2afe6701810e7c":
            raise ValueError("Unexpected deployment engine")
        if subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() != REV:
            raise ValueError("Unexpected inference release")
        subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", "src"], check=True)
        r.train.old.expect_sha(WEIGHT, DIGEST)
        sys.path.insert(0, str(REPO / "src"))
        from hearthstone_bg_agent import model
        ids, spec = historical_tables()
        current = [""] + [engine.card_info(i)[0] for i in range(1, engine.N_CARDS)]
        legacy = {cid: i for i, cid in enumerate(ids)}
        if len(legacy) != len(ids) or len(set(current)) != len(current):
            raise ValueError("Ambiguous canonical card identity")
        self.mapping = np.asarray([legacy.get(cid, 0) for cid in current], dtype=np.int64)
        for key, value in spec.layout():
            if key.startswith("A_") and getattr(L, key) != value:
                raise ValueError(f"Action indexing changed for {key}")
        self.indices = projection()
        with patch.object(model, "tg", spec):
            self.net, payload = model.load_policy(WEIGHT, device)
        if payload["iteration"] != 750 or self.net.layout.actions != 196:
            raise ValueError("Unexpected checkpoint")

    def inputs(self, f, cards):
        if f.shape[1] != L.OBS_FLOATS or cards.shape[1] != 124 or np.any(cards < 0):
            raise ValueError("Expected public native v1 inputs")
        floats = np.zeros((len(f), 4017), np.float32)
        floats[:, :3227] = f[:, self.indices]
        entities = np.zeros((len(f), 447), np.int64)
        entities[:, :124] = self.mapping[cards]
        return floats, entities


class Actor:
    def __init__(self, model, count, economic=None):
        self.model, self.economic = model, economic
        self.hidden = model.net.initial_state(count)
        self.paid = np.zeros(count, bool)
        self.telemetry = np.zeros((count, 6), np.int64)

    @torch.inference_mode()
    def __call__(self, f, cards, logits, lanes):
        net = self.model.net
        direct = np.full(len(lanes), self.economic is None) | self.paid[lanes]
        legal = np.isfinite(logits)
        # Only an old-codec-unaddressable row uses the deterministic lowest allowed action.
        actions = legal.argmax(1) if self.economic is None else self.economic(f,cards,logits,lanes).argmax(1)
        supported = legal[:, :196].any(1)
        rows = np.flatnonzero(supported & (direct | (actions < 196)))
        self.telemetry[lanes,0] += 1
        self.telemetry[lanes,1] += direct
        self.telemetry[lanes,2] += direct & ~supported
        self.telemetry[lanes,3] += ~direct & (actions >= 196)
        if len(rows):
            floats, ids = self.model.inputs(f[rows], cards[rows])
            lane = lanes[rows]
            self.telemetry[lane,4] += (cards[rows] > 0).sum(1)
            self.telemetry[lane,5] += ((cards[rows] > 0) & (ids[:,:124] == 0)).sum(1)
            def tensor(x):
                return torch.as_tensor(x, device=net.device)
            ix = tensor(lane)
            force = np.where(direct[rows], -1, actions[rows])
            picked, _, after = net.act_batch(tensor(floats), tensor(ids), tensor(legal[rows,:196]),
                                              tuple(h[ix] for h in self.hidden), forced=tensor(force))
            active = picked.cpu().numpy()
            if np.any((force >= 0) & (active != force)):
                raise ValueError("Recurrence did not follow the actually executed economic prefix")
            actions[rows] = active
            for h, new in zip(self.hidden, after, strict=True):
                h[ix] = new
        # A suffix actor normally has an economic action in actions, so explicitly
        # apply the same historical-codec fallback on direct unaddressable rows.
        fallback = direct & ~supported
        if fallback.any():
            actions[fallback] = legal[fallback].argmax(1)
        if not np.all(legal[np.arange(len(actions)),actions]):
            raise ValueError("Actor selected a forbidden action")
        self.paid[lanes] |= (actions == L.A_UPGRADE) & (f[:,11] > 0)
        out = np.where(legal, -1., -np.inf)
        out[np.arange(len(actions)), actions] = 0.
        return out
