"""A public recruit policy with a learned residual over a frozen composition policy."""
import numpy as np
import torch
from torch import nn

import train_warband_value37 as war
from curriculum37_model import TYPE_GROUPS

L = war.L
ACTION_TYPE = np.empty(L.N_ACTIONS, np.int64)
for family, (start, end) in enumerate(TYPE_GROUPS):
    ACTION_TYPE[start:end] = family
TYPES = np.eye(len(TYPE_GROUPS), dtype=np.float32)[ACTION_TYPE]
CONTEXT = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
ENTITY_DIM = 14


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        width = len(CONTEXT) + 5 + len(TYPE_GROUPS) + ENTITY_DIM + 3
        self.layer = nn.Sequential(nn.Linear(width, 48), nn.Tanh(), nn.Linear(48, 1))
        nn.init.zeros_(self.layer[-1].weight)
        nn.init.zeros_(self.layer[-1].bias)

    def forward(self, x):
        return 5 * torch.tanh(self.layer(x).squeeze(-1) / 5)


class RecruitPolicy:
    def __init__(self, prior, composition_weights, actor):
        self.prior = prior
        self.weights = np.asarray(composition_weights)
        self.actor = actor

    def inputs(self, f, cards, logits):
        n = len(f)
        base = self.prior.project(f, cards, logits, np.broadcast_to(self.weights, (n, len(self.weights))))
        lanes, actions = np.where(np.isfinite(base))
        zone = lambda name, width: f[:, slice(*L.F[name])].reshape(n, -1, width)
        ids = lambda name: cards[:, slice(*L.C[name])]
        board = zone("board", L.MINION_F)
        owned = np.concatenate([ids("board"), ids("hand")], axis=1)
        common = np.column_stack((f[:, CONTEXT], board[:, :, 0].mean(1),
                                 np.log1p(np.maximum(0, board[:, :, 1:3].sum((1, 2)))),
                                 zone("shop", L.ITEM_F)[:, :, 0].mean(1),
                                 f[:, 7] - f[:, 11], f[:, L.F["pending"][0]]))
        items = np.zeros((len(actions), ENTITY_DIM), np.float32)
        secondary = np.zeros(len(actions), np.float32)
        position = np.zeros(len(actions), np.float32)

        def add(name, start, stop, stride=1, board_entity=False, skip_first=False):
            take = (actions >= start + int(skip_first)) & (actions < stop)
            if not take.any():
                return
            row = lanes[take]
            idx = actions[take] - start
            slot = idx // stride
            table = zone(name, L.MINION_F if board_entity else L.ITEM_F)
            slot_data = table[row, slot]
            data = slot_data if board_entity else slot_data[:, 9:]
            keys = ids(name)[row, slot]
            pair = self.prior.pair[self.prior.compact[keys][:, None], self.prior.compact[ids("board")[row]]].max(1)
            dup = ((self.prior.normal[keys][:, None] == self.prior.normal[owned[row]]) & (owned[row] != 0)).sum(1)
            body = np.log1p(np.maximum(0, data[:, 1:3] * 10))
            items[take] = np.column_stack((data[:, 0], np.ones(len(row)) if board_entity else slot_data[:, 1],
                                          body, data[:, 4], data[:, 5], data[:, 9], data[:, 11],
                                          np.maximum(data[:, 12], data[:, 13]), self.prior.growth[keys],
                                          self.prior.frequency[keys], pair, np.minimum(2, dup),
                                          np.zeros(len(row)) if board_entity else slot_data[:, 2]))
            position[take] = slot / max(1, table.shape[1]-1)
            if stride > 1:
                secondary[take] = (idx % stride) / (stride-1)

        add("shop", L.A_BUY, L.A_SELL)
        add("board", L.A_SELL, L.A_ACTIVATE, board_entity=True)
        add("board", L.A_ACTIVATE, L.A_CHOOSE, board_entity=True)
        add("choice", L.A_CHOOSE, L.A_PLAY)
        add("hand", L.A_PLAY, L.A_MAGNETIZE, L.N_POS)
        add("hand", L.A_MAGNETIZE, L.A_MOVE, L.N_BOARD)
        # In 37.2 action 196 flips the hand page. The remaining move indexes
        # preserve the engine's original from/to coordinates, starting at 197.
        add("board", L.A_MOVE, L.N_ACTIONS, L.N_BOARD, board_entity=True, skip_first=True)
        relative = np.clip(base[lanes, actions] - base.max(1)[lanes], -12, 0)
        x = np.column_stack((common[lanes], TYPES[actions], items, position, secondary, relative))
        return base, lanes, actions, np.clip(x, -8, 8).astype(np.float32)

    def score(self, f, cards, logits):
        base, lanes, actions, x = self.inputs(f, cards, logits)
        with torch.inference_mode():
            offset = self.actor(torch.from_numpy(x)).numpy()
        out = base.copy()
        out[lanes, actions] += offset * (f[lanes, 0] > 0)
        return out, (base, lanes, actions, x)

    def __call__(self, f, cards, logits, lanes):
        return self.score(f, cards, logits)[0]
