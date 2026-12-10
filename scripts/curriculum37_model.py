"""37.2 entity policy with learned ID/static/text terms and a global page action."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import taverngym
from bgagent import layout
from bgagent.filters import ActionFilter
from bgagent.model import ACTION_GROUPS, ModelConfig, TavernNet

from paper_card_features import features, with_keywords


TABLE = Path.home() / ".local/share/heartstone-37.2/alternative/crates/taverngym/data/cards.json"
TYPE_GROUPS = (*ACTION_GROUPS[:-1], (196, 197), (197, 245))
FORMAT = "37.2-entity-printed-pointer-v1"


class PrintedEmbedding(nn.Embedding):
    def __init__(self, printed, d):
        super().__init__(len(printed), d, padding_idx=0)
        self.register_buffer("printed", printed)
        self.projection = nn.Parameter(torch.empty(printed.shape[1], d))
        nn.init.xavier_uniform_(self.projection)
        self.cache = None

    def train(self, mode=True):
        self.cache = None
        return super().train(mode)

    def forward(self, ids):
        if self.training or torch.is_grad_enabled():
            effective = self.weight + self.printed @ self.projection
        else:
            if self.cache is None:
                self.cache = self.weight + self.printed @ self.projection
            effective = self.cache
        return F.embedding(ids, effective, padding_idx=0)


class Policy(TavernNet):
    def __init__(self, cfg, printed):
        super().__init__(cfg)
        if not cfg.factored or cfg.combat_head or layout.A_MOVE != 196 or layout.N_ACTIONS != 245:
            raise ValueError("Unexpected 37.2 network or action layout")
        self.card = PrintedEmbedding(printed, cfg.d)
        self.h_type = nn.Linear(2 * cfg.d, len(TYPE_GROUPS))
        nn.init.normal_(self.h_type.weight, std=0.01)
        nn.init.zeros_(self.h_type.bias)

    def forward(self, feats, cards, mask=None, combat=False):
        if combat:
            raise ValueError("This policy has three heads and no auxiliary combat objective")
        h = self.norm(self.trunk(self.tokens(feats, cards)))
        g = h[:, 0]
        board, hand, shop, choices = [h[:, slice(*layout.T[k])] for k in ("board", "hand", "shop", "choice")]
        pooled = torch.cat((g, h.mean(1)), dim=-1)
        mag = self.mag_q(hand) @ self.mag_k(board).transpose(1, 2) / self.cfg.d ** 0.5
        targets = torch.cat((self.h_global(g), self.h_buy(shop).squeeze(-1), self.h_sell(board).squeeze(-1),
                             self.h_activate(board).squeeze(-1), self.h_choose(choices).squeeze(-1),
                             self.h_play(hand).flatten(1), mag.flatten(1), self.h_move(board).flatten(1)), dim=1).float()
        if mask is not None:
            targets = targets.masked_fill(~mask, -torch.inf)
        types = self.h_type(pooled).float()
        logits = []
        for i, (start, end) in enumerate(TYPE_GROUPS):
            raw = targets[:, start:end]
            legal = torch.isfinite(raw)
            # No conditional target choice for singleton types, including Flip Hand Page.
            if end == start + 1:
                logits.append(types[:, i:i + 1].masked_fill(~legal, -torch.inf))
            else:
                safe = torch.where(legal.any(-1, keepdim=True), raw, 0.0)
                logits.append((F.log_softmax(safe, -1) + types[:, i:i + 1]).masked_fill(~legal, -torch.inf))
        return torch.cat(logits, dim=1), self.v(pooled).squeeze(-1).float(), self.place(pooled).float()


class PageAwareFilter(ActionFilter):
    def apply(self, feats, mask, idx):
        filtered = super().apply(feats, mask, idx)
        filtered[:, 196] = mask[:, 196]
        return filtered

    def record(self, idx, actions):
        super().record(idx, np.where(np.asarray(actions) == 196, -1, actions))


def action_filter(model, n_slots):
    return PageAwareFilter.for_model(n_slots, model)


def new_policy():
    require_engine()
    catalog = with_keywords(json.loads(taverngym.catalog_json()), TABLE)
    printed, _ = features(catalog, layout.N_CARDS + 1)
    return Policy(ModelConfig.preset("full"), printed)


def require_engine():
    if taverngym.game_version() != "37.2.0.258741" or taverngym.build_info()["source_hash"] != "6c2afe6701810e7c":
        raise RuntimeError("Import the pinned 37.2 extension before bgagent.layout")


def policy_blob(model, budget):
    return dict(format=FORMAT, ppo_decisions=budget, model_config=asdict(model.cfg), model=model.state_dict())


def load_policy(path, device="cpu"):
    require_engine()
    blob = torch.load(path, weights_only=True, map_location="cpu")
    if blob["format"] != FORMAT:
        raise ValueError("Unknown 37.2 curriculum policy")
    net = Policy(ModelConfig(**blob["model_config"]), blob["model"]["card.printed"].clone())
    net.load_state_dict(blob["model"])
    return net.to(device).eval()
