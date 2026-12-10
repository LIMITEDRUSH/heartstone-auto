"""Shared printed-card and rule-text projections for a fixed-patch PPO embedding table."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch


STATIC, TEXT = 96, 256


def bucket(word, n):
    return int.from_bytes(hashlib.blake2s(word.encode(),digest_size=4).digest(),"little") % n


def features(cards, size, idf=None):
    """Use independent normalized static and TF-IDF text features; row zero is padding."""
    x = np.zeros((size, 4+STATIC+TEXT),dtype=np.float32)
    for card in cards:
        row = x[card["cid"]+1]
        row[:4] = np.arcsinh([card[k] for k in ("tier","cost","atk","hp")]) / 4
        categories = [card["kind"], "tier="+str(card["tier"]), *card["races"],
                      *card.get("keywords",[]), "golden" if card["normal_id"] else "normal"]
        for token in categories:
            row[4+bucket(token,STATIC)] = 1
        words = re.findall(r"[a-z]+|\d+", card["text"].lower())
        terms = words + [" ".join(pair) for pair in zip(words,words[1:])]
        for token, count in Counter(terms).items():
            row[4+STATIC+bucket(token,TEXT)] += 1+np.log(count)
    text = x[:,4+STATIC:]
    if idf is None:
        idf = np.asarray(1+np.log((1+len(cards))/(1+(text>0).sum(0))),dtype=np.float32)
    text *= idf
    for view in (x[:,:4+STATIC],text):
        view /= np.maximum(np.linalg.norm(view,axis=1,keepdims=True),1e-8)
    return torch.from_numpy(x), torch.as_tensor(idf)


def with_keywords(catalog, table):
    definitions = {c["id"]:c for c in json.loads(Path(table).read_bytes())["cards"]}
    return [dict(c, keywords=definitions[c["id"]]["keywords"]) for c in catalog]


class CardProjection:
    """Train E = ID + X @ W while the stock trainer checkpoints the effective E.

    E receives the usual ID gradient. The chain rule supplies X.T @ dL/dE
    to W, and its optimizer's change X @ delta_W is folded back into E.
    """
    def __init__(self, trainer, catalog, table, run):
        self.run = run
        self.trainer = trainer
        self.embedding = trainer.model.card.weight
        x, self.idf = features(with_keywords(catalog,table),len(self.embedding))
        self.x = x.to(trainer.device)
        self.w = torch.nn.Parameter(torch.zeros(self.x.shape[1],self.embedding.shape[1],device=trainer.device))
        self.opt = torch.optim.AdamW([self.w], lr=trainer.cfg.lr, weight_decay=0., eps=1e-5)
        if trainer.it:
            side = torch.load(self.path(trainer.it),map_location=trainer.device,weights_only=True)
            self.w.data.copy_(side["projection"])
            self.opt.load_state_dict(side["optimizer"])
        self.updates = 0
        self._before = trainer.opt.register_step_pre_hook(self.before_step)
        self._after = trainer.opt.register_step_post_hook(self.after_step)

    def path(self, iteration):
        return self.run / f"card-projection-{iteration:05d}.pt"

    @torch.no_grad()
    def before_step(self, optimizer, args, kwargs):
        self.opt.param_groups[0]["lr"] = optimizer.param_groups[0]["lr"]
        self.w.grad = self.x.T @ self.embedding.grad
        torch.nn.utils.clip_grad_norm_([self.w], 1.0,error_if_nonfinite=True)
        self.previous = self.w.detach().clone()
        self.opt.step()

    @torch.no_grad()
    def after_step(self, optimizer, args, kwargs):
        self.embedding.addmm_(self.x, self.w-self.previous)
        self.updates += 1

    def save(self, iteration):
        path = self.path(iteration)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(projection=self.w.detach().cpu(),idf=self.idf,optimizer=self.opt.state_dict()),tmp)
        tmp.replace(path)

    def close(self):
        self._before.remove()
        self._after.remove()
