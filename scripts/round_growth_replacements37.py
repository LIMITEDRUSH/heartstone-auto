"""A public, legal sell-and-deploy option scored by a learned round-boundary forecast."""
from collections import Counter

import learn_recruit_round_growth37 as growth

np, L, c = growth.np, growth.L, growth.c
ROLES = ("keep", "summary", "cards")


class Draft:
    def __init__(self, enc, weights):
        self.enc = enc
        self.basic = np.asarray(weights["models"]["public_summary"])
        rich = np.asarray(weights["models"]["with_card_ids"])
        self.rich = rich[:len(self.basic)]
        self.offset = np.zeros(len(enc.words))
        self.known = np.zeros(len(enc.words), bool)
        self.known[weights["supported"]] = True
        self.offset[weights["supported"]] = rich[len(self.basic):]

    def menu(self, f, ids, logits):
        board = ids[slice(*L.C["board"])]
        if not board.all():
            return None
        hand = ids[slice(*L.C["hand"])]
        h = f[slice(*L.F["hand"])].reshape(L.N_HAND, L.ITEM_F)
        same = (hand[:, None] == hand).sum(1)
        held = np.flatnonzero(self.known[hand] & (h[:, 1] > 0) & (h[:, 3] == 0) & (same == 1))
        sales = np.flatnonzero(self.known[board] & np.isfinite(logits[L.A_SELL:L.A_ACTIVATE]))
        if not len(held) or not len(sales):
            return None
        board_stats = np.rint(10*f[slice(*L.F["board"])].reshape(L.N_BOARD, L.MINION_F)[:, 1:3])
        slots = [(int(i), int(j)) for i in sales for j in held]
        n = len(slots)+1
        decks = np.tile(board, (n, 1))
        stats = np.repeat(board_stats[None], n, axis=0)
        for k, (i, j) in enumerate(slots, 1):
            decks[k, i] = hand[j]
            stats[k, i] = np.rint(10*h[j, 10:12])
        ff = np.repeat(f[None, [0, 3, 5, 6, 7, 10]], n, 0)
        x = growth.design(self.enc, ff, decks, stats)
        predicted = np.stack((x @ self.basic, x @ self.rich + self.offset[decks].sum(1)))
        body = stats.sum((1, 2))
        # This two-round planning score is a proposal; the learning target is full native rank.
        values = body + 20*np.sinh(np.clip(predicted, -2.5, 4.0))
        best = values.argmax(1)
        best[np.max(values, axis=1) <= values[:, 0]+1.] = 0
        if not best.any():
            return None
        picks = []
        features = [1., float(f[0]), float(f[3]), float(f[5]), float(f[6]), float(f[10]),
                    float(np.log1p(body[0])/5), float(len(held)/L.N_HAND)]
        for role, k in enumerate(best):
            i, j = slots[k-1] if k else (-1, -1)
            pick = None if not k else dict(sell=i, outgoing=int(board[i]), incoming=int(hand[j]), hand_slot=j)
            picks.append(pick)
            features.extend((float(np.log1p(values[role, k]-values[role, 0])/4),
                             float(predicted[role, k]-predicted[role, 0]),
                             float(np.arcsinh((body[k]-body[0])/10))))
        features.append(float(picks[0] == picks[1]))
        return [None, *picks], np.clip(features, -5., 5.).tolist()


def pick_mode(x, weights):
    gain = np.asarray(x) @ np.asarray(weights)
    best = int(np.argmax(gain))
    return best+1 if gain[best] > .05 else 0


class Policy:
    def __init__(self, expert, draft, n, role, weights=None):
        self.expert, self.draft, self.role, self.weights = expert, draft, role, weights
        self.mode = np.full(n, -1, int)
        self.paid = np.zeros(n, bool)
        self.steps = np.zeros(n, int)
        self.attempt = np.full(n, -1, int)
        self.roots = [None]*n
        self.after = [None]*n
        self.pending = {}
        self.tape = [[] for _ in range(n)]
        self.counts = [Counter() for _ in range(n)]

    def act(self, lane, t, f, ids, z, ordinary):
        root = self.roots[lane]
        board = ids[slice(*L.C["board"])]
        if root and t == root["turn"]+1 and self.after[lane] is None:
            body = f[slice(*L.F["board"])].reshape(L.N_BOARD, L.MINION_F)
            self.after[lane] = dict(turn=t, body=int(round(10*float(body[:, 1:3].sum()))),
                                    decision=int(self.steps[lane]), board=board.tolist())
        plan = self.pending.get(lane)
        if plan is not None:
            if t != plan["turn"]:
                self.counts[lane]["turn_fallback"] += 1
                del self.pending[lane]
            elif not ordinary:
                self.counts[lane]["delegated_prompt"] += 1
                return None
            elif plan["phase"] == "play":
                del self.pending[lane]
                loc = np.flatnonzero(ids[slice(*L.C["hand"])] == plan["incoming"])
                after_sale = tuple(int(i) for i in board if i)
                if len(loc) == 1 and after_sale == plan["after_sale"]:
                    action = L.A_PLAY + int(loc[0])*L.N_POS + plan["sell"]
                    if np.isfinite(z[action]):
                        self.counts[lane]["submitted_play"] += 1
                        expected = list(after_sale)
                        expected.insert(plan["sell"], plan["incoming"])
                        self.pending[lane] = dict(plan, phase="verify", expected=tuple(expected))
                        return action
                self.counts[lane]["play_fallback"] += 1
                return None
            else:
                self.counts[lane]["deployment_seen" if tuple(int(i) for i in board if i) == plan["expected"]
                                   else "roster_not_confirmed"] += 1
                del self.pending[lane]
        if not (6 <= t <= 12 and self.paid[lane] and ordinary and np.argmax(z) == L.A_END
                and self.attempt[lane] != t):
            return None
        menu = self.draft.menu(f, ids, z)
        if menu is None:
            return None
        choices, x = menu
        if self.mode[lane] < 0:
            self.roots[lane] = dict(turn=t, decision=int(self.steps[lane]), x=x, picks=choices,
                                    obs=c.array_sha(f), ids=c.array_sha(ids), legal=c.array_sha(np.isfinite(z)))
            self.mode[lane] = ROLES.index(self.role) if self.role in ROLES else pick_mode(x, self.weights)
        self.attempt[lane] = t
        chosen = choices[self.mode[lane]]
        self.tape[lane].append(dict(turn=t, decision=int(self.steps[lane]), choices=choices, chosen=chosen))
        if chosen is None:
            return None
        slot = chosen["sell"]
        self.pending[lane] = dict(**chosen, turn=t, phase="play", after_sale=tuple(np.delete(board, slot)))
        self.counts[lane]["submitted_sale"] += 1
        return L.A_SELL + slot

    def __call__(self, f, ids, logits, lanes):
        scores = self.expert(f, ids, logits, lanes)
        orig = scores.argmax(1)
        actions = orig.copy()
        turns = np.rint(f[:, 0]*20).astype(int)
        ordinary = f[:, L.F["pending"][0]] > 0
        # Follow pending transitions and the first subsequent owned observation even on a prompt.
        needs = (orig == L.A_END) & ordinary & self.paid[lanes] & (turns >= 6) & (turns <= 12)
        for j, lane in enumerate(lanes):
            root = self.roots[lane]
            if not (needs[j] or lane in self.pending or
                    (root and self.after[lane] is None and turns[j] == root["turn"]+1)):
                continue
            a = self.act(int(lane), int(turns[j]), f[j], ids[j], scores[j], bool(ordinary[j]))
            if a is not None:
                if not np.isfinite(scores[j, a]):
                    raise ValueError("Roster proposal selected an unavailable native action")
                scores[j, a] = scores[j, orig[j]]+1
                actions[j] = a
        self.paid[lanes] |= (actions == L.A_UPGRADE) & (f[:, 11] > 0)
        self.steps[lanes] += 1
        return scores
