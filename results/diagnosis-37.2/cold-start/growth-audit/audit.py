"""Run with the stage-A Python. CPU float32, a single thread, diagnostic games only."""
import gzip
import json
import os
from copy import deepcopy
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
RUNTIME = Path.home() / ".local/share/heartstone-37.2"
RUN = RUNTIME / "runs/cold-matched-v1"
sys.path[:0] = [str(ROOT / "scripts"), str(RUNTIME / ".venv/Lib/site-packages")]

import numpy as np
import orjson
import taverngym
import torch
from bgagent import layout as L
from bgagent.evaluation import _choose
from bgagent.filters import ActionFilter
from bgagent.model import TavernNet
from bgagent.policy import model_config_from
from diagnose_recorded_games import load_exam
from evaluate_season15_transfer import season15_rules
from optimize_recorded_boards import RecordedSeats, sha

SEED, COUNT = 146_218_000, 16
BANK = ROOT / "results/diagnosis-37.2/opponents/validation.json"
RULES = season15_rules()
CAT = {c["cid"]: c for c in json.loads(taverngym.catalog_json())}


def card(cid):
    return CAT[cid]["id"] if cid is not None else None


def decode(a, obs):
    def identity(section, index):
        encoded = int(obs[L.C[section][0] + index])
        return card(encoded - 1) if encoded else None

    if a < L.A_HERO_POWER:
        return (["end", "refresh", "freeze", "upgrade"][a], None)
    if a < L.A_DARK_GIFT:
        return "hero_power", identity("powers", a - L.A_HERO_POWER)
    if a < L.A_BUY:
        return ("dark_gift" if a == L.A_DARK_GIFT else "cancel"), None
    for start, stop, kind, section, stride in (
            (L.A_BUY, L.A_SELL, "buy", "shop", 1), (L.A_SELL, L.A_ACTIVATE, "sell", "board", 1),
            (L.A_ACTIVATE, L.A_CHOOSE, "activate", "board", 1), (L.A_CHOOSE, L.A_PLAY, "choose", "choice", 1),
            (L.A_PLAY, L.A_MAGNETIZE, "play", "hand", L.N_POS),
            (L.A_MAGNETIZE, L.A_MOVE, "magnetize", "hand", L.N_BOARD)):
        if start <= a < stop:
            return kind, identity(section, (a - start) // stride)
    return ("next_hand_page" if a == L.A_MOVE else "move"), None


def unit(m):
    return dict(eid=m["eid"], id=card(m["card"]), atk=m["atk"], hp=m["hp"], golden=m["golden"],
                temp=m["temp_atk"] + m["temp_hp"], gems=m["gems"], attached=[card(c) for c in m["attached"]],
                mission=m["mission"], mission_done=m["mission_done"])


def item(wrapped):
    kind, obj = next(iter(wrapped["item"].items()))
    if kind == "Minion":
        return unit(obj)
    return dict(id=card(obj["card"]), data=obj["data"])


def siphon_probe(state, action):
    out = {}
    hi, bi = divmod(action - L.A_MAGNETIZE, L.N_BOARD)
    for variant in ("as_played", "same_hand_stats_without_gift"):
        copy = deepcopy(state)
        p = copy["players"][0]
        m = p["hand"][hi]["item"]["Minion"]
        assert [card(c) for c in m["attached"]] == ["BG36_MidGameEffect_000t30"]
        if variant == "same_hand_stats_without_gift":
            m.update(attached=[], attachment_data=[], pbonus_atk=0, pbonus_hp=0)
        host = p["board"][bi]
        g = taverngym.Game.from_json(orjson.dumps(copy).decode())
        g.step(0, action)
        after = next(x for x in orjson.loads(g.state_json())["players"][0]["board"] if x["eid"] == host["eid"])
        out[variant] = dict(hand_before=unit(m), host_before=unit(host), host_after=unit(after),
                            spells_cast=p["stats"]["tavern_spells_cast"], host_player_bonus_after=[after["pbonus_atk"], after["pbonus_hp"]])
    (OUT / "siphon-probe.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def trace(path, bank):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = TavernNet(model_config_from(blob))
    model.load_state_dict(blob["model"])
    model.eval()
    env = taverngym.BatchEnv(COUNT, seed=SEED, controlled=(0, 4), config=RULES, threads=1)
    seats = RecordedSeats(env, (4,), bank, SEED)
    filt = ActionFilter.for_model(env.n_slots, model)
    done = np.zeros(COUNT, dtype=bool)
    games = []
    for i in range(COUNT):
        state = orjson.loads(env.save(i))["game"]
        assert state["cfg"]["timewarp_enabled"] and state["cfg"]["turn_action_caps"] == [50]
        games.append(dict(game=i, native_seed=state["seed"], actions=[], turns={}, max_turn=0, placement=None))
    for _ in range(4000):
        active = np.repeat(~done, 2)
        obs = env.observe()
        if seats.prepare(obs, active):
            obs = env.observe()
        ready = obs["ready"] & active
        idx = np.flatnonzero(ready & ~seats.mask)
        acts = np.zeros(env.n_slots, dtype=np.int64)
        if len(idx):
            xs, cs = obs["features"][idx], obs["cards"][idx]
            mask = filt.apply(xs, obs["action_mask"][idx], idx)
            acts[idx] = _choose(model, xs, cs, mask, False, torch.device("cpu"), False, None)
            filt.record(idx, acts[idx])
            for j, slot in enumerate(idx):
                if xs[j, 1] != 0:
                    continue
                i, a = int(slot) // 2, int(acts[slot])
                t = int(round(xs[j, 0] * 20))
                rec = games[i]
                rec["max_turn"] = max(rec["max_turn"], t)
                if t > 9:
                    continue
                state = orjson.loads(env.save(i))["game"]
                p = state["players"][0]
                kind, subject = decode(a, cs[j])
                if path.parent.name == "mixed" and i == 5 and t == 9 and kind == "magnetize" and subject == "BG26_146":
                    siphon_probe(state, a)
                rec["hero"] = card(p["hero"])
                board = [unit(m) for m in p["board"]]
                rec["actions"].append(dict(turn=t, action=a, kind=kind, subject=subject, board=board,
                    tier=p["tier"], gold=p["gold"], cost=p["upgrade_cost"], can_upgrade=bool(mask[j, L.A_UPGRADE]),
                    hand=[item(h) for h in p["hand"]], shop=[item(s) for s in p["shop"]],
                    pending=next(iter(p["pending"][-1])) if p["pending"] else None))
                if kind == "end":
                    rec["turns"][t] = dict(board=board, gold=p["gold"], tier=p["tier"],
                                           trinkets=[card(c) for c in p["trinkets"]], rewards=[card(c) for c in p["rewards"]])
        other = np.flatnonzero(ready & seats.mask)
        acts[other] = seats.actions(obs, other)
        _, finished, info = env.step(acts)
        for slot in np.flatnonzero(finished & active & ~seats.mask):
            i = int(slot) // 2
            games[i]["placement"] = int(info["placement"][slot])
            done[i] = True
        if done.all():
            return games
    raise RuntimeError("Driver cap reached")


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bank, info = load_exam(BANK, list(CAT.values()))
    index = json.loads((RUN / "checkpoints.json").read_bytes())
    assert not info["rejected"] and taverngym.build_info()["source_hash"] == index["native_hash"] == "6c2afe6701810e7c"
    validation_id = json.loads((ROOT / "results/diagnosis-37.2/matched-v2/validation/one-recorded-script-1000000.json").read_bytes())["identity"]
    assert sha(BANK) == validation_id["bank"] and RULES == validation_id["rules"]
    files = {"A1": index["initial"], **{k: index["arms"][k]["1000000"] for k in ("script", "mixed")}}
    for label, entry in files.items():
        path = RUN / entry["path"]
        assert sha(path) == entry["sha256"]
        games = trace(path, bank)
        print(label, [g["placement"] for g in games], flush=True)
        payload = dict(label=label, source=entry, engine=index["native_hash"], bank_sha256=sha(BANK), rules=RULES,
                       batch_seed=SEED, recorded_seat=4, precision="CPU float32 greedy", games=games)
        raw = orjson.dumps(payload, option=orjson.OPT_NON_STR_KEYS)
        (OUT / f"{label}.json.gz").write_bytes(gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    main()
