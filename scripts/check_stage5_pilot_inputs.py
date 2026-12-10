"""Recheck the three pilot banks, parent policy hashes, and conditional board strengths on CPU."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from build_firestone_season15_bank import save
from decode_firestone_dec05 import file_sha


ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".local/share/heartstone-37.2"
CURRICULUM = ROOT / "results/curriculum-37.2"
OUT = CURRICULUM / "stage5-pilot"


def read(path):
    return json.loads(path.read_bytes())


def main():
    protocol = read(OUT / "evaluation-protocol.json")
    old = read(ROOT / "results/diagnosis-37.2/opponents/firestone-258741/release.json")
    new = read(CURRICULUM / "firestone-dec05/combined-training.json")
    sources = {
        "B": (DATA / "firestone-258741/train.json", "train", old["roles"]["train"]["sha256"]),
        "C": (DATA / "firestone-dec05/combined-training/train.json", "train", new["bank_sha256"]),
        "validation": (DATA / "firestone-dec05/banks/validation.json", "validation",
                       protocol["fields"]["validation"]["bank_sha256"]),
    }
    banks, report = {}, {}
    for name, (path, role, expected) in sources.items():
        if file_sha(path) != expected:
            raise ValueError(f"Wrong release for {name}")
        bank = read(path)
        source_games = set(bank["source_games"])
        if (bank["build"] != 258741 or bank["role"] != role or
                {r["game"] for r in bank["rows"]} != source_games or
                any(r["split"] != role or r["source_game"] != r["game"] for r in bank["rows"])):
            raise ValueError(f"Unexpected source membership in {name}")
        rounds = defaultdict(list)
        for row in bank["rows"]:
            rounds[row["turn"]].append(row)
        by_turn = {}
        for turn, rows in sorted(rounds.items()):
            ids = {r["game"] for r in rows}
            if len(ids) != len(rows):
                raise ValueError("Multiple snapshots at the same source turn")
            by_turn[turn] = dict(sources=len(ids),
                                 median_atk_hp=median(sum(m["atk"] + m["hp"] for m in r["minions"]) for r in rows))
        banks[name] = bank
        report[name] = dict(sha256=expected, independent_games=len(source_games), rows=len(bank["rows"]), by_turn=by_turn)
    if (banks["C"]["rows"][:len(banks["B"]["rows"])] != banks["B"]["rows"] or
            set(banks["C"]["source_games"]) & set(banks["validation"]["source_games"])):
        raise ValueError("The nested training sets or protected validation membership changed")
    lineage = read(CURRICULUM / "scale-3m/lineage-audit.json")["seeds"]
    parents = {}
    for seed in protocol["seeds"]:
        parent = DATA / f"runs/stage2-cold-budget-3m-v1/seed-{seed}/policy-3000000.pt"
        checksum = file_sha(parent)
        if checksum != lineage[str(seed)]["final"]["policy_sha256"]:
            raise ValueError("Stage 2 parent fingerprint changed")
        parents[str(seed)] = checksum
    result = dict(build=258741, native=protocol["native"], parents=parents, banks=report,
                  old_rows_preserved_at_start_of_combined_bank=True,
                  shared_source_games_training_vs_validation=0,
                  scope="Visible attack plus health on stored boards before learner-specific encounter and survival selection. Source sizes and strength change together between B and C.")
    save(OUT / "pilot-inputs.json", result)
    print({name: (v["independent_games"], v["rows"], v["by_turn"][9]) for name,v in report.items()})


if __name__ == "__main__":
    main()
