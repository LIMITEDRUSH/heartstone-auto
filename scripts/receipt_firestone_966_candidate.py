"""Verify the isolated wheel, frozen baseline and Cargo transcript before publishing the receipt."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

from build_firestone_season15_bank import save
from decode_firestone_dec05 import file_sha
from read_firestone_season15 import HOME_DATA


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/curriculum-37.2/firestone-dec05/engine-966"


def build_info(python, site, source):
    text = subprocess.check_output([str(python), "-I", "-c",
        "import json,sys;sys.path.insert(0,sys.argv[1]);import taverngym as t;"
        "assert t.build_is_current(sys.argv[2]);print(json.dumps([t.game_version(),t.build_info()]))",
        str(site), str(source)], text=True)
    version, info = json.loads(text)
    artifact = Path(info["file"])
    if version != "37.2.0.258741" or site.resolve() not in artifact.resolve().parents:
        raise ValueError("Wrong imported extension")
    return dict(version=version, source_hash=info["source_hash"], profile=info["profile"],
                extension_sha256=file_sha(artifact))


def attest(candidate, output):
    before, after = HOME_DATA / "alternative", candidate / "source"
    python = HOME_DATA / ".venv/Scripts/python.exe"
    frozen = build_info(python, HOME_DATA / ".venv/Lib/site-packages", before)
    native = build_info(python, candidate / "site", after)
    if frozen["source_hash"] != "6c2afe6701810e7c" or native["source_hash"] != "9c922eea7412b96a":
        raise ValueError("Unexpected binary lineage")
    files = [p.relative_to(before) for section in ("crates/taverngym/src","crates/taverngym-py/src")
             for p in (before / section).rglob("*.rs")] + [Path("crates/taverngym/data/cards.json")]
    changed = sorted(path.as_posix() for path in files if (before / path).read_bytes().replace(b"\r",b"")
                     != (after / path).read_bytes().replace(b"\r",b""))
    if changed != ["crates/taverngym/src/content/release372.rs"]:
        raise ValueError("Unrelated production sources changed")
    log = candidate / "regression.log"
    text = log.read_text(encoding="utf-8-sig", errors="strict")
    totals = Counter()
    for chunk in re.findall(r"test result: ok\. (.*?); finished in", text):
        for n,kind in re.findall(r"(\d+) (passed|failed|ignored|measured|filtered out)", chunk):
            totals[kind] += int(n)
    tests = ["ordinary_thief_samples_three_distinct_instances_even_when_all_cards_match",
             "ordinary_thief_keeps_the_golden_or_timewarped_form_and_respects_slot_multiplicity",
             "master_thief_still_deduplicates_by_card_id",
             "previous_warband_spells_offer_prior_minions_with_the_printed_stats",
             "ordinary_timewarped_thief_needs_six_previous_minions"]
    if totals["passed"] < 916 or totals["failed"] or any(
            "test " + name + " ... ok" not in text for name in tests) or "test result: FAILED" in text:
        raise ValueError("Incomplete Cargo regression transcript")
    wheel, = (candidate / "wheels").glob("taverngym-*-win_amd64.whl")
    python_log = candidate / "python-tests.log"
    python_result = python_log.read_text(encoding="utf-8-sig")
    runs = re.findall(r"\b(\d+) passed(?:, \d+ warnings?)? in ", python_result)
    if len(runs) != 1 or int(runs[0]) < 61:
        raise ValueError("Incomplete Python integration suite")
    proof = ROOT / "results/curriculum-37.2/firestone-dec05/rules/live.json"
    report = dict(build=258741, frozen=frozen, candidate=native,
                  changed_production_files=changed, cargo_regressions=dict(totals),
                  focused_passing_tests=tests, patch_sha256=file_sha(ROOT / "simulator/37.2/firestone-dec05-966.patch"),
                  python_tests_passed=int(runs[0]), python_log_sha256=file_sha(python_log),
                  frozen_gameplay_patch_sha256=file_sha(ROOT / "simulator/37.2/gameplay.patch"),
                  release_training_data_sha256=file_sha(ROOT / "results/curriculum-37.2/firestone-dec05/banks/release.json"),
                  live_evidence_sha256=file_sha(proof), cargo_log_sha256=file_sha(log),
                  candidate_wheel=dict(name=wheel.name, sha256=file_sha(wheel)),
                  scope="For ordinary BG34_Treasure_966, shuffle previous-warband slots and take up to three; duplicate card IDs remain separate choices. Positional choice passes the chosen entity, including normal/golden form, into hand at 20/20. BG34_Treasure_902 retains its prior distinct-ID behavior.",
                  evidence_limits="Two independent training replays show duplicate-form menus; a Timewarped minion and a golden minion were chosen. Uniform sampling over prior instances remains a simulator assumption. Server pool eligibility, hidden previous-board state, conditional weights and 902 behavior need separate evidence.")
    save(output, report)
    print(json.dumps(dict(sha256=file_sha(output), tests=totals, candidate=native)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=HOME_DATA / "firestone-dec05/engine-966")
    parser.add_argument("--out", type=Path, default=OUT / "candidate.json")
    args = parser.parse_args()
    attest(args.candidate,args.out)
