"""Verify released 37.2 reproduction receipts without changing them."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CURRICULUM = ROOT / "results/curriculum-37.2"
STAGE1 = CURRICULUM / "stage1"
DIAGNOSIS = ROOT / "results/diagnosis-37.2"
S15 = Path.home() / ".local/share/heartstone-37.2"
PUBLISHED = {
    STAGE1 / "historical-controls/summary.json": "9356e08852ba8fa4c47d31095817c4d97718bb8d8f995e3fca7ea7d0abddb16e",
    STAGE1 / "recorded-regression/summary.json": "24a7a7335b6d3882d5379d8d1e8b4370cb17694e37994e8cc44d34f41c469215",
    CURRICULUM / "prior-placement-gains.json": "7c3a20e58e5a086dfe8c6c079b9f7d4c7e26877f4640817719b9d4530254be37",
    CURRICULUM / "stage2/expanded-cold-gate.json": "a9c5311946f4784e4b9bb33489818adc1d094c067b61254113ab48f3f079ad77",
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def raw(path, expected, games):
    verify(path, expected)
    with gzip.open(path, "rt", encoding="utf8") as stream:
        indices = [json.loads(line)["game"] for line in stream]
    if indices != list(range(games)):
        raise ValueError(f"Paired indices differ: {path.name}")


def historical(verify_weights):
    folder = STAGE1 / "historical-controls"
    summary = read(folder / "summary.json")
    for cohort, seed in summary["stage1_discovery_seeds"].items():
        for label in ("script", "A1", "G1", "script-3M"):
            fingerprint = summary["cohorts"][cohort][label]["raw_sha256"]
            stage = folder / f"seed-{seed}"
            raw(stage / f"{label}.games.jsonl.gz", fingerprint, 128)
            receipt = read(stage / f"{label}.json")
            if receipt["raw_sha256"] != fingerprint:
                raise ValueError("Historical raw receipt differs from the summary")
    probe = summary["cross_backend_test"]
    name = "policy-seed-19001-1000000"
    raw(folder / f"seed-{probe['discovery_seed']}" / f"{name}-cpu.games.jsonl.gz", probe["cpu_raw_sha256"], 128)
    raw(STAGE1 / "validation/initial" / f"{name}.games.jsonl.gz", probe["gpu_raw_sha256"], 128)
    verify(ROOT / "results/stage-a/policy.pt", summary["input_hashes"]["A1"])
    verify(ROOT / "results/stage-g/policy.pt", summary["input_hashes"]["G1"])
    verify(DIAGNOSIS / "promoted/policy.pt", summary["input_hashes"]["script-3M"])
    if verify_weights:
        receipt = read(folder / f"seed-{probe['discovery_seed']}" / f"{name}-cpu.json")
        path = S15 / "runs/curriculum-stage1-2seed-v1/seed-19001/policy-1000000.pt"
        verify(path, receipt["identity"]["source_sha256"])


def proxy(verify_weights):
    folder = STAGE1 / "recorded-regression"
    summary = read(folder / "summary.json")
    verify(ROOT / "results/patch-37.2/transfer/exam-boards.json", summary["bank_sha256"])
    verify(STAGE1 / "acceptance-3000000.json", summary["stage1_acceptance_sha256"])
    for label, item in summary["records"].items():
        receipt = read(folder / f"{label}.json")
        if receipt != item["receipt"]:
            raise ValueError("Proxy raw receipt differs from the summary")
        raw(folder / f"{label}.games.jsonl.gz", receipt["raw_sha256"], summary["games"])
        if verify_weights and label.startswith("stage1-"):
            seed = label.split("-")[1]
            path = S15 / f"runs/curriculum-stage1-2seed-v1/seed-{seed}/policy-3000000.pt"
            verify(path, receipt["identity"]["policy_sha256"])


def placement_gain():
    p = read(CURRICULUM / "prior-placement-gains.json")
    folder = DIAGNOSIS / "matched-v2/sealed"
    fingerprints = {key: item["raw_sha256"] for key, item in p["input_integrity"].items() if "raw_sha256" in item}
    if len(fingerprints) != 12:
        raise ValueError("Missing sealed policy traces")
    for label, fingerprint in fingerprints.items():
        raw(folder / f"{label}.games.jsonl.gz", fingerprint, 384)


def expanded_gate(xml):
    p = read(CURRICULUM / "stage2/expanded-cold-gate.json")
    proof = p["previous_gate"]
    verify(ROOT / "results/patch-37.2/dec02-training-gate.json", proof["prior_gate_sha256"])
    overlap = DIAGNOSIS / "opponents/firestone-258741/source-overlap.json"
    verify(overlap, proof["anonymized_source_overlap_sha256"])
    if xml is not None:
        actual = sorted(digest(f) for f in xml.glob("*.xml"))
        expected = sorted(h for g in read(overlap)["groups"] for h in g["xml_sha256"])
        assembled = hashlib.sha256("".join(actual).encode()).hexdigest()
        if actual != expected or assembled != p["scan"]["file_hash_set_sha256"]:
            raise ValueError("Private XML file set differs from the published fingerprint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, help="Optionally verify the private Firestone input set")
    parser.add_argument("--weights", action="store_true", help="Verify local curriculum checkpoint files as well")
    args = parser.parse_args()
    for path, fingerprint in PUBLISHED.items():
        verify(path, fingerprint)
    historical(args.weights)
    proxy(args.weights)
    placement_gain()
    expanded_gate(args.xml)
    print("Verified the four frozen reports, all 27 linked paired game files, and the selected optional inputs.")


if __name__ == "__main__":
    main()
