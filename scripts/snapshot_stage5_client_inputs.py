"""Snapshot the six predeclared local client sessions. Keep raw evidence outside the repo."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from build_firestone_season15_bank import save


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/curriculum-37.2/stage5"
LOCAL = Path.home() / ".local/share/heartstone-37.2/stage5-native-20261205"
LOGS = Path("E:/Battle.net/Hearthstone/Logs")
GAME_LOGS = ("Power_old.log", "GameNetLogger.log", "LoadingScreen_old.log", "Hearthstone.log", "Hearthstone_old.log")


def hash_stream(f):
    return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot():
    sessions = json.loads((REPORT / "intake-plan.json").read_bytes())["native_session_roles"]
    directory = LOCAL / "originals"
    directory.mkdir(parents=True, exist_ok=True)
    ledger = {}
    for session in sorted(sessions):
        folder, target = LOGS / session, directory / (session + ".zip")
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as f:
                staged = Path(f.name)
            try:
                with ZipFile(staged, "w", ZIP_DEFLATED, compresslevel=2) as ar:
                    for name in GAME_LOGS:
                        source = folder / name
                        if name in GAME_LOGS[:2] and not source.is_file():
                            raise ValueError("Missing required capture")
                        if source.is_file():
                            ar.write(source, name)
                # Check uncompressed content against a second read from the source before publication.
                verify(staged, folder)
                os.rename(staged, target)
            finally:
                staged.unlink(missing_ok=True)
        ledger[session] = verify(target, folder if folder.exists() else None)
    save(LOCAL / "raw-receipt.json", ledger)
    return ledger


def verify(path, folder):
    entries = {}
    with ZipFile(path) as ar:
        names = ar.namelist()
        if len(names) != len(set(names)) or not set(GAME_LOGS[:2]) <= set(names) <= set(GAME_LOGS):
            raise ValueError("Unrecognized archive layout")
        for item in ar.infolist():
            with ar.open(item) as stream:
                digest = hash_stream(stream)
            if folder:
                with (folder / item.filename).open("rb") as stream:
                    if hash_stream(stream) != digest:
                        raise ValueError("Raw log changed while snapshotting")
            entries[item.filename] = dict(sha256=digest, bytes=item.file_size)
    return entries


if __name__ == "__main__":
    ledger = snapshot()
    print("Verified", len(ledger), "sessions and", sum(map(len, ledger.values())), "raw inputs locally")
