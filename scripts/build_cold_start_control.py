"""Build the counterfactual without changing the release source, wheel or environment."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile


RUNTIME = Path.home() / ".local/share/heartstone-37.2"
STAGE = Path.home() / ".local/share/heartstone-stage-a"
TABLE = Path("crates/taverngym/data/cards.json")


def main():
    base = RUNTIME / "alternative"
    work = Path(tempfile.mkdtemp(prefix="cold-start-902-", dir=RUNTIME))
    source = work / "source"
    shutil.copytree(base, source, ignore=shutil.ignore_patterns(
        ".git", ".pytest_cache", "__pycache__", "*.pyd", "target"))
    original = (base / TABLE).read_bytes()
    lines = original.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if b'"id":"BG34_Treasure_902"' in line]
    assert len(matches) == 1
    i = matches[0]
    before = b'"pools":["timewarp"]'
    assert lines[i].count(before) == 1
    lines[i] = lines[i].replace(before, b'"pools":[]')
    candidate = b"".join(lines)
    reference = json.loads(original)
    card, = [c for c in reference["cards"] if c["id"] == "BG34_Treasure_902"]
    card["pools"] = []
    assert json.loads(candidate) == reference
    (source / TABLE).write_bytes(candidate)
    env = dict(os.environ, CARGO_HOME=str(STAGE / ".cargo"), RUSTUP_HOME=str(STAGE / ".rustup"),
               RUSTUP_TOOLCHAIN="1.98.1-x86_64-pc-windows-gnu", CARGO_TARGET_DIR=str(work / "target"),
               PATH=os.pathsep.join([str(STAGE / "dlltool"), str(STAGE / ".cargo/bin"), os.environ["PATH"]]))
    tools = RUNTIME / ".venv/Scripts"
    wheel_dir = work / "wheels"
    subprocess.run([str(tools / "maturin.exe"), "build", "--release", "--locked", "--offline",
                    "-i", str(tools / "python.exe"), "--out", str(wheel_dir)], check=True, cwd=source, env=env)
    wheel, = wheel_dir.glob("*.whl")
    with ZipFile(wheel) as z:
        z.extractall(work / "site")
    print(work, flush=True)


if __name__ == "__main__":
    main()
