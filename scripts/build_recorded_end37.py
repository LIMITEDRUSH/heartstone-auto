"""Build a separate 37.2 extension with opt-in post-recruit closure for recorded opponents."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from build_cold_start_control import RUNTIME, STAGE

WORK = Path("E:/TavernGym-runs/policy-research/recorded-close-v1/native")
BASE = "6c2afe6701810e7c"
BATCH = Path("crates/taverngym/src/batch.rs")
PY = Path("crates/taverngym-py/src/lib.rs")
EDITS = {
    BATCH: [
        ("    pub illegal_penalty: f32,", "    pub illegal_penalty: f32,\n    pub recorded_opponents: bool,"),
        ("            illegal_penalty: -0.01,", "            illegal_penalty: -0.01,\n            recorded_opponents: false,"),
        ("            match ok.map(|a| e.game.apply_index(p, a)) {",
         "            if self.recorded_opponents && p != 0 && ok == Some(crate::actions::A_END) {\n"
         "                e.game.end_turn_silent(p);\n                continue;\n            }\n"
         "            match ok.map(|a| e.game.apply_index(p, a)) {"),
    ],
    PY: [("    /// (features f32, cards i32, masks u8, ready u8) as bytes, one row per slot.",
          "    fn enable_recorded_opponent_close(&mut self) -> PyResult<()> {\n"
          "        if self.env.controlled() != [0, 1, 2, 3, 4, 5, 6, 7] {\n"
          '            return Err(PyValueError::new_err("expected learner 0 and seven recorded seats"));\n'
          "        }\n        self.env.recorded_opponents = true;\n        Ok(())\n    }\n"
          "    /// (features f32, cards i32, masks u8, ready u8) as bytes, one row per slot.")],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    tools = RUNTIME / ".venv/Scripts"
    python = str(tools / "python.exe")
    base, source = RUNTIME/"alternative", WORK/"source"
    subprocess.run([python, "-I", "-c",
        "import sys,taverngym as g; assert g.build_is_current(sys.argv[1]) and g.build_info()['source_hash']==sys.argv[2]",
        str(base), BASE], check=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        shutil.copytree(base,source,ignore=shutil.ignore_patterns(".git","target","__pycache__",".pytest_cache","*.pyd"))
    hashes = {}
    for rel, edits in EDITS.items():
        original = (base/rel).read_bytes()
        changed = original
        for old, new in edits:
            if changed.count(old.encode()) != 1:
                raise ValueError(f"Missing or ambiguous anchored edit in {rel}")
            changed = changed.replace(old.encode(),new.encode())
        path = source/rel
        if path.read_bytes() not in (original, changed):
            raise ValueError(f"Unexpected candidate source changes in {rel}")
        path.write_bytes(changed)
        hashes[str(rel)] = sha(path)
    env = dict(os.environ, CARGO_HOME=str(STAGE/".cargo"), RUSTUP_HOME=str(STAGE/".rustup"),
               RUSTUP_TOOLCHAIN="1.98.1-x86_64-pc-windows-gnu", CARGO_TARGET_DIR=str(WORK/"target"),
               CARGO_BUILD_JOBS="2", PATH=os.pathsep.join([str(STAGE/"dlltool"),str(STAGE/".cargo/bin"),os.environ["PATH"]]))
    subprocess.run([str(tools/"maturin.exe"),"build","--offline","--release","--locked","-i",python,
                    "--out",str(WORK/"wheels")],check=True,cwd=source,env=env)
    wheel, = (WORK/"wheels").glob("*.whl")
    with ZipFile(wheel) as archive:
        archive.extractall(WORK/"site")
    result = subprocess.check_output([python,"-I","-c",
        "import sys;sys.path.insert(0,sys.argv[1]);import taverngym as g;"
        "assert g.build_is_current(sys.argv[2]) and g.game_version()=='37.2.0.258741';print(g.build_info()['source_hash'])",
        str(WORK/"site"), str(source)],text=True).strip()
    if result == BASE:
        raise ValueError("Expected a different build fingerprint")
    receipt = dict(original=BASE, modified=result, changed_sources=hashes, wheel=sha(wheel),
                   library=sha(WORK/"site/taverngym/_core.pyd"), driver=sha(Path(__file__)))
    (WORK/"build.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
