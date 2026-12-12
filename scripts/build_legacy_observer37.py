"""Rebuild the published v1.0.0 observe2 interface in isolation for transfer diagnostics."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from build_cold_start_control import STAGE

REF = Path("E:/TavernGym-runs/policy-research/external-references")
WORK = REF / "old-observe2"
PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/curriculum-37.2/policy-research/legacy-observation-calibration-v1"
REV = "fb61201a557ddd36a411cf44aac51ce4d9b606ce"
INFERENCE_REV = "9b96cf0c8788d8f3f6caf65b1408b11f8fbee3b3"


def run(args, **kw):
    return subprocess.check_output(args, **kw)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old = STAGE/"AutoTavern"
    if run(["git","-C",str(old),"rev-parse",REV+"^{commit}"],text=True).strip()!=REV:
        raise ValueError("Historical base is unavailable")
    patch = run(["git","-C",str(REF/"asd-inference"),"show",
                 INFERENCE_REV+":patches/autotavern-observe2.patch"])
    source=WORK/"source"
    source.mkdir(parents=True,exist_ok=True)
    # Export tracked source at the immutable commit, preserving all original worktrees.
    if not (source/"Cargo.toml").exists():
        buf=run(["git","-C",str(old),"archive","--format=zip",REV])
        with ZipFile(io.BytesIO(buf)) as archive:
            archive.extractall(source)
    if not (source/"crates/taverngym/src/obs2.rs").exists():
        subprocess.run(["git","apply","--check","--whitespace=nowarn","-"],input=patch,cwd=source,check=True)
        subprocess.run(["git","apply","--whitespace=nowarn","-"],input=patch,cwd=source,check=True)
    subprocess.run(["git","apply","--reverse","--check","--whitespace=nowarn","-"],input=patch,cwd=source,check=True)
    env=dict(os.environ,CARGO_HOME=str(STAGE/".cargo"),RUSTUP_HOME=str(STAGE/".rustup"),
        RUSTUP_TOOLCHAIN="1.98.1-x86_64-pc-windows-gnu",CARGO_TARGET_DIR=str(WORK/"target"),
        CARGO_BUILD_JOBS="1",PATH=os.pathsep.join([str(STAGE/"dlltool"),str(STAGE/".cargo/bin"),os.environ["PATH"]]))
    subprocess.run([str(STAGE/".venv/Scripts/maturin.exe"),"build","--release","--locked","--offline",
                    "-i",sys.executable,"--out",str(WORK/"wheels")],cwd=source,env=env,check=True)
    wheel,=(WORK/"wheels").glob("*.whl")
    with ZipFile(wheel) as archive:archive.extractall(WORK/"site")
    code="""import sys,json;sys.path.insert(0,sys.argv[1]);import taverngym as g
assert g.build_is_current(sys.argv[2]) and g.game_version()=='36.6.3.253932'
d=dict(g.layout());assert d['OBS2_FLOATS']==4017 and d['OBS2_CARDS']==447 and g.N_CARDS==3984
print(json.dumps({'engine':g.build_info()['source_hash'],'version':g.game_version(),'blocks':g.obs2_blocks()}))
"""
    meta=json.loads(run([sys.executable,"-I","-c",code,str(WORK/"site"),str(source)]))
    OUT.mkdir(parents=True,exist_ok=True)
    result=dict(base=REV,inference_release=INFERENCE_REV,patch=hashlib.sha256(patch).hexdigest(),
                wheel_file=str(wheel),wheel_sha=sha(wheel),native=meta,driver=sha(Path(__file__)))
    # Wheel packaging timestamps may change across rebuilds. Preserve each build's identity.
    path=OUT/f"build-{sha(wheel)[:12]}.json"
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(path,flush=True)


if __name__=="__main__":main()
