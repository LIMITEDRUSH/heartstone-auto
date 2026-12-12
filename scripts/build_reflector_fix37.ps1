param([string]$OutputRoot='E:/TavernGym-runs/policy-research/engine-reflector-v2')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$old=Join-Path $env:USERPROFILE '.local/share/heartstone-37.2'
$tools=Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a'
$python=Join-Path $old '.venv/Scripts/python.exe'
$source=Join-Path $OutputRoot 'source'
$wheelDir=Join-Path $OutputRoot 'wheels'
$env:CARGO_HOME=Join-Path $tools '.cargo'
$env:RUSTUP_HOME=Join-Path $tools '.rustup'
$env:RUSTUP_TOOLCHAIN='1.98.1-x86_64-pc-windows-gnu'
$env:CARGO_TARGET_DIR=Join-Path $OutputRoot 'target'
$env:CARGO_BUILD_JOBS='2'
$env:PATH="$tools/dlltool;$tools/.cargo/bin;$env:PATH"
$env:TEMP=Join-Path $OutputRoot 'temp'
$env:TMP=$env:TEMP
New-Item -ItemType Directory -Force $source,$wheelDir,$env:TEMP | Out-Null
@'
import hashlib, shutil, sys
from pathlib import Path
import taverngym as gym
base, dest = map(Path,sys.argv[1:])
assert gym.source_hash(base) == gym.build_info()["source_hash"] == "6c2afe6701810e7c"
for name in ("Cargo.toml","Cargo.lock","rust-toolchain.toml","pyproject.toml","README.md","LICENSE","NOTICE"):
    shutil.copy2(base/name,dest/name)
for name in ("crates","python"):
    shutil.copytree(base/name,dest/name,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.pyd","*.pyc","__pycache__"))
assert gym.source_hash(dest) == gym.source_hash(base)
src = dest/"crates/taverngym/src/content/new372_d.rs"
raw = src.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "6576972bc3ac1e3dcaec92b984578fe642ca4058d6e264182c9745ca83b0e0bb"
before=b"c.you_cast(me.side, *card, *data, left, *opt);"
assert raw.count(before)==1
src.write_bytes(raw.replace(before,b"c.cast_spell(me.side, *card, *data, left, *opt);"))
print("native source",gym.source_hash(base),"->",gym.source_hash(dest),flush=True)
'@ | & $python - "$old/alternative" $source
Push-Location $source
try {
    & "$old/.venv/Scripts/maturin.exe" build --offline --release --locked -i $python --out $wheelDir
} finally { Pop-Location }
@'
import sys,zipfile
from pathlib import Path
root=Path(sys.argv[1])
wheel,=list((root/"wheels").glob("*.whl"))
with zipfile.ZipFile(wheel) as package: package.extractall(root/"site")
sys.path.insert(0,str(root/"site"))
import taverngym
assert taverngym.build_is_current(root/"source")
print(wheel.name,taverngym.build_info(),flush=True)
'@ | & $python - $OutputRoot
