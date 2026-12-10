param(
    [ValidateSet('Prepare','Regression','Wheel','Verify','PythonTests')][string]$Step = 'Prepare',
    [string]$Frozen = "$env:USERPROFILE/.local/share/heartstone-37.2",
    [string]$Candidate = "$env:USERPROFILE/.local/share/heartstone-37.2/firestone-dec05/engine-966",
    [string]$Toolchain = "$env:USERPROFILE/.local/share/heartstone-stage-a"
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $Frozen '.venv/Scripts/python.exe'
$original = Join-Path $Frozen 'alternative'
$source = Join-Path $Candidate 'source'
$site = Join-Path $Candidate 'site'
$patchFile = Join-Path $project 'simulator/37.2/firestone-dec05-966.patch'
$oldHash = '6c2afe6701810e7c'
$candidatePath = [IO.Path]::GetFullPath($Candidate).TrimEnd([IO.Path]::DirectorySeparatorChar)
$frozenPath = [IO.Path]::GetFullPath($Frozen).TrimEnd([IO.Path]::DirectorySeparatorChar)
if ($candidatePath -eq $frozenPath) { throw 'Use a dedicated candidate directory' }
foreach ($reservedDir in @('alternative','.venv','wheels','target')) {
    $reservedPath = Join-Path $frozenPath $reservedDir
    if ($candidatePath -eq $reservedPath -or $candidatePath.StartsWith(
            $reservedPath + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Candidate overlaps the frozen installation'
    }
}
& $python -I -c 'import sys,taverngym as g; assert g.build_info()["source_hash"]==sys.argv[2] and g.build_is_current(sys.argv[1])' $original $oldHash
if ($Step -eq 'Prepare') {
    if (!(Test-Path $source)) {
        & $python -I -c 'import shutil,sys; shutil.copytree(sys.argv[1],sys.argv[2],ignore=shutil.ignore_patterns(".git","target","*.pyd","*.pyc","__pycache__",".pytest_cache"))' $original $source
    }
    $PSNativeCommandUseErrorActionPreference = $false
    git -C $source apply --reverse --check --whitespace=nowarn $patchFile 2>$null
    $alreadyPatched = $LASTEXITCODE -eq 0
    $PSNativeCommandUseErrorActionPreference = $true
    if (!$alreadyPatched) {
        & $python -I -c 'import sys,taverngym as g; assert g.build_is_current(sys.argv[1])' $source
        git -C $source apply --check --whitespace=nowarn $patchFile
        git -C $source apply --whitespace=nowarn $patchFile
    }
    & $python -I -c 'import sys,taverngym as g; assert g.source_hash(sys.argv[1])=="9c922eea7412b96a"' $source
    return
}
$env:CARGO_HOME = Join-Path $Toolchain '.cargo'
$env:RUSTUP_HOME = Join-Path $Toolchain '.rustup'
$env:RUSTUP_TOOLCHAIN = '1.98.1-x86_64-pc-windows-gnu'
$env:CARGO_TARGET_DIR = Join-Path $Candidate 'target'
$env:PATH = "$Toolchain/dlltool;$Toolchain/.cargo/bin;$env:PATH"
$env:CARGO_PROFILE_TEST_DEBUG = '0'
$env:CARGO_PROFILE_DEV_DEBUG = '0'
Push-Location $source
try {
    switch ($Step) {
        Regression {
            cargo test --locked --offline -p taverngym --no-fail-fast
        }
        Wheel {
            $wheels = Join-Path $Candidate 'wheels'
            & "$Frozen/.venv/Scripts/maturin.exe" build --offline --locked --release -i $python --out $wheels
            $artifacts = @(Get-ChildItem -LiteralPath $wheels -Filter 'taverngym-*-win_amd64.whl')
            if ($artifacts.Count -ne 1) { throw 'Expected exactly one candidate wheel' }
            & $python -I -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' $artifacts[0].FullName $site
        }
        Verify {
            & $python -I -c 'import sys; sys.path.insert(0,sys.argv[1]); import taverngym as g; assert g.game_version()=="37.2.0.258741" and g.build_is_current(sys.argv[2]) and not g.build_is_current(sys.argv[3]) and g.build_info()["source_hash"]!=sys.argv[4]; print(g.build_info())' $site $source $original $oldHash
        }
        PythonTests {
            # A release fixture reads the pinned preview table with git show.
            Copy-Item -LiteralPath "$site/taverngym/_core.pyd" -Destination "$source/python/taverngym/_core.pyd" -Force
            $savedGitDir = $env:GIT_DIR
            try {
                $env:GIT_DIR = Join-Path $original '.git'
                $env:PYTHONUTF8 = '1'
                & $python -B -m pytest tests -q
            } finally { $env:GIT_DIR = $savedGitDir }
        }
    }
} finally { Pop-Location }
