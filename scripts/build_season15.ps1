param(
    [string]$Runtime = "$env:USERPROFILE/.local/share/heartstone-37.2",
    [string]$Toolchain = "$env:USERPROFILE/.local/share/heartstone-stage-a",
    [ValidateSet('Prepare','RustTests','Wheel','PythonTests')][string]$Step = 'Prepare'
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$project = Split-Path -Parent $PSScriptRoot
$source = Join-Path $Runtime 'alternative'
$inputs = Join-Path $Runtime 'inputs'
$python = Join-Path $Runtime '.venv/Scripts/python.exe'
$base = '1bdf5fdf4e54d0031643bf4976310bda8474dc67'
$patch = Join-Path $project 'simulator/37.2/gameplay.patch'
if ($Step -eq 'Prepare') {
    New-Item -Force -ItemType Directory $inputs | Out-Null
    if (!(Test-Path $source)) {
        git clone --branch blizzard-37.2-overlay https://github.com/take610/FreshTavern.git $source
        git -C $source switch --detach $base
    }
    if (!(Test-Path $python)) { uv venv --python 3.13 (Join-Path $Runtime '.venv') }
    uv pip install --python $python numpy pytest 'maturin==1.16.0'
    $downloads = @(
        @('258741-en.json','https://api.hearthstonejson.com/v1/258741/enUS/cards.json','10C1E5F8C1568827EAEA8E4FCED1D207B3C1129AE84E0063A1BF8C4A3BDD7900'),
        @('258741-zh.json','https://api.hearthstonejson.com/v1/258741/zhCN/cards.json','CF97273572715D37F0485ED98E621B1A358CB0489DFCE56DE8D19DED86A3F79E'),
        @('CardDefs.Bacon.xml','https://raw.githubusercontent.com/HearthSim/hsdata/79371753e30aaeddf9d8bc33303813144bfc49ef/CardDefs.Bacon.xml','839B37F3DEF60AEF61380394DF2ADA5D9731D3D15335F3ADC3180955A5B6FE07')
    )
    foreach ($entry in $downloads) {
        $file = Join-Path $inputs $entry[0]
        if (!(Test-Path $file)) { Invoke-WebRequest $entry[1] -OutFile $file }
        if ((Get-FileHash $file).Hash -ne $entry[2]) { throw "Client data checksum mismatch at $file" }
    }
    $PSNativeCommandUseErrorActionPreference = $false
    git -C $source apply --reverse --check --ignore-space-change $patch 2>$null
    $alreadyApplied = $LASTEXITCODE -eq 0
    $PSNativeCommandUseErrorActionPreference = $true
    if (!$alreadyApplied) {
        if ((git -C $source rev-parse HEAD) -ne $base -or (git -C $source status --porcelain)) {
            throw 'Use a fresh Runtime directory for a clean checkout of the pinned source.'
        }
        & $python -X utf8 "$PSScriptRoot/season15_data.py" $source $inputs
        git -C $source apply --ignore-space-change $patch
    } else {
        & $python -X utf8 "$PSScriptRoot/season15_data.py" $source $inputs
    }
    return
}
$env:CARGO_HOME = Join-Path $Toolchain '.cargo'
$env:RUSTUP_HOME = Join-Path $Toolchain '.rustup'
$env:RUSTUP_TOOLCHAIN = '1.98.1-x86_64-pc-windows-gnu'
$env:CARGO_TARGET_DIR = Join-Path $Runtime 'target'
$env:PATH = "$Toolchain/dlltool;$Toolchain/.cargo/bin;$env:PATH"
$env:CARGO_PROFILE_TEST_DEBUG = '0'
$env:CARGO_PROFILE_DEV_DEBUG = '0'
Push-Location $source
try {
    switch ($Step) {
        RustTests { cargo test --locked -p taverngym --no-fail-fast }
        Wheel {
            $wheels = Join-Path $Runtime 'wheels'
            & "$Runtime/.venv/Scripts/maturin.exe" build --release --locked -i $python --out $wheels
            $wheel = Get-ChildItem $wheels -Filter 'taverngym-*-win_amd64.whl' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
            uv pip install --python $python --reinstall-package taverngym --no-deps $wheel.FullName
            & $python -c "import sys,taverngym as t; assert t.build_is_current(sys.argv[1]); print(t.game_version(),t.server_rules_version(),t.build_info()['source_hash'])" $source
        }
        PythonTests {
            # Load the installed extension; the source package needs its checkout for tests on fixtures.
            $native = & $python -c 'from taverngym import _core; print(_core.__file__)'
            Copy-Item -LiteralPath $native -Destination "$source/python/taverngym" -Force
            $env:PYTHONUTF8 = '1'
            & $python -m pytest tests -q
        }
    }
} finally { Pop-Location }
