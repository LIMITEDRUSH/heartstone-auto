param([ValidateSet('status','pause','resume')][string]$Action='status')
$ErrorActionPreference='Stop'
$workspace = Split-Path $PSScriptRoot
$runDir = 'E:/TavernGym-runs/policy-research/buy-head-v1'
$python = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$ledgerDir = Join-Path $workspace 'results/curriculum-37.2/policy-research/buy-head-v1'
$pauseFile = Join-Path $runDir 'pause.requested'
$jobs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -match 'scripts[\\/](train_operating_policy37|evaluate_operating_policy37|train_episodic_recruit_adapter37|train_warband_value37|evaluate_operating_validation37|train_grouped_recruit37|evaluate_grouped_recruit37)\.py(\s|$)'
})
$training = @($jobs | Where-Object { $_.CommandLine -match 'train_operating_policy37\.py\s+(train|resume)\b' })
$evaluating = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_operating_policy37\.py' })
$adapter = @($jobs | Where-Object { $_.CommandLine -match 'train_episodic_recruit_adapter37\.py' })
$adapterDir = Join-Path (Split-Path $ledgerDir) 'episodic-adapter-v1'
$warbandDir = Join-Path (Split-Path $ledgerDir) 'warband-value-v1'
$warband = @($jobs | Where-Object { $_.CommandLine -match 'train_warband_value37\.py' })
$validation = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_operating_validation37\.py' })
$validationDir = Join-Path (Split-Path $ledgerDir) 'validation-development'
$groupDir = Join-Path (Split-Path $ledgerDir) 'grouped-recruit-v1'
$groupWorkers = @($jobs | Where-Object { $_.CommandLine -match 'train_grouped_recruit37\.py' })
$groupEval = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_grouped_recruit37\.py' })
if ($Action -eq 'pause') {
    New-Item -Path $pauseFile -ItemType File -Force | Out-Null
    Write-Output 'Pause requested. Training commits the current update and evaluation completes its current block.'
}
if ($Action -eq 'resume') {
    if (Test-Path -LiteralPath $pauseFile) {Remove-Item -LiteralPath $pauseFile}
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fff')
    $done = @(19001,29003 | Where-Object {
        $progressFile = Join-Path $runDir "$_/progress.json"
        (Test-Path $progressFile) -and ((Get-Content $progressFile -Raw | ConvertFrom-Json).used -eq 250000)
    })
    if (-not $training.Count -and $done.Count -lt 2) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_operating_policy37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/train-$stamp.out" -RedirectStandardError "$runDir/train-$stamp.err"
    }
    $resultFile = Join-Path $ledgerDir 'dev/results.json'
    $finished = (Test-Path $resultFile) -and ((Get-Content $resultFile -Raw | ConvertFrom-Json).PSObject.Properties.Name -contains '250000-29003')
    if (-not $evaluating.Count -and -not $finished) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_operating_policy37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/dev-$stamp.out" -RedirectStandardError "$runDir/dev-$stamp.err"
    }
    if (-not $adapter.Count -and (Test-Path "$adapterDir/protocol.json") -and -not (Test-Path "$adapterDir/completed.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_episodic_recruit_adapter37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/adapter-$stamp.out" -RedirectStandardError "$runDir/adapter-$stamp.err"
    }
    if (-not $warband.Count -and (Test-Path "$warbandDir/protocol.json") -and -not (Test-Path "$warbandDir/completed.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_warband_value37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/warband-$stamp.out" -RedirectStandardError "$runDir/warband-$stamp.err"
    }
    if (-not $groupWorkers.Count -and (Test-Path "$groupDir/native-collector-smoke.json") -and (Test-Path "$adapterDir/completed.json") -and -not (Test-Path "$groupDir/completed.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_grouped_recruit37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/group-$stamp.out" -RedirectStandardError "$runDir/group-$stamp.err"
    }
    if (-not $groupEval.Count -and (Test-Path "$groupDir/weight-19001-50000.json") -and -not (Test-Path "$groupDir/dev/400000-29003/metrics.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_grouped_recruit37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/group-dev-$stamp.out" -RedirectStandardError "$runDir/group-dev-$stamp.err"
    }
    if (-not $validation.Count) {
        foreach ($protocol in (Get-ChildItem -Path "$validationDir/*/protocol.json" -ErrorAction SilentlyContinue)) {
            if (Test-Path (Join-Path $protocol.DirectoryName 'results.json')) { continue }
            $spec = Get-Content $protocol.FullName -Raw | ConvertFrom-Json
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_operating_validation37.py',$spec.kind,$spec.level) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/validation-$stamp.out" -RedirectStandardError "$runDir/validation-$stamp.err"
            break
        }
    }
}
if ($Action -eq 'status') {
    [pscustomobject]@{trainer_pids=@($training | Select-Object -ExpandProperty ProcessId); evaluator_pids=@($evaluating | Select-Object -ExpandProperty ProcessId); adapter_pids=@($adapter | Select-Object -ExpandProperty ProcessId); warband_pids=@($warband | Select-Object -ExpandProperty ProcessId); validation_pids=@($validation | Select-Object -ExpandProperty ProcessId); grouped_pids=@($groupWorkers | Select-Object -ExpandProperty ProcessId); grouped_evaluation_pids=@($groupEval | Select-Object -ExpandProperty ProcessId); pause_requested=(Test-Path $pauseFile)} | ConvertTo-Json -Compress
    foreach ($seed in 19001,29003) {
        $file = Join-Path $runDir "$seed/progress.json"
        if (Test-Path $file) {Get-Content -LiteralPath $file -Raw}
        if (Test-Path "$adapterDir/$seed") {
            Get-ChildItem "$adapterDir/$seed/gen-*.json" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        if (Test-Path "$warbandDir/$seed") {
            Get-ChildItem "$warbandDir/$seed/gen-*.json" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        $groupProgress = Join-Path (Split-Path $runDir) "grouped-recruit-v1/$seed/progress.json"
        if (Test-Path $groupProgress) {Get-Content -LiteralPath $groupProgress -Raw}
    }
    $latest = Get-ChildItem "$runDir/*.err" | Where-Object Length -gt 0 | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if ($latest) {Write-Output "Recorded stderr: $($latest.Name)"; Get-Content -LiteralPath $latest.FullName -Tail 4}
}
