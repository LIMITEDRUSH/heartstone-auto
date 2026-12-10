param([ValidateSet('start','resume','pause','status','worker')] [string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$job = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/runs/stage5-firestone-pilot-v1'
$flag = Join-Path $job 'pause.requested'
$stateFile = Join-Path $job 'state.json'
$python = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'

function Get-Workers {
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pwsh.exe' OR Name='powershell.exe'" |
        Where-Object { $_.ProcessId -ne $PID -and ($_.CommandLine -match '\btrain_stage5_pilot\.py\b' -or
            $_.CommandLine -match 'stage5_pilot\.ps1"?\s+worker\b') }
}

function Show-State {
    $state = if (Test-Path $stateFile) { Get-Content $stateFile -Raw | ConvertFrom-Json }
    [PSCustomObject]@{ Phase=$state.state; Workers=(@(Get-Workers).ProcessId -join ','); PauseRequested=(Test-Path $flag) } | Format-List
    foreach ($arm in 'A','B','C') {
        foreach ($seed in 19001,29003) {
            $file = Join-Path $job "$arm/seed-$seed/progress.json"
            if (Test-Path $file) {
                $p = Get-Content $file -Raw | ConvertFrom-Json
                Write-Output ("{0} {1}: {2}/{3} PPO decisions, {4} AdamW steps" -f $arm,$seed,$p.ppo_decisions,$p.target,$p.optimizer_steps)
            }
        }
    }
}

[IO.Directory]::CreateDirectory($job) | Out-Null
if ($Action -eq 'worker') {
    Set-Location -LiteralPath $project
    if (!(Test-Path "$project/results/curriculum-37.2/stage5-pilot/restore-check.json")) {
        & $python -B -X utf8 -u scripts/train_stage5_pilot.py --probe
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if (!(Test-Path $flag)) {
        & $python -B -X utf8 -u scripts/train_stage5_pilot.py
        exit $LASTEXITCODE
    }
} elseif ($Action -eq 'pause') {
    [IO.File]::WriteAllText($flag,'Pause after the current committed update.')
    Show-State
} elseif ($Action -eq 'status') {
    Show-State
} else {
    if (Test-Path $flag) {
        while (@(Get-Workers).Count) { Start-Sleep -Milliseconds 450 }
        Remove-Item -LiteralPath $flag
    }
    $state = if (Test-Path $stateFile) { Get-Content $stateFile -Raw | ConvertFrom-Json }
    if ($state.state -ne 'complete' -and !@(Get-Workers).Count) {
        $logs = Join-Path $job 'logs'
        [IO.Directory]::CreateDirectory($logs) | Out-Null
        $base = Join-Path $logs ([DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fffffff'))
        Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList @('-NoProfile','-File','scripts/stage5_pilot.ps1','worker') -WorkingDirectory $project -WindowStyle Hidden -RedirectStandardOutput "$base.out" -RedirectStandardError "$base.err" | Out-Null
    }
    Show-State
}
