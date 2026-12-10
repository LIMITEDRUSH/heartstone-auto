param([ValidateSet('start','resume','pause','status')] [string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$jobDir = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/runs/stage2-cold-budget-3m-v1'
$flag = Join-Path $jobDir 'pause.requested'
$statePath = Join-Path $jobDir 'state.json'
$python = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'

function Get-TrainingWorkers {
    @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match '\bscale_stage2_cold\.py\b' })
}
function Show-TrainingStatus {
    $workers = @(Get-TrainingWorkers)
    $state = if (Test-Path -LiteralPath $statePath) { Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json }
    $requested = Test-Path -LiteralPath $flag
    $phase = if ($workers.Count) {
        if ($requested) { 'pausing at next checkpoint' } else { 'running' }
    } elseif ($state.state -eq 'complete') { 'complete' }
    elseif ($requested) { 'paused' } else { 'stopped / ready to resume' }
    Write-Output ("Job: {0}; last recorded phase: {1}; workers: {2}" -f $phase,$state.state,($workers.ProcessId -join ','))
    foreach ($trainSeed in 19001,29003) {
        $file = Join-Path $jobDir "seed-$trainSeed/progress.json"
        if (Test-Path -LiteralPath $file) {
            $progress = Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
            Write-Output ("Seed {0}: {1} / {2} PPO decisions, AdamW step {3}" -f $trainSeed,$progress.ppo_decisions,$progress.target,$progress.optimizer_steps)
        }
    }
}

if ($Action -eq 'pause') {
    [IO.Directory]::CreateDirectory($jobDir) | Out-Null
    [IO.File]::WriteAllText($flag, 'Pause after the current update or evaluation block.')
    Show-TrainingStatus
} elseif ($Action -eq 'status') {
    Show-TrainingStatus
} else {
    [IO.Directory]::CreateDirectory($jobDir) | Out-Null
    $complete = (Test-Path -LiteralPath $statePath) -and ((Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json).state -eq 'complete')
    if (-not $complete) {
        # Keep the marker while a running worker settles, so it cannot exit just
        # after the running check and drop a simultaneous resume request.
        if (Test-Path -LiteralPath $flag) {
            while (@(Get-TrainingWorkers).Count) { Start-Sleep -Milliseconds 400 }
            Remove-Item -LiteralPath $flag
        }
        if (-not @(Get-TrainingWorkers).Count) {
            $logDir = Join-Path $jobDir 'logs'
            [IO.Directory]::CreateDirectory($logDir) | Out-Null
            $logName = Join-Path $logDir ([DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fffffff'))
            Start-Process -FilePath $python -ArgumentList @('-X','utf8','-u','scripts/scale_stage2_cold.py') -WorkingDirectory $project -WindowStyle Hidden -RedirectStandardOutput "$logName.out" -RedirectStandardError "$logName.err" | Out-Null
        }
    }
    Show-TrainingStatus
}
