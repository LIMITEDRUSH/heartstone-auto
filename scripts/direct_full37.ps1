param([ValidateSet('start','resume','pause','status','worker')] [string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$run = Join-Path $env:USERPROFILE '.local/share/heartstone-37.2/runs/direct-full-from-zero-v1'
$flag = Join-Path $run 'pause.requested'
$python = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$stateFile = Join-Path $run 'supervision.json'

function Read-JsonFile($path) {
    if (Test-Path -LiteralPath $path) { Get-Content -Raw -LiteralPath $path | ConvertFrom-Json }
}
function Set-Phase($phase, $target, $detail) {
    $data = [ordered]@{phase=$phase; target=$target; detail=$detail; utc=[DateTime]::UtcNow.ToString('o'); pid=$PID}
    $tmp = "$stateFile.partial"
    [IO.File]::WriteAllText($tmp, (ConvertTo-Json $data))
    if (Test-Path -LiteralPath $stateFile) { [IO.File]::Replace($tmp, $stateFile, "$stateFile.previous") }
    else { [IO.File]::Move($tmp, $stateFile) }
}
function Get-Workers {
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pwsh.exe' OR Name='powershell.exe'" |
        Where-Object { $_.ProcessId -ne $PID -and ($_.CommandLine -match '\b(train_direct_full37|evaluate_direct_full37)\.py\b' -or
            $_.CommandLine -match 'direct_full37\.ps1"?\s+worker\b') }
}
function Show-State {
    $state = Read-JsonFile $stateFile
    [PSCustomObject]@{Phase=$state.phase; Target=$state.target; Detail=$state.detail; PauseRequested=(Test-Path $flag); Workers=(@(Get-Workers).ProcessId -join ',')} | Format-List
    foreach ($seed in 19001,29003) {
        $p = Read-JsonFile (Join-Path $run "seed-$seed/progress.json")
        if ($p) { Write-Output ("Seed {0}: {1:N0} cumulative effective PPO decisions" -f $seed,$p.ppo_decisions) }
    }
}
function Invoke-Child([string[]]$ChildArgs) {
    & $python -B -X utf8 -u @ChildArgs
    if ($LASTEXITCODE -ne 0 -and !(Test-Path -LiteralPath $flag)) {
        throw "Worker exit $LASTEXITCODE while running $($ChildArgs -join ' ')"
    }
}
function Reached-Budget($target) {
    foreach ($seed in 19001,29003) {
        $p = Read-JsonFile (Join-Path $run "seed-$seed/progress.json")
        if (!$p -or $p.ppo_decisions -lt $target) { return $false }
    }
    return $true
}

[IO.Directory]::CreateDirectory($run) | Out-Null
if ($Action -eq 'worker') {
    Set-Location -LiteralPath $project
    $lock = [IO.File]::Open((Join-Path $run 'supervisor.lock'),'OpenOrCreate','ReadWrite','None')
    $budget = 0
    try {
        foreach ($budget in 10000,300000,1000000,3000000,6000000) {
            if (Test-Path -LiteralPath $flag) { break }
            if (!(Reached-Budget $budget)) {
                Set-Phase 'training' $budget 'Both seeds, one GPU'
                Invoke-Child @('scripts/train_direct_full37.py','--through-decisions',"$budget")
                if (Test-Path -LiteralPath $flag) { break }
                if (!(Reached-Budget $budget)) { throw "Missing committed training progress at $budget" }
            }
            Set-Phase 'protecting' $budget 'Verifying independent checkpoint backup bytes'
            Invoke-Child @('scripts/protect_direct_full37.py','backup','--budget',"$budget")
            if (Test-Path -LiteralPath $flag) { break }
            if ($budget -ge 1000000) {
                Set-Phase 'evaluating' $budget 'Paired script and Firestone validation fields'
                Invoke-Child @('scripts/evaluate_direct_full37.py','run','--budget',"$budget")
                if (Test-Path -LiteralPath $flag) { break }
                $report = Read-JsonFile (Join-Path $project "results/curriculum-37.2/direct-full-from-zero/evaluation-paired-$budget.json")
                if ($report.cumulative_decisions -ne $budget -or !$report.fields.script -or !$report.fields.validation) {
                    throw "Missing paired fields for $budget"
                }
                Set-Phase 'verifying' $budget 'Recomputing raw scores and checkpoint lineage'
                Invoke-Child @('scripts/verify_direct_full37_results.py','--budget',"$budget")
                Invoke-Child @('scripts/report_direct_full37.py','--through',"$budget")
            }
        }
        if (Test-Path -LiteralPath $flag) { Set-Phase 'paused' $budget 'Checkpoints and completed evaluation blocks retained' }
        else { Set-Phase 'complete' $budget 'Both seeds finished all three paired comparisons' }
    } catch {
        Set-Phase 'interrupted' $budget ([string]$_)
        throw
    } finally { $lock.Dispose() }
} elseif ($Action -eq 'pause') {
    [IO.File]::WriteAllText($flag,'Pause at the next complete update or evaluation block.')
    Show-State
} elseif ($Action -eq 'status') {
    Show-State
} else {
    if (Test-Path -LiteralPath $flag) {
        while (@(Get-Workers).Count) { Start-Sleep -Milliseconds 500 }
        Remove-Item -LiteralPath $flag
    }
    if ((Read-JsonFile $stateFile).phase -ne 'complete' -and !@(Get-Workers).Count) {
        $logs = Join-Path $run 'logs'
        [IO.Directory]::CreateDirectory($logs) | Out-Null
        $base = Join-Path $logs ([DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fffffff'))
        Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList @('-NoProfile','-File','scripts/direct_full37.ps1','worker') -WorkingDirectory $project -WindowStyle Hidden -RedirectStandardOutput "$base.out" -RedirectStandardError "$base.err" | Out-Null
    }
    Show-State
}
