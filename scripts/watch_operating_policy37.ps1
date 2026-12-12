# Drive the existing resource-aware queue across worker exits on this machine.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot) 'results/curriculum-37.2/policy-research'
$logs = 'E:/TavernGym-runs/policy-research/buy-head-v1'
$mutex = [Threading.Mutex]::new($false, 'Local\TavernGym37ResearchQueueWatch')
try {
    try { $owns = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owns = $true }
    if (-not $owns) { return }
    $since = [DateTime]::UtcNow
    while ($true) {
        if (Test-Path "$logs/pause.requested") { break }
        $failed = Get-ChildItem $logs -Filter '*.err' -File | Where-Object {
            $_.LastWriteTimeUtc -ge $since -and $_.Length -gt 0 -and
            $_.Name -match 'native_menu_exits37|reverse_recruit37|menu_investment37|native_option_values37|midgame_stopping37|menu_purchase_currency37|postpaid_targets37|lobby_specialists37|postpayment_credit37|mature_continuation37|postpayment_ppo37|evaluate_postfee_prefix37|recover_common_prefix37|purchase_horizon37|recruit_pair_goals37|sale_financing37|recover_financing_actions37|normal_market37|routed_market37|routed_payment37|routed_stopping37|market_donor37|routed_timewarp37|owned_card_trades37|timewarp_delegation37|matched_market37|matched_funding37|source_cohort_market37|frozen_market37|corrected-normal|corrected-ordinary' -and
            (Select-String -LiteralPath $_.FullName -SimpleMatch 'Traceback (most recent call last)' -Quiet)
        } | Select-Object -First 1
        if ($failed) { throw "Worker failed. Inspect $($failed.FullName) before restarting the queue watcher." }
        $menu = "$root/native-menu-exits-v1"
        $parents = "$menu/transfer/parents/results.json"
        $transferDone = (Test-Path "$menu/transfer/validation/results.json") -or (Test-Path "$menu/transfer/validation/skipped.json")
        $attributionDone = (Test-Path $parents) -and (
            -not (Get-Content -Raw $parents | ConvertFrom-Json).entry -or (Test-Path "$menu/investment/results.json"))
        $ordinary = "$root/reflector-rules-v2/runs/ordinary"
        $ordinaryDone = (Test-Path "$ordinary/dev-1536/results.json") -and (
            -not (Get-Content "$ordinary/dev-1536/results.json" -Raw | ConvertFrom-Json).qualifies -or (Test-Path "$ordinary/fresh/results.json"))
        $stopping = "$root/midgame-stopping-v1"
        $stoppingDone = ((Test-Path "$stopping/currency-panel/results.json") -and
            ((Test-Path "$stopping/normal/results.json") -or (Test-Path "$stopping/normal/skipped.json"))) -or
            ((Test-Path "$stopping/engineering.json") -and -not (Get-Content "$stopping/engineering.json" -Raw | ConvertFrom-Json).qualifies)
        $postpaid = "$root/postpaid-target-policy-v1"
        $postpaidDone = (Test-Path "$postpaid/normal/results.json") -or (Test-Path "$postpaid/normal/skipped.json") -or
            ((Test-Path "$postpaid/engineering.json") -and -not (Get-Content "$postpaid/engineering.json" -Raw | ConvertFrom-Json).qualifies)
        $newContinuationsDone = -not (@('postpayment-sibling-credit-v1','mature-paid-continuation-v1') | Where-Object {
            (Test-Path "$root/$_/protocol.json") -and -not (Test-Path "$root/$_/results.json")
        })
        $paidPpoDone = -not (Test-Path "$root/postpayment-ppo-v1/protocol.json") -or (Test-Path "$root/postpayment-ppo-v1/development/results.json")
        $purchaseHorizonDone = -not (Test-Path "$root/purchase-horizon-v1/protocol.json") -or (Test-Path "$root/purchase-horizon-v1/results.json")
        $pairSkillDone = -not (Test-Path "$root/recruit-pair-goals-v1/learning-protocol.json") -or (Test-Path "$root/recruit-pair-goals-v1/development/results.json")
        $saleFinance="$root/sale-financed-purchase-v1"
        $saleFinanceDone = -not (Test-Path "$saleFinance/protocol.json") -or (Test-Path "$saleFinance/results.json") -or
            ((Test-Path "$saleFinance/engineering.json") -and -not (Get-Content "$saleFinance/engineering.json" -Raw|ConvertFrom-Json).eligible)
        $marketDone = -not (Test-Path "$root/normal-market-operator-v1/protocol.json") -or (Test-Path "$root/normal-market-operator-v1/results.json")
        $earlyPathsDone = -not (Test-Path "$root/early-path-credit-v1/protocol.json") -or (Test-Path "$root/early-path-credit-v1/results.json")
        $marketFollowupPending = @('normal-market-operator-v1/transfer','normal-market-operator-v1/investment') | Where-Object {
            (Test-Path "$root/$_/protocol.json") -and -not (Test-Path "$root/$_/results.json")
        }
        $routedMarketDone = -not (Test-Path "$root/routed-market-ppo-v1/protocol.json") -or (Test-Path "$root/routed-market-ppo-v1/development/results.json")
        $marketDonorDone = -not (Test-Path "$root/market-donor-continuation-v1/protocol.json") -or (Test-Path "$root/market-donor-continuation-v1/closed.json")
        $routedStoppingDone = -not (Test-Path "$root/routed-stopping-v1/protocol.json") -or (Test-Path "$root/routed-stopping-v1/results.json") -or (Test-Path "$root/routed-stopping-v1/insufficient.json")
        $seasonalDone = -not (Test-Path "$root/routed-timewarp-v1/protocol.json") -or (Test-Path "$root/routed-timewarp-v1/results.json") -or (Test-Path "$root/routed-timewarp-v1/insufficient.json")
        $cardTradesDone = -not (Test-Path "$root/owned-card-trades-v1/protocol.json") -or (Test-Path "$root/owned-card-trades-v1/development/results.json") -or (Test-Path "$root/owned-card-trades-v1/insufficient.json")
        $seasonalChooserDone = -not (Test-Path "$root/learned-timewarp-visits-v1/live/protocol.json") -or (Test-Path "$root/learned-timewarp-visits-v1/live/results.json")
        $frozenMarketDone = -not (Test-Path "$root/repeated-freeze-market-v1/protocol.json") -or (Test-Path "$root/repeated-freeze-market-v1/insufficient.json") -or (Test-Path "$root/repeated-freeze-market-v1/development/results.json")
        $cohortLearningDone = -not (Test-Path "$root/source-cohort-market-v1/learning/protocol.json") -or (Test-Path "$root/source-cohort-market-v1/learning/development/results.json")
        $sourceCohortDone = -not (Test-Path "$root/source-cohort-market-v1/protocol.json") -or (Test-Path "$root/source-cohort-market-v1/results.json")
        $matchedMarketDone = -not (Test-Path "$root/matched-funding-continuation-v2/protocol.json") -or (Test-Path "$root/matched-funding-continuation-v2/assessment/results.json") -or (Test-Path "$root/matched-funding-continuation-v2/insufficient.json")
        if ($transferDone -and $attributionDone -and $ordinaryDone -and $stoppingDone -and $postpaidDone -and $newContinuationsDone -and $paidPpoDone -and $purchaseHorizonDone -and $pairSkillDone -and $saleFinanceDone -and $marketDone -and $earlyPathsDone -and
            -not $marketFollowupPending -and $routedMarketDone -and $marketDonorDone -and $routedStoppingDone -and $seasonalDone -and $cardTradesDone -and $seasonalChooserDone -and $matchedMarketDone -and $sourceCohortDone -and $cohortLearningDone -and $frozenMarketDone -and (Test-Path "$root/lobby-specialists-v1/development/results.json") -and
            (Test-Path "$root/native-option-values-v1/development/results.json") -and
            (Test-Path "$root/reverse-recruit-v1/development/results.json")) { break }
        & "$PSScriptRoot/operating_policy37.ps1" tick
        Start-Sleep -Seconds 30
    }
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
