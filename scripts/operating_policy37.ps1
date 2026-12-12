param([ValidateSet('status','pause','resume','tick')][string]$Action='status')
$ErrorActionPreference='Stop'
$workspace = Split-Path $PSScriptRoot
$runDir = 'E:/TavernGym-runs/policy-research/buy-head-v1'
$python = Join-Path $env:USERPROFILE '.local/share/heartstone-stage-a/.venv/Scripts/python.exe'
$ledgerDir = Join-Path $workspace 'results/curriculum-37.2/policy-research/buy-head-v1'
$pauseFile = Join-Path $runDir 'pause.requested'
$dispatchMutex = $null
if ($Action -in 'resume','tick') {
    $dispatchMutex = [Threading.Mutex]::new($false,'Local\TavernGym37PolicyResearchDispatch')
    try { $entered = $dispatchMutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $entered = $true }
    if (-not $entered) { $dispatchMutex.Dispose(); return }
}
try {
if ($Action -eq 'tick' -and (Test-Path -LiteralPath $pauseFile)) {return}
$jobs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_(early_investment_suffix|prompt_completion|sequential_payment|gem_economy|sustained_investment)37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]learn_paid_hand_exchange37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_native_first_prefix37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_paid_contenders37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]measure_recurring_recipient37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_recurring_recipient37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]evaluate_native_economic_transfer37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](prepare|train|evaluate)_native_iql37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_native_round_options37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](collect|train|evaluate)_native_option_values37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_native_menu_exits37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]transfer_native_menu_exits37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]check_menu_investment37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](collect|fit|evaluate)_midgame_stopping37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|fit|evaluate)_postpaid_targets37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_lobby_specialists37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_routed_market37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]test_routed_payment37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]continue_market_donor37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]learn_routed_stopping37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]check_routed_timewarp37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_owned_card_trades37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]evaluate_timewarp_delegation37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](?:(train|assess)_matched_market37|run_matched_funding37)\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_source_cohort_market37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_source_cohort_market37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](?:train|evaluate)_frozen_market37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]measure_postpayment_credit37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_mature_continuation37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate|parallel)_postpayment_ppo37\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](prepare|learn)_purchase_horizon37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_recruit_pair_goals37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]learn_sale_financing37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](recover_common_prefix37|recover_financing_actions37|transfer_normal_market37|check_normal_market_operator37|measure_early_recruit_paths37|evaluate_postfee_prefix37)\.py(?:"|\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]check_menu_purchase_currency37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](prepare|train|evaluate)_reverse_recruit37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]check_round_route_repeatability37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_native_order37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]((continue|evaluate)_reflector_rules37|evaluate_corrected_parents37)\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_recorded_operations37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]replicate_locked_recruit37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_crown_target37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]continue_compact_native37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](fit_paired_investment37|trace_compact_deployments37|trace_compact_endpoint37|measure_endpoint_payment_value37)\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_adaptive_rosters37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_stratified_recruit37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]probe_compact_investment37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]evaluate_compact_native37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_contextual_shop37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](?:prepare_compact_recruit|distill_compact_recruit|train_compact_native)37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](?:learn|evaluate)_sequential_recruit37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_consequence_policy37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_recruit_consequences37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](?:train|evaluate)_asymmetric_baseline37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_private_critic37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]calibrate_legacy_observer37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]evaluate_legacy_operations37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]evaluate_locked_operations37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_survival_credit37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_paid_shop_redraw37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_survival_splitting37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]measure_outcome_batch37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]trace_native_recruit_health37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]trace_recurrent_operations37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_serial_rivals37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_rival_persistence37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_recruit_mode37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](?:train|continue)_public_standing_ppo37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_public_standings37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_golden_investment_order37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_recorded_strength_course37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_shop_carry37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_round_memory_ppo37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_spell_allocation37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_recruit_decoding37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](collect|train|evaluate)_goal_recruit37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](qualify|train|evaluate)_matched_return37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]qualify_inherited_warbands37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](qualify_final_duels37|train_final_duel37|evaluate_final_duel37|train_recruit_triggers37)\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_recruit_advantages37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]learn_recruit_round_growth37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_growth_replacements37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](prepare|train|evaluate)_native_action_returns37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_hero_operations37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](learn_native_play_effects37|train_effect_operations37|evaluate_effect_operations37)\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](train|evaluate)_timewarp_bundles37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_combat_equity37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_recruit_sequence37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_observed_acquisitions37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/]train_reachable_warbands37\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](qualify_three_rival_course37|train_three_rival_course37|evaluate_three_rival_course37)\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](prepare_trajectory_preferences37|train_trajectory_preferences37|evaluate_trajectory_preferences37|partition_residual_operations37)\.py(\s|$)') {return $true}
    if ($_.CommandLine -match 'scripts[\\/](compare_recorded_end37|train_deferred_economy37|evaluate_deferred_economy37|check_midgame_investment37|qualify_winning_starts37|train_warband_patterns37|evaluate_warband_patterns37|check_mixed_table_coverage37)\.py(\s|$)') {return $true}
    $_.CommandLine -match 'scripts[\\/](train_operating_policy37|evaluate_operating_policy37|train_episodic_recruit_adapter37|train_warband_value37|evaluate_operating_validation37|train_grouped_recruit37|evaluate_grouped_recruit37|diagnose_operating_components37|train_recruit_field_mix37|evaluate_field_mix_validation37|train_investment_gate37|train_recruit_turn_options37|train_shop_targets37|train_turn_credit37|diagnose_recruit_undo37|train_full_board37|train_late_conversion37|train_anchored_recruit37|evaluate_operating_donor37|train_peer_recruit37|resume_peer_recruit37|measure_donor_investment37|measure_purchase_investment37|evaluate_peer_recruit37|train_timewarp_choices37|evaluate_timewarp_choices37|train_opening_economy37|evaluate_opening_economy37|train_high_tier_suffix37|evaluate_high_tier_suffix37|train_sale_combat37|evaluate_sale_combat37|recheck_peer_progress37|train_hand_cycle37|train_economic_residual37|train_economic_stages37|evaluate_economic_stages37|compare_economic_components37|check_postinvestment_policy37|evaluate_native_tech_trades37|evaluate_economic_residual37|evaluate_hand_cycle37)\.py(\s|$)'
})
$training = @($jobs | Where-Object { $_.CommandLine -match 'train_operating_policy37\.py\s+(train|resume)\b' })
$evaluating = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_operating_policy37\.py' })
$adapter = @($jobs | Where-Object { $_.CommandLine -match 'train_episodic_recruit_adapter37\.py' })
$adapterDir = Join-Path (Split-Path $ledgerDir) 'episodic-adapter-v1'
$warbandDir = Join-Path (Split-Path $ledgerDir) 'warband-value-v1'
$warband = @($jobs | Where-Object { $_.CommandLine -match 'train_warband_value37\.py' })
$validation = @($jobs | Where-Object { $_.CommandLine -match '(evaluate_operating_validation37|evaluate_field_mix_validation37|evaluate_peer_recruit37|evaluate_timewarp_choices37|evaluate_opening_economy37|evaluate_high_tier_suffix37|recheck_peer_progress37|evaluate_economic_stages37|compare_economic_components37|check_postinvestment_policy37|evaluate_native_tech_trades37|evaluate_economic_residual37|evaluate_hand_cycle37)\.py' })
$validationDir = Join-Path (Split-Path $ledgerDir) 'validation-development'
$fieldCalibration = Join-Path (Split-Path $ledgerDir) 'recorded-close-v1/matched-field'
$validation += @($jobs | Where-Object { $_.CommandLine -match '(compare_recorded_end37|evaluate_deferred_economy37|check_midgame_investment37)\.py' })
$midgameDir = Join-Path (Split-Path $ledgerDir) 'midgame-investment-v1'
$winningDir = Join-Path (Split-Path $ledgerDir) 'winning-starts-v1'
$winningJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_winning_starts37\.py' })
$validation += @($winningJobs | Where-Object { $_.CommandLine -match '\.py\s+evaluate\b' })
$validation += @($jobs | Where-Object { $_.CommandLine -match 'evaluate_warband_patterns37\.py' })
$validation += @($jobs | Where-Object { $_.CommandLine -match 'check_mixed_table_coverage37\.py' })
$mixedTableDir = Join-Path (Split-Path $ledgerDir) 'mixed-table-v1'
$trajectoryDir = Join-Path (Split-Path $ledgerDir) 'trajectory-preferences-v1'
$trajectoryData = @($jobs | Where-Object { $_.CommandLine -match 'prepare_trajectory_preferences37\.py' })
$trajectoryFit = @($jobs | Where-Object { $_.CommandLine -match 'train_trajectory_preferences37\.py' })
$phaseJobs = @($jobs | Where-Object { $_.CommandLine -match 'partition_residual_operations37\.py' })
$phaseDir = Join-Path (Split-Path $ledgerDir) 'residual-investment-phases-v1'
$validation += @($jobs | Where-Object { $_.CommandLine -match '(train_trajectory_preferences37|evaluate_trajectory_preferences37)\.py' })
$deferredDir = Join-Path (Split-Path $ledgerDir) 'deferred-economy-v1'
$deferredJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_deferred_economy37\.py' })
$patternDir = Join-Path (Split-Path $ledgerDir) 'warband-patterns-v1'
$patternJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_warband_patterns37\.py' })
$groupDir = Join-Path (Split-Path $ledgerDir) 'grouped-recruit-v1'
$groupWorkers = @($jobs | Where-Object { $_.CommandLine -match 'train_grouped_recruit37\.py' })
$groupEval = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_grouped_recruit37\.py' })
$components = @($jobs | Where-Object { $_.CommandLine -match 'diagnose_operating_components37\.py' })
$mixDir = Join-Path (Split-Path $ledgerDir) 'field-mix-v1'
$mix = @($jobs | Where-Object { $_.CommandLine -match 'train_recruit_field_mix37\.py' })
$investDir = Join-Path (Split-Path $ledgerDir) 'investment-gate-v1'
$invest = @($jobs | Where-Object { $_.CommandLine -match 'train_investment_gate37\.py' })
$turnDir = Join-Path (Split-Path $ledgerDir) 'turn-options-v1'
$turnJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_recruit_turn_options37\.py' })
$shopDir = Join-Path (Split-Path $ledgerDir) 'shop-target-v1'
$shopJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_shop_targets37\.py' })
$creditDir = Join-Path (Split-Path $ledgerDir) 'turn-credit-v1'
$creditJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_turn_credit37\.py' })
$undoDir = Join-Path (Split-Path $ledgerDir) 'undo-diagnostic-v1'
$undoJobs = @($jobs | Where-Object { $_.CommandLine -match 'diagnose_recruit_undo37\.py' })
$fullBoardDir = Join-Path (Split-Path $ledgerDir) 'full-board-v1'
$fullBoardJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_full_board37\.py' })
$lateDir = Join-Path (Split-Path $ledgerDir) 'late-conversion-v1'
$lateJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_late_conversion37\.py' })
$timewarpDir = Join-Path (Split-Path $ledgerDir) 'timewarp-choice-v1'
$timewarpJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_timewarp_choices37\.py' })
$economyDir = Join-Path (Split-Path $ledgerDir) 'opening-economy-v1'
$economyJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_opening_economy37\.py' })
$cycleDir = Join-Path (Split-Path $ledgerDir) 'hand-cycle-v1'
$cycleJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_hand_cycle37\.py' })
$stageDir = Join-Path (Split-Path $ledgerDir) 'economic-stages-v1'
$stageJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_economic_stages37\.py' })
$residualDir = Join-Path (Split-Path $ledgerDir) 'economic-residual-v1'
$equityDir = Join-Path (Split-Path $ledgerDir) 'combat-equity-ppo-v1'
$equityJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_combat_equity37\.py' })
$sequenceDir = Join-Path (Split-Path $ledgerDir) 'operation-sequence-v1'
$sequenceJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_recruit_sequence37\.py' })
$threeDir = Join-Path (Split-Path $ledgerDir) 'three-rival-course-v1'
$threeCoverage = @($jobs | Where-Object { $_.CommandLine -match 'qualify_three_rival_course37\.py' })
$threeJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_three_rival_course37\.py' })
$threeFresh = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_three_rival_course37\.py' })
$acquisitionDir = Join-Path (Split-Path $ledgerDir) 'observed-acquisitions-v1/native'
$acquisitionJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_observed_acquisitions37\.py' })
$reachableDir = Join-Path (Split-Path $ledgerDir) 'reachable-warband-archive-v1'
$goalDir = Join-Path (Split-Path $ledgerDir) 'goal-conditioned-recruit-v1'
$goalJobs = @($jobs | Where-Object { $_.CommandLine -match '(collect|train|evaluate)_goal_recruit37\.py' })
$matchedDir = Join-Path (Split-Path $ledgerDir) 'matched-return-ppo-v1'
$matchedJobs = @($jobs | Where-Object { $_.CommandLine -match '(qualify|train)_matched_return37\.py' })
$matchedEval = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_matched_return37\.py' })
$inheritedDir = Join-Path (Split-Path $ledgerDir) 'inherited-warband-course-v1'
$inheritedJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_inherited_warbands37\.py' })
$duelDir = Join-Path (Split-Path $ledgerDir) 'final-duel-course-v1'
$duelJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_final_duels37\.py' })
$duelFit = @($jobs | Where-Object { $_.CommandLine -match 'train_final_duel37\.py' })
$duelEval = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_final_duel37\.py' })
$triggerDir = Join-Path (Split-Path $ledgerDir) 'recruit-trigger-cycles-v1'
$decoderDir = Join-Path (Split-Path $ledgerDir) 'recruit-intent-decoder-v1'
$spellDir = Join-Path (Split-Path $ledgerDir) 'spell-allocation-v1'
$memoryDir = Join-Path (Split-Path $ledgerDir) 'round-memory-ppo-v1'
$carryDir = Join-Path (Split-Path $ledgerDir) 'shop-carry-iteration-v1'
$goldenDir = Join-Path (Split-Path $ledgerDir) 'golden-investment-order-v1'
$standingDir = Join-Path (Split-Path $ledgerDir) 'public-standing-value-v1'
$modeDir = Join-Path (Split-Path $ledgerDir) 'correlated-recruit-modes-v1'
$rivalDir = Join-Path (Split-Path $ledgerDir) 'rival-persistence-v1'
$survivalDir = Join-Path (Split-Path $ledgerDir) 'survival-splitting-v1'
$survivalJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_survival_splitting37\.py' })
$outcomeDir = Join-Path (Split-Path $ledgerDir) 'outcome-batch-support-v1'
$outcomeJobs = @($jobs | Where-Object { $_.CommandLine -match 'measure_outcome_batch37\.py' })
$usageDir = Join-Path (Split-Path $ledgerDir) 'recurrent-payment-utilization-v1'
$usageJobs = @($jobs | Where-Object { $_.CommandLine -match 'trace_recurrent_operations37\.py' })
$serialDir = Join-Path (Split-Path $ledgerDir) 'serial-rivals-ppo-v1'
$serialJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_serial_rivals37\.py' })
$rivalJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_rival_persistence37\.py' })
$modeJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_recruit_mode37\.py' })
$healthDir = Join-Path (Split-Path $ledgerDir) 'recruit-health-evidence-v1'
$healthJobs = @($jobs | Where-Object { $_.CommandLine -match 'trace_native_recruit_health37\.py' })
$survivalCreditDir = Join-Path (Split-Path $ledgerDir) 'survival-credit-ppo-v1'
$legacyDir = Join-Path (Split-Path $ledgerDir) 'legacy-operation-transfer-v1'
$legacyJobs = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_legacy_operations37\.py' })
$legacyCalDir = Join-Path (Split-Path $ledgerDir) 'legacy-observation-calibration-v1'
$legacyCalJobs = @($jobs | Where-Object { $_.CommandLine -match 'calibrate_legacy_observer37\.py' })
$centralDir = Join-Path (Split-Path $ledgerDir) 'central-critic-qualification-v1'
$centralJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_private_critic37\.py' })
$asymmetricDir = Join-Path (Split-Path $ledgerDir) 'asymmetric-baseline-ppo-v1'
$asymmetricJobs = @($jobs | Where-Object { $_.CommandLine -match '(?:train|evaluate)_asymmetric_baseline37\.py' })
$consequenceDir = Join-Path (Split-Path $ledgerDir) 'recruit-consequence-pretraining-v1'
$consequenceJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_recruit_consequences37\.py' })
$consequencePpoDir = Join-Path (Split-Path $ledgerDir) 'consequence-encoder-ppo-v1'
$consequencePpoJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_consequence_policy37\.py' })
$sequenceImproveDir = Join-Path (Split-Path $ledgerDir) 'sequential-recruit-improvement-v1'
$sequenceFitJobs = @($jobs | Where-Object { $_.CommandLine -match 'learn_sequential_recruit37\.py' })
$sequenceEvalJobs = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_sequential_recruit37\.py' })
$compactDir = Join-Path (Split-Path $ledgerDir) 'compact-full-recruit-v1'
$compactJobs = @($jobs | Where-Object { $_.CommandLine -match '(?:prepare_compact_recruit|distill_compact_recruit|train_compact_native)37\.py' })
$contextShopDir = Join-Path (Split-Path $ledgerDir) 'contextual-shop-policy-v1'
$contextShopJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_contextual_shop37\.py' })
$compactEvalJobs = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_compact_native37\.py' })
$lockedRecruitJobs = @($jobs | Where-Object { $_.CommandLine -match 'replicate_locked_recruit37\.py' })
$compactProbeDir = Join-Path (Split-Path $ledgerDir) 'compact-payment-probe-v1'
$compactProbeJobs = @($jobs | Where-Object { $_.CommandLine -match 'probe_compact_investment37\.py' })
$stratifiedDir = Join-Path (Split-Path $ledgerDir) 'stratified-recruit-ppo-v1'
$stratifiedJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_stratified_recruit37\.py' })
$pairedFitDir = Join-Path (Split-Path $ledgerDir) 'paired-investment-returns-v1'
$compactLongDir = Join-Path (Split-Path $ledgerDir) 'compact-long-recruit-v1'
$correctedDir = Join-Path (Split-Path $ledgerDir) 'reflector-rules-v2'
$moveStudy = Join-Path (Split-Path $ledgerDir) 'compact-move-allowance-v1'
$orderDir = Join-Path (Split-Path $ledgerDir) 'native-order-ppo-v1'
$earlyDir = Join-Path (Split-Path $ledgerDir) 'early-investment-suffix-v1'
$earlyWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_early_investment_suffix37\.py')
$promptDir = Join-Path (Split-Path $ledgerDir) 'prompt-completion-v1'
$promptWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_prompt_completion37\.py')
$paymentDir = Join-Path (Split-Path $ledgerDir) 'sequential-payment-v1'
$paymentWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_sequential_payment37\.py')
$gemDir = Join-Path (Split-Path $ledgerDir) 'gem-economy-v1'
$gemWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_gem_economy37\.py')
$sustainedDir = Join-Path (Split-Path $ledgerDir) 'sustained-investment-v1'
$sustainedWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_sustained_investment37\.py')
$firstPrefixDir = Join-Path (Split-Path $ledgerDir) 'first-place-prefix-v1'
$firstPrefixWorkers = @($jobs | Where-Object CommandLine -Match 'qualify_native_first_prefix37\.py')
$contenderDir = Join-Path (Split-Path $ledgerDir) 'paid-contender-curriculum-v1'
$contenderWorkers = @($jobs | Where-Object CommandLine -Match 'qualify_paid_contenders37\.py')
$recipientDir = Join-Path (Split-Path $ledgerDir) 'recurring-recipient-v1'
$recipientWorkers = @($jobs | Where-Object CommandLine -Match 'measure_recurring_recipient37\.py')
$recipientFitDir = Join-Path (Split-Path $ledgerDir) 'recurring-recipient-policy-v1'
$recipientFitWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_recurring_recipient37\.py')
$transferEcoDir = Join-Path (Split-Path $ledgerDir) 'native-economic-transfer-v1'
$transferEcoWorkers = @($jobs | Where-Object CommandLine -Match 'evaluate_native_economic_transfer37\.py')
$implicitDir = Join-Path (Split-Path $ledgerDir) 'native-implicit-value-v1'
$implicitWorkers = @($jobs | Where-Object CommandLine -Match '(prepare|train|evaluate)_native_iql37\.py')
$roundOptionDir = Join-Path (Split-Path $ledgerDir) 'native-round-options-v1'
$roundOptionWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_native_round_options37\.py')
$optionValueDir = Join-Path (Split-Path $ledgerDir) 'native-option-values-v1'
$optionValueWorkers = @($jobs | Where-Object CommandLine -Match '(collect|train|evaluate)_native_option_values37\.py')
$optionRepeatWorkers = @($jobs | Where-Object CommandLine -Match 'check_round_route_repeatability37\.py')
$menuExitDir = Join-Path (Split-Path $ledgerDir) 'native-menu-exits-v1'
$menuExitWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_native_menu_exits37\.py')
$menuTransferWorkers = @($jobs | Where-Object CommandLine -Match 'transfer_native_menu_exits37\.py')
$menuInvestmentWorkers = @($jobs | Where-Object CommandLine -Match 'check_menu_investment37\.py')
$stoppingDir = Join-Path (Split-Path $ledgerDir) 'midgame-stopping-v1'
$stoppingWorkers = @($jobs | Where-Object CommandLine -Match '(collect|fit|evaluate)_midgame_stopping37\.py')
$postpaidDir = Join-Path (Split-Path $ledgerDir) 'postpaid-target-policy-v1'
$postpaidWorkers = @($jobs | Where-Object CommandLine -Match '(train|fit|evaluate)_postpaid_targets37\.py')
$specialistDir = Join-Path (Split-Path $ledgerDir) 'lobby-specialists-v1'
$specialistWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_lobby_specialists37\.py')
$postCreditDir = Join-Path (Split-Path $ledgerDir) 'postpayment-sibling-credit-v1'
$postCreditWorkers = @($jobs | Where-Object CommandLine -Match 'measure_postpayment_credit37\.py')
$matureDir = Join-Path (Split-Path $ledgerDir) 'mature-paid-continuation-v1'
$matureWorkers = @($jobs | Where-Object CommandLine -Match 'qualify_mature_continuation37\.py')
$paidPpoDir = Join-Path (Split-Path $ledgerDir) 'postpayment-ppo-v1'
$paidPpoWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate|parallel)_postpayment_ppo37\.py|recover_common_prefix37\.py"?\s+(seed|run|verify-paid)\b|evaluate_postfee_prefix37\.py')
$purchaseHorizonDir = Join-Path (Split-Path $ledgerDir) 'purchase-horizon-v1'
$purchaseHorizonWorkers = @($jobs | Where-Object CommandLine -Match '(prepare|learn)_purchase_horizon37\.py')
$pairSkillDir = Join-Path (Split-Path $ledgerDir) 'recruit-pair-goals-v1'
$pairSkillWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_recruit_pair_goals37\.py')
$saleFinanceDir = Join-Path (Split-Path $ledgerDir) 'sale-financed-purchase-v1'
$saleFinanceWorkers = @($jobs | Where-Object CommandLine -Match 'learn_sale_financing37\.py|recover_financing_actions37\.py|recover_common_prefix37\.py"?\s+(sale|verify-sale)\b')
$marketOperatorDir = Join-Path (Split-Path $ledgerDir) 'normal-market-operator-v1'
$marketOperatorWorkers = @($jobs | Where-Object CommandLine -Match 'check_normal_market_operator37\.py')
$marketTransferDir = Join-Path $marketOperatorDir 'transfer'
$marketTransferWorkers = @($jobs | Where-Object CommandLine -Match 'transfer_normal_market37\.py')
$routedPaymentDir = Join-Path $marketOperatorDir 'investment'
$routedPaymentWorkers = @($jobs | Where-Object CommandLine -Match 'test_routed_payment37\.py')
$marketDonorDir = Join-Path (Split-Path $ledgerDir) 'market-donor-continuation-v1'
$marketDonorWorkers = @($jobs | Where-Object CommandLine -Match 'continue_market_donor37\.py')
$routedStoppingDir = Join-Path (Split-Path $ledgerDir) 'routed-stopping-v1'
$routedStoppingWorkers = @($jobs | Where-Object CommandLine -Match 'learn_routed_stopping37\.py')
$seasonalDir = Join-Path (Split-Path $ledgerDir) 'routed-timewarp-v1'
$seasonalWorkers = @($jobs | Where-Object CommandLine -Match 'check_routed_timewarp37\.py')
$cardTradesDir = Join-Path (Split-Path $ledgerDir) 'owned-card-trades-v1'
$cardTradesWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_owned_card_trades37\.py')
$seasonalChooserDir = Join-Path (Split-Path $ledgerDir) 'learned-timewarp-visits-v1/live'
$seasonalChooserWorkers = @($jobs | Where-Object CommandLine -Match 'evaluate_timewarp_delegation37\.py')
$matchedMarketDir = Join-Path (Split-Path $ledgerDir) 'matched-funding-continuation-v2'
$matchedMarketWorkers = @($jobs | Where-Object CommandLine -Match 'run_matched_funding37\.py')
$sourceCohortDir = Join-Path (Split-Path $ledgerDir) 'source-cohort-market-v1'
$sourceCohortWorkers = @($jobs | Where-Object CommandLine -Match 'qualify_source_cohort_market37\.py')
$cohortLearningDir = Join-Path $sourceCohortDir 'learning'
$cohortLearningWorkers = @($jobs | Where-Object CommandLine -Match 'train_source_cohort_market37\.py')
$frozenMarketDir = Join-Path (Split-Path $ledgerDir) 'repeated-freeze-market-v1'
$frozenMarketWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_frozen_market37\.py')
$routedMarketDir = Join-Path (Split-Path $ledgerDir) 'routed-market-ppo-v1'
$routedMarketWorkers = @($jobs | Where-Object CommandLine -Match '(train|evaluate)_routed_market37\.py')
$earlyPathsDir = Join-Path (Split-Path $ledgerDir) 'early-path-credit-v1'
$earlyPathWorkers = @($jobs | Where-Object CommandLine -Match 'measure_early_recruit_paths37\.py')
$currencyWorkers = @($jobs | Where-Object CommandLine -Match 'check_menu_purchase_currency37\.py')
$reverseDir = Join-Path (Split-Path $ledgerDir) 'reverse-recruit-v1'
$reverseWorkers = @($jobs | Where-Object CommandLine -Match '(prepare|train|evaluate)_reverse_recruit37\.py')
$optionValueSeed = $null
$optionFitDue = $false
if ((Test-Path "$optionValueDir/upper-protocol.json") -and (Test-Path "$optionValueDir/19001/fixture.json") -and (Test-Path "$optionValueDir/29003/fixture.json")) {
    foreach ($seed in 19001,29003) {
        foreach ($level in '032','064','128') {
            if ((Test-Path "$optionValueDir/$seed/block-$level.json") -and -not (Test-Path "$optionValueDir/$seed/fit-$level.json")) {$optionFitDue=$true}
        }
        if (-not $optionValueSeed -and -not (Test-Path "$optionValueDir/$seed/complete.json") -and
            -not @($optionValueWorkers | Where-Object CommandLine -Match "collect_native_option_values37\.py\s+$seed(\s|$)").Count) {$optionValueSeed="$seed"}
    }
}
$exchangeDir = Join-Path (Split-Path $ledgerDir) 'paid-hand-exchange-v1'
$exchangeWorkers = @($jobs | Where-Object CommandLine -Match 'learn_paid_hand_exchange37\.py')
$orderFit = @($jobs | Where-Object CommandLine -Match 'train_native_order37\.py train')
$orderEval = @($jobs | Where-Object CommandLine -Match 'evaluate_native_order37\.py')
$maskedStudiesParked = (Test-Path "$moveStudy/parked-filtered-runs.json") -and -not (Test-Path "$moveStudy/release-filtered-runs.json")
$reserveOrderBaseline = (Test-Path "$orderDir/evaluation-protocol.json") -and -not (Test-Path "$orderDir/evaluation/parents/results.json")
$correctedJobs = @($jobs | Where-Object CommandLine -Match '((continue|evaluate)_reflector_rules37|evaluate_corrected_parents37)\.py')
$compactLongJobs = @($jobs | Where-Object { $_.CommandLine -match 'continue_compact_native37\.py' })
$crownDir = Join-Path (Split-Path $ledgerDir) 'compact-crown-target-v1'
$crownJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_crown_target37\.py' })
$recordedJobs = @($jobs | Where-Object { $_.CommandLine -match '(fit_paired_investment37|trace_compact_deployments37|trace_compact_endpoint37|measure_endpoint_payment_value37)\.py' })
$paymentValueDir = Join-Path (Split-Path $ledgerDir) 'endpoint-payment-value-v1'
$adaptiveDir = Join-Path (Split-Path $ledgerDir) 'adaptive-recorded-training-v1'
$adaptiveJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_adaptive_rosters37\.py' })
$operationTrainingDir = Join-Path (Split-Path $ledgerDir) 'recorded-operation-training-v1'
$operationTrainingJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_recorded_operations37\.py' })
$survivalCreditJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_survival_credit37\.py' })
$redrawDir = Join-Path (Split-Path $ledgerDir) 'paid-shop-redraw-v1'
$redrawJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_paid_shop_redraw37\.py' })
$standingPpoDir = Join-Path (Split-Path $ledgerDir) 'public-standing-ppo-v1'
$lockedEvalJobs = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_locked_operations37\.py' })
$standingPpoJobs = @($jobs | Where-Object { $_.CommandLine -match '(?:train|continue)_public_standing_ppo37\.py' })
$standingJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_public_standings37\.py' })
$goldenJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_golden_investment_order37\.py' })
$strengthDir = Join-Path (Split-Path $ledgerDir) 'recorded-strength-course-v1'
$strengthJobs = @($jobs | Where-Object { $_.CommandLine -match 'qualify_recorded_strength_course37\.py' })
$carryJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_shop_carry37\.py' })
$memoryJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|evaluate)_round_memory_ppo37\.py' })
$spellJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_spell_allocation37\.py' })
$decoderJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_recruit_decoding37\.py' })
$triggerJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_recruit_triggers37\.py' })
$effectDir = Join-Path (Split-Path $ledgerDir) 'recruit-action-effects-v1'
$effectJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|evaluate)_recruit_advantages37\.py' })
$heroDir = Join-Path (Split-Path $ledgerDir) 'hero-operations-v1'
$heroJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|evaluate)_hero_operations37\.py' })
$playDir = Join-Path (Split-Path $ledgerDir) 'native-play-effects-v1'
$growthDir = Join-Path (Split-Path $ledgerDir) 'round-growth-v1'
$growthJobs = @($jobs | Where-Object { $_.CommandLine -match 'learn_recruit_round_growth37\.py' })
$swapDir = Join-Path (Split-Path $ledgerDir) 'growth-replacements-v1'
$swapJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|evaluate)_growth_replacements37\.py' })
$actionReturnDir = Join-Path (Split-Path $ledgerDir) 'native-action-returns-v1'
$actionReturnJobs = @($jobs | Where-Object { $_.CommandLine -match '(prepare|train|evaluate)_native_action_returns37\.py' })
$playJobs = @($jobs | Where-Object { $_.CommandLine -match 'learn_native_play_effects37\.py' })
$operDir = Join-Path (Split-Path $ledgerDir) 'effect-guided-operations-v1'
$operJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|evaluate)_effect_operations37\.py' })
$bundleDir = Join-Path (Split-Path $ledgerDir) 'timewarp-bundle-return-v1'
$bundleJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|evaluate)_timewarp_bundles37\.py' })
$reachableJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_reachable_warbands37\.py' })
$residualJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_economic_residual37\.py' })
$suffixDir = Join-Path (Split-Path $ledgerDir) 'high-tier-suffix-v1'
$suffixJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_high_tier_suffix37\.py' })
$suffixReviewPending = (Test-Path "$suffixDir/dev/400000-19001/metrics.json") -and (Test-Path "$suffixDir/dev/400000-29003/metrics.json") -and -not (Test-Path "$suffixDir/continue-after-400000.json") -and -not (Test-Path "$suffixDir/retired.json")
$saleDir = Join-Path (Split-Path $ledgerDir) 'sale-combat-v1'
$saleJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|evaluate)_sale_combat37\.py' })
$anchoredDir = Join-Path (Split-Path $ledgerDir) 'anchored-recruit-v1'
$anchoredJobs = @($jobs | Where-Object { $_.CommandLine -match 'train_anchored_recruit37\.py' })
$peerDir = Join-Path (Split-Path $ledgerDir) 'peer-recruit-v1'
$peerJobs = @($jobs | Where-Object { $_.CommandLine -match '(train|resume)_peer_recruit37\.py' })
$forkDir = Join-Path (Split-Path $ledgerDir) 'donor-investment-v1'
$forkJobs = @($jobs | Where-Object { $_.CommandLine -match 'measure_(donor|purchase)_investment37\.py' })
$donorJobs = @($jobs | Where-Object { $_.CommandLine -match 'evaluate_operating_donor37\.py' })
if ($Action -eq 'pause') {
    New-Item -Path $pauseFile -ItemType File -Force | Out-Null
    Write-Output 'Pause requested. Workers stop at their next safe boundary. Offline value fitting resumes from the last committed epoch.'
}
if ($Action -in 'resume','tick') {
    if ($Action -eq 'resume' -and (Test-Path -LiteralPath $pauseFile)) {Remove-Item -LiteralPath $pauseFile}
    if (Test-Path -LiteralPath $pauseFile) {return}
    if ($Action -eq 'resume') {
        $watcher = @(Get-CimInstance Win32_Process -Filter "Name='pwsh.exe' OR Name='powershell.exe'" | Where-Object {
            $_.CommandLine -match '-File\s+"?(?:[^"]*[\\/])?watch_operating_policy37\.ps1"?\s*$'
        })
        if (-not $watcher.Count) {
            $watchStamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fff')
            $shellPath = (Get-Process -Id $PID).Path
            Start-Process -FilePath $shellPath -ArgumentList @('-NoLogo','-NoProfile','-File','scripts/watch_operating_policy37.ps1') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/queue-watch-$watchStamp.out" -RedirectStandardError "$runDir/queue-watch-$watchStamp.err"
        }
    }
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fff')
    if ($operationTrainingJobs.Count -and (Test-Path "$correctedDir/design.json") -and (Test-Path "$operationTrainingDir/29003/conditional/update-0512.json")) {
        foreach ($originalSeed in 19001,29003) {
            foreach ($originalRole in 'marginal','conditional') {
                $sourceReceipt = Get-Content -Raw -LiteralPath "$operationTrainingDir/$originalSeed/$originalRole/update-0512.json" | ConvertFrom-Json
                if ($sourceReceipt.s -ne $originalSeed -or $sourceReceipt.role -ne $originalRole -or $sourceReceipt.i -ne 512 -or
                    (Get-FileHash -LiteralPath $sourceReceipt.checkpoint.path).Hash -ne $sourceReceipt.checkpoint.sha256) {throw 'Incomplete history boundary'}
            }
        }
        foreach ($oldWorker in $operationTrainingJobs) {
            $liveWorker=Get-CimInstance Win32_Process -Filter "ProcessId=$($oldWorker.ProcessId)"
            if ($liveWorker.CommandLine -match 'scripts[\\/]train_recorded_operations37\.py train\s*$' -and $liveWorker.CreationDate -eq $oldWorker.CreationDate) {
                Stop-Process -Id $liveWorker.ProcessId -Force
            }
        }
    }
    $cpuResearch = if ((Test-Path "$standingDir/protocol.json") -and -not (Test-Path "$standingDir/qualified.json")) {
        @{Script='scripts/qualify_public_standings37.py';Mode='run';Log='public-standings'}
    } elseif ((Test-Path "$modeDir/training-protocol.json") -and -not (Test-Path "$modeDir/held.json")) {
        @{Script='scripts/train_recruit_mode37.py';Mode='train';Log='recruit-mode'}
    } elseif ((Test-Path "$rivalDir/protocol.json") -and -not (Test-Path "$rivalDir/results.json")) {
        @{Script='scripts/qualify_rival_persistence37.py';Mode='run';Log='rival-persistence'}
    } elseif ((Test-Path "$usageDir/protocol.json") -and -not (Test-Path "$usageDir/results.json")) {
        @{Script='scripts/trace_recurrent_operations37.py';Mode='run';Log='recurrent-usage'}
    } elseif ((Test-Path "$outcomeDir/protocol.json") -and -not (Test-Path "$outcomeDir/results.json")) {
        @{Script='scripts/measure_outcome_batch37.py';Mode='run';Log='outcome-batch'}
    }
    if ($cpuResearch -and -not ($standingJobs.Count + $modeJobs.Count + $rivalJobs.Count + $usageJobs.Count + $outcomeJobs.Count) -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.0) {
        # A single CPU position is shared by tasks operating on archived decisions.
        $standingThreads = $env:OPENBLAS_NUM_THREADS
        try {
            $env:OPENBLAS_NUM_THREADS = '1'
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8',$cpuResearch.Script,$cpuResearch.Mode) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/$($cpuResearch.Log)-$stamp.out" -RedirectStandardError "$runDir/$($cpuResearch.Log)-$stamp.err"
        } finally {
            $env:OPENBLAS_NUM_THREADS = $standingThreads
        }
    }
    if (-not $healthJobs.Count -and (Test-Path "$healthDir/protocol.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.5) {
        $traceMode = if (-not (Test-Path "$healthDir/standing/results.json")) {'standing'}
          elseif ((Test-Path "$redrawDir/normal/results.json") -and -not (Test-Path "$healthDir/redraw/results.json")) {'redraw'}
        if ($traceMode) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/trace_native_recruit_health37.py',$traceMode) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/recruit-health-$stamp.out" -RedirectStandardError "$runDir/recruit-health-$stamp.err"
        }
    }
    # Count one native worker per script; the Windows venv launcher has a second PID.
    $workerPattern = 'scripts[\\/]((?:train|evaluate)_(?:final_duel|hero_operations|effect_operations|growth_replacements|native_action_returns|round_memory_ppo)37|train_recruit_(?:triggers|decoding)37|train_spell_allocation37|train_shop_carry37|qualify_recorded_strength_course37|train_golden_investment_order37|(?:train|continue)_public_standing_ppo37|train_serial_rivals37|qualify_survival_splitting37|train_paid_shop_redraw37|train_survival_credit37|evaluate_locked_operations37)\.py'
    $activeWorkers = @($jobs | ForEach-Object {
        if ($_.CommandLine -match $workerPattern) { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/]((?:train|evaluate)_asymmetric_baseline37)\.py') { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/](train_consequence_policy37)\.py') { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/](evaluate_sequential_recruit37)\.py') { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/](evaluate_compact_native37)\.py') { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/](replicate_locked_recruit37)\.py') { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/](evaluate_reflector_rules37|evaluate_corrected_parents37)\.py') { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/](evaluate_native_order37)\.py (parents|endpoint|fresh)') { $Matches[1] }
        elseif ($_.CommandLine -match 'scripts[\\/](continue_compact_native37)\.py\s+fresh') { $Matches[1] }
    } | Select-Object -Unique)
    $memory = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $commitGiB = ($memory.CommitLimit - $memory.CommittedBytes) / 1GB
    $commitSlots = [Math]::Max(0, [Math]::Floor(($commitGiB - 6) / 5))
    $inferenceSlot = [int]($legacyJobs.Count -gt 0)
    $waveCapacity = @{Available = [Math]::Max(0, [Math]::Min(2 - $activeWorkers.Count - $inferenceSlot, $commitSlots))}
    function Start-NativeResearchWorker([string[]]$Arguments, [string]$LogName) {
        if ($waveCapacity.Available -le 0 -or (Test-Path -LiteralPath $pauseFile)) {return}
        Start-Process -FilePath $python -ArgumentList $Arguments -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/$LogName-$stamp.out" -RedirectStandardError "$runDir/$LogName-$stamp.err"
        $waveCapacity.Available--
    }
    if (-not $orderEval.Count -and $waveCapacity.Available -gt 0 -and
        (Test-Path "$orderDir/evaluation-protocol.json") -and (Test-Path "$correctedDir/benchmarks/baseline/results.json") -and
        (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.5) {
        $stage = if (-not (Test-Path "$orderDir/evaluation/parents/results.json")) {'parents'}
                 elseif ((Test-Path "$orderDir/locked.json") -and -not (Test-Path "$orderDir/evaluation/endpoint/results.json")) {'endpoint'}
                 elseif ((Test-Path "$orderDir/evaluation/endpoint/results.json") -and
                         (Get-Content -Raw "$orderDir/evaluation/endpoint/results.json"|ConvertFrom-Json).qualifies -and
                         -not (Test-Path "$orderDir/evaluation/fresh/results.json")) {'fresh'}
        if ($stage -and [int](@(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)[0]) -ge 3500) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/evaluate_native_order37.py',$stage) "native-order-$stage"
            $commitGiB-=5
        }
    }
    if ($waveCapacity.Available -gt 0 -and (Test-Path "$correctedDir/benchmarks/protocol.json") -and
        -not @($correctedJobs | Where-Object CommandLine -Match 'evaluate_(reflector_rules|corrected_parents)37').Count -and
        (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.5) {
        $evalCmd = if (-not (Test-Path "$correctedDir/benchmarks/baseline/results.json")) {@('baseline')} else {
            foreach ($case in 'history-640','ordinary-768','crown-768','ordinary-1536') {
                $family,$update=$case.Split('-')
                $folder=Join-Path $correctedDir "runs/$family"
                $endpoint=('{0:D4}' -f [int]$update)
                if (-not (Test-Path "$folder/lock-$endpoint.json")) {continue}
                if ($family -ne 'ordinary' -and -not (Test-Path "$correctedDir/ordinary/29003/update-$endpoint.json")) {continue}
                $stage="$folder/dev-$endpoint/results.json"
                if (-not (Test-Path $stage)) {@('dev',$family,$update); break}
                $passed=(Get-Content -Raw $stage|ConvertFrom-Json).qualifies
                if ($passed -and -not (Test-Path "$folder/fresh/results.json")) {@('fresh',$family,$update); break}
            }
        }
        if ($evalCmd -and [int](@(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)[0]) -ge 3500) {
            Start-NativeResearchWorker (@('-u','-X','utf8','scripts/evaluate_corrected_parents37.py') + @($evalCmd)) 'corrected-normal'
            $commitGiB-=5
        }
    }
    if (-not $compactLongJobs.Count -and $waveCapacity.Available -gt 0 -and (Test-Path "$compactLongDir/closed.json") -and
        -not (Test-Path "$compactLongDir/normal/results.json") -and (Get-Content -Raw "$compactLongDir/closed.json"|ConvertFrom-Json).reason -eq 'fresh_normal') {
        Start-NativeResearchWorker @('-u','-X','utf8','scripts/continue_compact_native37.py','fresh') 'compact-long-normal'
    }
    if (-not $lockedRecruitJobs.Count -and $waveCapacity.Available -gt 0) {
        foreach ($trial in @(
            @{name='stratified';folder=$stratifiedDir;screen='dev'},
            @{name='course';folder=$adaptiveDir;screen='dev-384'},
            @{name='crown';folder=$crownDir;screen='development'}
        )) {
            $freshDir = Join-Path $trial.folder 'normal'
            $screenPath = Join-Path $trial.folder "$($trial.screen)/results.json"
            if ((Test-Path "$freshDir/protocol.json") -and (Test-Path $screenPath) -and
                -not (Test-Path "$freshDir/results.json") -and (Get-Content $screenPath -Raw | ConvertFrom-Json).qualifies) {
                Start-NativeResearchWorker @('-u','-X','utf8','scripts/replicate_locked_recruit37.py',$trial.name,'run') "fresh-$($trial.name)"
                break
            }
        }
    }
    if (-not $compactEvalJobs.Count -and $waveCapacity.Available -gt 0) {
        foreach ($family in @('compact','context')) {
            $base = if ($family -eq 'compact') {$compactDir} else {$contextShopDir}
            if (-not (Test-Path "$base/normal/protocol.json") -or (Test-Path "$base/normal/results.json")) {continue}
            $eligible = if ($family -eq 'compact') {
                (Test-Path "$base/online/closed.json") -and (Get-Content -Raw "$base/online/closed.json" | ConvertFrom-Json).reason -eq 'new_normal_replication'
            } else {
                (Test-Path "$base/dev/results.json") -and (Get-Content -Raw "$base/dev/results.json" | ConvertFrom-Json).qualifies
            }
            if ($eligible) {
                Start-NativeResearchWorker @('-u','-X','utf8','scripts/evaluate_compact_native37.py',$family,'run') "compact-normal-$family"
                break
            }
        }
    }
    # GPU evaluation occupies the same physical and commit budget as training.
    if ($waveCapacity.Available -gt 0 -and -not $legacyJobs.Count -and (Test-Path "$legacyDir/engineering.json") -and -not (Test-Path "$legacyDir/normal/results.json")) {
        $freeRam = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($freeRam -ge 5.0 -and $null -ne $cpu -and $cpu -lt 65) {
            $gpuStats = @(1..5 | ForEach-Object {
                $row = nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1
                if ($row -match '^\s*(\d+)\s*,\s*(\d+)') {[pscustomobject]@{Free=[int]$Matches[1]; Used=[int]$Matches[2]}}
                if ($_ -lt 5) {Start-Sleep -Milliseconds 350}
            })
            if ($gpuStats.Count -eq 5 -and ($gpuStats.Free | Measure-Object -Minimum).Minimum -ge 4200 -and ($gpuStats.Used | Measure-Object -Average).Average -le 75) {
                $oldRayon = $env:RAYON_NUM_THREADS
                try {
                    $env:RAYON_NUM_THREADS='2'
                    Start-NativeResearchWorker @('-u','-X','utf8','scripts/evaluate_legacy_operations37.py','run') 'legacy-operations'
                } finally {$env:RAYON_NUM_THREADS=$oldRayon}
            }
        }
    }
    $cpuCommitMinimum = if ($activeWorkers.Count -eq 2 -and $waveCapacity.Available -eq 0) {10} else {19}
    $auxFree = -not ($compactJobs.Count + $sequenceFitJobs.Count + $consequenceJobs.Count + $legacyCalJobs.Count + $centralJobs.Count + $recordedJobs.Count)
    $compactStartsThisTick = 0
    if ($auxFree -and $commitGiB -ge 8.2 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5) {
        $targetedLaunch = if (-not $earlyWorkers.Count -and (Test-Path "$earlyDir/protocol.json") -and -not (Test-Path "$earlyDir/locked.json")) {
            'train_early_investment_suffix37','train'
        } elseif (-not $earlyWorkers.Count -and (Test-Path "$earlyDir/locked.json") -and (Test-Path "$earlyDir/evaluation/protocol.json") -and
                  (Test-Path "$orderDir/evaluation/mid/results.json") -and -not (Test-Path "$earlyDir/evaluation/results.json")) {
            'evaluate_early_investment_suffix37','run'
        } elseif (-not $paymentWorkers.Count -and (Test-Path "$paymentDir/protocol.json") -and
                  -not (Test-Path "$paymentDir/locked.json") -and -not (Test-Path "$paymentDir/retired.json")) {
            'train_sequential_payment37','train'
        } elseif (-not $paymentWorkers.Count -and (Test-Path "$paymentDir/locked.json") -and (Test-Path "$paymentDir/evaluation/protocol.json") -and
                  (Test-Path "$orderDir/evaluation/endpoint/results.json") -and -not (Test-Path "$paymentDir/evaluation/results.json")) {
            'evaluate_sequential_payment37','run'
        } elseif (-not $promptWorkers.Count -and (Test-Path "$promptDir/protocol.json") -and -not (Test-Path "$promptDir/locked.json")) {
            'train_prompt_completion37','train'
        } elseif (-not $promptWorkers.Count -and (Test-Path "$promptDir/locked.json") -and (Test-Path "$promptDir/normal/protocol.json") -and
                  -not (Test-Path "$promptDir/normal/results.json")) {
            'evaluate_prompt_completion37','run'
        } elseif (-not $exchangeWorkers.Count -and (Test-Path "$exchangeDir/serialization-amendment.json") -and -not (Test-Path "$exchangeDir/results.json")) {
            'learn_paid_hand_exchange37','train'
        } elseif (-not $gemWorkers.Count -and (Test-Path "$gemDir/protocol.json") -and
                  -not (Test-Path "$gemDir/locked.json") -and -not (Test-Path "$gemDir/retired.json")) {
            'train_gem_economy37','train'
        } elseif (-not $gemWorkers.Count -and (Test-Path "$gemDir/locked.json") -and (Test-Path "$gemDir/evaluation/protocol.json") -and -not (Test-Path "$gemDir/evaluation/results.json")) {
            'evaluate_gem_economy37','run'
        } elseif (-not $sustainedWorkers.Count -and (Test-Path "$sustainedDir/evaluation-protocol.json") -and -not (Test-Path "$sustainedDir/retired.json") -and -not (Test-Path "$sustainedDir/endpoint/results.json")) {
            if (-not (Test-Path "$sustainedDir/interim-locked.json")) {'train_sustained_investment37','train'}
            elseif (-not (Test-Path "$sustainedDir/interim/results.json")) {'evaluate_sustained_investment37','interim'}
            elseif (-not (Test-Path "$sustainedDir/locked.json")) {'train_sustained_investment37','train'}
            elseif (-not (Test-Path "$sustainedDir/endpoint/results.json")) {'evaluate_sustained_investment37','endpoint'}
        } elseif (-not $firstPrefixWorkers.Count -and (Test-Path "$firstPrefixDir/protocol.json") -and -not (Test-Path "$firstPrefixDir/results.json")) {
            'qualify_native_first_prefix37','run'
        } elseif (-not $contenderWorkers.Count -and (Test-Path "$contenderDir/protocol.json") -and -not (Test-Path "$contenderDir/results.json")) {
            'qualify_paid_contenders37','run'
        } elseif (-not $recipientWorkers.Count -and (Test-Path "$recipientDir/protocol.json") -and -not (Test-Path "$recipientDir/results.json")) {
            'measure_recurring_recipient37','run'
        } elseif (-not $recipientFitWorkers.Count -and (Test-Path "$recipientFitDir/evaluation/protocol.json") -and -not (Test-Path "$recipientFitDir/locked.json")) {
            'train_recurring_recipient37','train'
        } elseif (-not $recipientFitWorkers.Count -and (Test-Path "$recipientFitDir/locked.json") -and -not (Test-Path "$recipientFitDir/evaluation/results.json")) {
            'evaluate_recurring_recipient37','run'
        } elseif (-not $transferEcoWorkers.Count -and (Test-Path "$transferEcoDir/protocol.json") -and -not (Test-Path "$transferEcoDir/results.json")) {
            'evaluate_native_economic_transfer37','run'
        } elseif (-not $implicitWorkers.Count -and (Test-Path "$implicitDir/data-protocol.json") -and -not (Test-Path "$implicitDir/data-lock.json")) {
            'prepare_native_iql37','prepare'
        } elseif (-not $implicitWorkers.Count -and $commitGiB -ge 11 -and (Test-Path "$implicitDir/data-lock.json") -and
                  (Test-Path "$implicitDir/evaluation/protocol.json") -and -not (Test-Path "$implicitDir/locked.json")) {
            $iqlGpuFree = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
            if ($iqlGpuFree.Count -and [int]$iqlGpuFree[0] -ge 4600) {'train_native_iql37','train'}
        } elseif (-not $implicitWorkers.Count -and (Test-Path "$implicitDir/locked.json") -and -not (Test-Path "$implicitDir/evaluation/results.json")) {
            'evaluate_native_iql37','run'
        } elseif (-not $roundOptionWorkers.Count -and (Test-Path "$roundOptionDir/coverage.json") -and
                  (Test-Path "$roundOptionDir/19001/initial-test.json") -and (Test-Path "$roundOptionDir/29003/initial-test.json") -and
                  (Test-Path "$roundOptionDir/execution/protocol.json") -and -not (Test-Path "$roundOptionDir/locked.json") -and
                  (Get-Content "$roundOptionDir/coverage.json" -Raw | ConvertFrom-Json).qualifies -and $commitGiB -ge 11) {
            $optionGpuFree = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
            if ($optionGpuFree.Count -and [int]$optionGpuFree[0] -ge 4600) {'train_native_round_options37','train'}
        } elseif (-not $roundOptionWorkers.Count -and (Test-Path "$roundOptionDir/locked.json") -and -not (Test-Path "$roundOptionDir/execution/results.json")) {
            'evaluate_native_round_options37','run'
        } elseif ($optionFitDue -and -not @($optionValueWorkers | Where-Object CommandLine -Match 'train_native_option_values37\.py').Count) {
            'train_native_option_values37','fit'
        } elseif ($optionValueSeed) {
            'collect_native_option_values37',$optionValueSeed
        } elseif ((Test-Path "$optionValueDir/locked.json") -and (Test-Path "$optionValueDir/development/protocol.json") -and
                  -not (Test-Path "$optionValueDir/development/results.json") -and -not @($optionValueWorkers | Where-Object CommandLine -Match 'evaluate_native_option_values37\.py').Count) {
            'evaluate_native_option_values37','run'
        } elseif (-not $optionRepeatWorkers.Count -and (Test-Path "$optionValueDir/19001/fit-064.json") -and
                  (Test-Path "$optionValueDir/29003/fit-064.json") -and (Test-Path "$optionValueDir/future-check/protocol.json") -and
                  -not (Test-Path "$optionValueDir/future-check/results.json")) {
            'check_round_route_repeatability37','run'
        } elseif (-not $menuExitWorkers.Count -and (Test-Path "$menuExitDir/development/19001/engineering.json") -and
                  (Test-Path "$menuExitDir/development/29003/engineering.json") -and -not (Test-Path "$menuExitDir/locked.json") -and
                  (-not (Test-Path "$menuExitDir/coverage.json") -or (Get-Content "$menuExitDir/coverage.json" -Raw | ConvertFrom-Json).qualifies)) {
            'train_native_menu_exits37','train'
        } elseif (-not $menuExitWorkers.Count -and (Test-Path "$menuExitDir/locked.json") -and -not (Test-Path "$menuExitDir/development/results.json")) {
            'evaluate_native_menu_exits37','run'
        } elseif (-not $menuTransferWorkers.Count -and (Test-Path "$menuExitDir/transfer/protocol.json") -and -not (Test-Path "$menuExitDir/transfer/parents/results.json")) {
            'transfer_native_menu_exits37','parents'
        } elseif (-not $menuTransferWorkers.Count -and (Test-Path "$menuExitDir/transfer/parents/results.json") -and -not (Test-Path "$menuExitDir/transfer/validation/results.json") -and -not (Test-Path "$menuExitDir/transfer/validation/skipped.json")) {
            'transfer_native_menu_exits37','validation'
        } elseif (-not $reverseWorkers.Count -and (Test-Path "$reverseDir/development/protocol.json") -and -not (Test-Path "$reverseDir/data-lock.json")) {
            'prepare_reverse_recruit37','prepare'
        } elseif (-not $reverseWorkers.Count -and (Test-Path "$reverseDir/data-lock.json") -and -not (Test-Path "$reverseDir/development/29003/engineering.json")) {
            'evaluate_reverse_recruit37','engineering'
        } elseif (-not $reverseWorkers.Count -and $commitGiB -ge 8.4 -and $memory.AvailableMBytes -ge 6144 -and
                  (Test-Path "$reverseDir/development/19001/engineering.json") -and (Test-Path "$reverseDir/development/29003/engineering.json") -and -not (Test-Path "$reverseDir/locked.json")) {
            'train_reverse_recruit37','train'
        } elseif (-not $reverseWorkers.Count -and (Test-Path "$reverseDir/locked.json") -and -not (Test-Path "$reverseDir/development/results.json")) {
            'evaluate_reverse_recruit37','run'
        } elseif (-not $menuInvestmentWorkers.Count -and (Test-Path "$menuExitDir/investment/protocol.json") -and (Test-Path "$menuExitDir/transfer/parents/results.json") -and
                  (Get-Content "$menuExitDir/transfer/parents/results.json" -Raw | ConvertFrom-Json).entry -and -not (Test-Path "$menuExitDir/investment/results.json")) {
            'check_menu_investment37','run'
        } elseif (-not $stoppingWorkers.Count -and (Test-Path "$stoppingDir/protocol.json") -and (Test-Path "$menuExitDir/investment/results.json") -and -not (Test-Path "$stoppingDir/engineering.json")) {
            'collect_midgame_stopping37','engineering'
        } elseif (-not $stoppingWorkers.Count -and (Test-Path "$stoppingDir/engineering.json") -and (Get-Content "$stoppingDir/engineering.json" -Raw | ConvertFrom-Json).qualifies -and -not (Test-Path "$stoppingDir/data-lock.json")) {
            'collect_midgame_stopping37','collect'
        } elseif (-not $stoppingWorkers.Count -and (Test-Path "$stoppingDir/data-lock.json") -and -not (Test-Path "$stoppingDir/results.json")) {
            'fit_midgame_stopping37','fit'
        } elseif (-not $stoppingWorkers.Count -and (Test-Path "$stoppingDir/results.json") -and -not (Test-Path "$stoppingDir/normal/skipped.json") -and -not (Test-Path "$stoppingDir/normal/results.json")) {
            'evaluate_midgame_stopping37','run'
        } elseif (-not $currencyWorkers.Count -and (Test-Path "$stoppingDir/models.json") -and -not (Test-Path "$stoppingDir/currency-panel/results.json")) {
            'check_menu_purchase_currency37','cohort'
        } elseif (-not $postpaidWorkers.Count -and (Test-Path "$postpaidDir/protocol.json") -and -not (Test-Path "$postpaidDir/engineering.json")) {
            'train_postpaid_targets37','engineering'
        } elseif (-not $postpaidWorkers.Count -and (Test-Path "$postpaidDir/engineering.json") -and (Get-Content "$postpaidDir/engineering.json" -Raw | ConvertFrom-Json).qualifies -and -not (Test-Path "$postpaidDir/data-lock.json")) {
            'train_postpaid_targets37','collect'
        } elseif (-not $postpaidWorkers.Count -and (Test-Path "$postpaidDir/data-lock.json") -and -not (Test-Path "$postpaidDir/results.json")) {
            'fit_postpaid_targets37','fit'
        } elseif (-not $postpaidWorkers.Count -and (Test-Path "$postpaidDir/results.json") -and -not (Test-Path "$postpaidDir/normal/results.json") -and -not (Test-Path "$postpaidDir/normal/skipped.json")) {
            'evaluate_postpaid_targets37','run'
        } elseif (-not $specialistWorkers.Count -and (Test-Path "$specialistDir/development/execution-protocol.json") -and -not (Test-Path "$specialistDir/29003/engineering.json")) {
            'train_lobby_specialists37','engineering'
        } elseif (-not $specialistWorkers.Count -and (Test-Path "$specialistDir/29003/engineering.json") -and -not (Test-Path "$specialistDir/locked.json")) {
            'train_lobby_specialists37','train'
        } elseif (-not $specialistWorkers.Count -and (Test-Path "$specialistDir/locked.json") -and -not (Test-Path "$specialistDir/development/results.json")) {
            'evaluate_lobby_specialists37','run'
        } elseif (-not $postCreditWorkers.Count -and (Test-Path "$postCreditDir/protocol.json") -and -not (Test-Path "$postCreditDir/results.json")) {
            'measure_postpayment_credit37','run'
        } elseif (-not $matureWorkers.Count -and (Test-Path "$postCreditDir/results.json") -and (Test-Path "$matureDir/protocol.json") -and -not (Test-Path "$matureDir/results.json")) {
            'qualify_mature_continuation37','run'
        } elseif (-not $paidPpoWorkers.Count -and (Test-Path "$paidPpoDir/protocol.json") -and -not (Test-Path "$paidPpoDir/locked.json") -and
                  ($matureWorkers.Count + $stoppingWorkers.Count + $reverseWorkers.Count + $specialistWorkers.Count -lt 8)) {
            if (Test-Path "$paidPpoDir/recovery/diagnosis.json") {
                if ((Test-Path "$paidPpoDir/recovery/verified.json") -and $commitGiB -ge 8.2 -and $memory.AvailableMBytes -ge 5120) {
                    'recover_common_prefix37','run'
                }
            } elseif ((Test-Path "$paidPpoDir/parallel/verified.json") -and $commitGiB -ge 8.2 -and
                (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5) {
                'parallel_postpayment_ppo37','run'
            } else {
                'train_postpayment_ppo37','train'
            }
        } elseif (-not $paidPpoWorkers.Count -and (Test-Path "$paidPpoDir/locked.json") -and -not (Test-Path "$paidPpoDir/development/results.json")) {
            if (Test-Path "$paidPpoDir/recovery/evaluation/verified.json") {'evaluate_postfee_prefix37','run'} else {'evaluate_postpayment_ppo37','run'}
        } elseif (-not $purchaseHorizonWorkers.Count -and (Test-Path "$purchaseHorizonDir/protocol.json") -and -not (Test-Path "$purchaseHorizonDir/data-lock.json")) {
            'prepare_purchase_horizon37','prepare'
        } elseif (-not $purchaseHorizonWorkers.Count -and (Test-Path "$purchaseHorizonDir/data-lock.json") -and -not (Test-Path "$purchaseHorizonDir/results.json")) {
            'learn_purchase_horizon37','train'
        }
        if ($targetedLaunch) {
            $targetScript=$targetedLaunch[0]
            if ($targetScript -eq 'evaluate_sustained_investment37') {
                $null=New-Item -ItemType Directory -Force -Path (Join-Path $sustainedDir $targetedLaunch[1])
            }
            $priorBlas=$env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8',"scripts/$targetScript.py",$targetedLaunch[1]) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/$targetScript-$stamp.out" -RedirectStandardError "$runDir/$targetScript-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
            $auxFree=$false
            $compactStartsThisTick++
            $waveCapacity.Available=[Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8.2)/5)))
        }
    }
    $releasedPaidLane = (Test-Path "$paidPpoDir/29003/locked-seed.json") -and $commitGiB -ge 8.2 -and $memory.AvailableMBytes -ge 6144
    $pairEntry = if (-not $pairSkillWorkers.Count -and (Test-Path "$pairSkillDir/19001/skill-engineering.json") -and
        (Test-Path "$pairSkillDir/29003/skill-engineering.json") -and -not (Test-Path "$pairSkillDir/development/results.json")) {
        if (Test-Path "$pairSkillDir/locked.json") {'evaluate_recruit_pair_goals37','run'} else {'train_recruit_pair_goals37','train'}
    } elseif (-not $saleFinanceWorkers.Count -and (Test-Path "$saleFinanceDir/protocol.json") -and -not (Test-Path "$saleFinanceDir/results.json") -and
        (-not (Test-Path "$saleFinanceDir/recovery/blocked.json") -or (Test-Path "$saleFinanceDir/recovery/verified.json")) -and
        (-not (Test-Path "$saleFinanceDir/recovery-124/blocked.json") -or (Test-Path "$saleFinanceDir/recovery-124/verified.json")) -and
        (-not (Test-Path "$saleFinanceDir/engineering.json") -or (Get-Content "$saleFinanceDir/engineering.json" -Raw|ConvertFrom-Json).eligible)) {
        if (Test-Path "$saleFinanceDir/recovery-124/verified.json") {'recover_financing_actions37','run'} elseif (Test-Path "$saleFinanceDir/recovery/verified.json") {'recover_common_prefix37','sale'} else {'learn_sale_financing37','run'}
    } elseif (-not $marketOperatorWorkers.Count -and ($releasedPaidLane -or (Test-Path "$saleFinanceDir/results.json")) -and
        (Test-Path "$marketOperatorDir/29003/prefix-engineering.json") -and -not (Test-Path "$marketOperatorDir/results.json")) {
        'check_normal_market_operator37','run'
    } elseif (-not $marketTransferWorkers.Count -and (Test-Path "$marketTransferDir/protocol.json") -and -not (Test-Path "$marketTransferDir/results.json")) {
        'transfer_normal_market37','run'
    } elseif (-not $routedMarketWorkers.Count -and (Test-Path "$routedMarketDir/29003/engineering.json") -and -not (Test-Path "$routedMarketDir/development/results.json")) {
        if (Test-Path "$routedMarketDir/locked.json") {'evaluate_routed_market37','run'} else {'train_routed_market37','train'}
    } elseif (-not $routedPaymentWorkers.Count -and (Test-Path "$routedPaymentDir/29003/engineering.json") -and -not (Test-Path "$routedPaymentDir/results.json")) {
        'test_routed_payment37','run'
    } elseif (-not $marketDonorWorkers.Count -and (Test-Path "$marketDonorDir/protocol.json") -and -not (Test-Path "$marketDonorDir/closed.json")) {
        'continue_market_donor37','run'
    } elseif (-not $routedStoppingWorkers.Count -and (Test-Path "$routedStoppingDir/29003/engineering.json") -and
        -not (Test-Path "$routedStoppingDir/results.json") -and -not (Test-Path "$routedStoppingDir/insufficient.json")) {
        'learn_routed_stopping37','run'
    } elseif (-not $seasonalWorkers.Count -and (Test-Path "$seasonalDir/29003/engineering.json") -and
        -not (Test-Path "$seasonalDir/insufficient.json") -and -not (Test-Path "$seasonalDir/results.json")) {
        'check_routed_timewarp37','run'
    } elseif (-not $cardTradesWorkers.Count -and (Test-Path "$cardTradesDir/execution.json") -and
        -not (Test-Path "$cardTradesDir/insufficient.json") -and -not (Test-Path "$cardTradesDir/development/results.json")) {
        if (Test-Path "$cardTradesDir/locked.json") {'evaluate_owned_card_trades37','run'} else {'train_owned_card_trades37','train'}
    } elseif (-not $seasonalChooserWorkers.Count -and (Test-Path "$seasonalChooserDir/29003/engineering.json") -and
        -not (Test-Path "$seasonalChooserDir/results.json")) {
        'evaluate_timewarp_delegation37','run'
    } elseif (-not $matchedMarketWorkers.Count -and (Test-Path "$matchedMarketDir/ready.json") -and
        -not (Test-Path "$matchedMarketDir/insufficient.json") -and -not (Test-Path "$matchedMarketDir/assessment/results.json")) {
        if (Test-Path "$matchedMarketDir/locked.json") {'run_matched_funding37','assess'} else {'run_matched_funding37','train'}
    } elseif (-not $sourceCohortWorkers.Count -and (Test-Path "$sourceCohortDir/protocol.json") -and -not (Test-Path "$sourceCohortDir/results.json")) {
        'qualify_source_cohort_market37','run'
    } elseif (-not $frozenMarketWorkers.Count -and (Test-Path "$frozenMarketDir/29003/engineering.json") -and -not (Test-Path "$frozenMarketDir/insufficient.json") -and -not (Test-Path "$frozenMarketDir/development/results.json")) {
        if (Test-Path "$frozenMarketDir/locked.json") {'evaluate_frozen_market37','run'} else {'train_frozen_market37','train'}
    } elseif (-not $cohortLearningWorkers.Count -and (Test-Path "$cohortLearningDir/29003/engineering.json") -and -not (Test-Path "$cohortLearningDir/development/results.json")) {
        if (Test-Path "$cohortLearningDir/locked.json") {'train_source_cohort_market37','assess'} else {'train_source_cohort_market37','train'}
    } elseif (-not $earlyPathWorkers.Count -and (Test-Path "$earlyPathsDir/19001/block-001.json") -and
        ((Test-Path "$saleFinanceDir/results.json") -or (Test-Path "$marketOperatorDir/results.json")) -and -not (Test-Path "$earlyPathsDir/results.json")) {
        'measure_early_recruit_paths37','run'
    }
    $economicWorkers = [int]($pairSkillWorkers.Count -gt 0) + [int]($saleFinanceWorkers.Count -gt 0) + [int]($marketOperatorWorkers.Count -gt 0) + [int]($earlyPathWorkers.Count -gt 0) + [int]($marketTransferWorkers.Count -gt 0) + [int]($routedMarketWorkers.Count -gt 0) + [int]($routedPaymentWorkers.Count -gt 0) + [int]($marketDonorWorkers.Count -gt 0) + [int]($routedStoppingWorkers.Count -gt 0)
    $releasedEvaluations = [int](Test-Path "$specialistDir/development/results.json") + [int](Test-Path "$paidPpoDir/development/results.json")
    $economicWorkers += [int]($seasonalWorkers.Count -gt 0)
    $economicWorkers += [int]($cardTradesWorkers.Count -gt 0)
    $economicWorkers += [int]($seasonalChooserWorkers.Count -gt 0)
    $economicWorkers += [int]($matchedMarketWorkers.Count -gt 0)
    $economicWorkers += [int]($sourceCohortWorkers.Count -gt 0)
    $economicWorkers += [int]($cohortLearningWorkers.Count -gt 0)
    $economicWorkers += [int]($frozenMarketWorkers.Count -gt 0)
    $economicLimit = if ($releasedPaidLane -and $commitGiB -ge 8.5) {2+$releasedEvaluations} elseif ($releasedPaidLane) {2} else {1}
    if ($pairEntry -and $pairEntry[0] -in @('check_routed_timewarp37','train_owned_card_trades37','evaluate_owned_card_trades37','evaluate_timewarp_delegation37','evaluate_routed_market37','run_matched_funding37','qualify_source_cohort_market37','train_frozen_market37','evaluate_frozen_market37','train_source_cohort_market37') -and $releasedEvaluations -eq 2 -and
        $commitGiB -ge 7 -and $memory.AvailableMBytes -ge 6000 -and
        (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime -lt 55) {
        $economicLimit = [Math]::Max(4,$economicLimit)
    }
    if ($marketTransferWorkers.Count -and $routedMarketWorkers.Count -and $commitGiB -ge 8.3 -and $memory.AvailableMBytes -ge 6800 -and
        (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime -lt 55) {
        $economicLimit++
    }
    if ($auxFree -and $pairEntry -and $economicWorkers -lt $economicLimit -and $commitGiB -ge 5.5 -and $memory.AvailableMBytes -ge 4096) {
        $priorBlas=$env:OPENBLAS_NUM_THREADS
        try {
            $env:OPENBLAS_NUM_THREADS='1'
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8',"scripts/$($pairEntry[0]).py",$pairEntry[1]) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/$($pairEntry[0])-$stamp.out" -RedirectStandardError "$runDir/$($pairEntry[0])-$stamp.err"
        } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
        $auxFree=$false
        $compactStartsThisTick++
        $waveCapacity.Available=0
    }
    if ($auxFree -and $commitGiB -ge 8.2 -and (Test-Path "$orderDir/protocol.json") -and
        (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5) {
        $orderLaunch = if (-not $orderFit.Count -and -not (Test-Path "$orderDir/locked.json")) {
            'scripts/train_native_order37.py','train'
        } elseif (-not $orderEval.Count -and (Test-Path "$orderDir/evaluation-protocol.json")) {
            if (-not (Test-Path "$orderDir/evaluation/initial/results.json")) {'scripts/evaluate_native_order37.py','initial'}
            elseif ((Test-Path "$orderDir/29003/whole/update-064.json") -and -not (Test-Path "$orderDir/evaluation/mid/results.json")) {
                'scripts/evaluate_native_order37.py','mid'
            }
        }
        if ($orderLaunch) {
            $priorBlas=$env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList (@('-u','-X','utf8')+@($orderLaunch)) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/order-$($orderLaunch[1])-$stamp.out" -RedirectStandardError "$runDir/order-$($orderLaunch[1])-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
            $auxFree=$false
            $compactStartsThisTick++
            $waveCapacity.Available=[Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8.2)/5)))
        }
    }
    if ($auxFree -and $commitGiB -ge 8.5 -and (Test-Path "$correctedDir/protocol.json") -and
        (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.5 -and
        (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime -lt 70) {
        foreach ($family in @('ordinary','crown','history')) {
            if ($maskedStudiesParked -and $family -ne 'ordinary') {continue}
            $folder=Join-Path $correctedDir "runs/$family"
            if (@($correctedJobs | Where-Object CommandLine -Match "continue_reflector_rules37\.py train $family\b").Count) {continue}
            if ($family -eq 'history' -and -not (Test-Path "$operationTrainingDir/29003/conditional/update-0512.json")) {continue}
            $end = if ($family -eq 'history') {640} else {768}
            if (Test-Path "$folder/lock-$('{0:D4}' -f $end).json") {
                if ($family -ne 'ordinary' -or -not (Test-Path "$folder/dev-0768/results.json") -or
                    (Test-Path "$folder/lock-1536.json")) {continue}
                $decision=Get-Content -Raw "$folder/dev-0768/results.json" | ConvertFrom-Json
                if ($decision.qualifies -or $decision.joint_regression) {continue}
            }
            $priorBlas=$env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/continue_reflector_rules37.py','train',$family) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/rules-$family-$stamp.out" -RedirectStandardError "$runDir/rules-$family-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
            $compactStartsThisTick++
            $auxFree=$false
            $waveCapacity.Available=[Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8.5)/5)))
            break
        }
    }
    if ($auxFree -and $commitGiB -ge 9.5) {
        $compactCommand = if ((Test-Path "$compactDir/data-protocol.json") -and -not (Test-Path "$compactDir/prepared.json")) {
            'scripts/prepare_compact_recruit37.py','prepare'
        } elseif ((Test-Path "$compactDir/distillation-protocol.json") -and -not (Test-Path "$compactDir/distilled.json")) {
            'scripts/distill_compact_recruit37.py','fit'
        } elseif ((Test-Path "$compactDir/online-protocol.json") -and (Test-Path "$compactDir/distilled.json") -and -not (Test-Path "$compactDir/online/closed.json")) {
            'scripts/train_compact_native37.py','train'
        }
        if ($compactCommand -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5 -and (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime -lt 65) {
            $priorBlas=$env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList (@('-u','-X','utf8')+@($compactCommand)) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/compact-recruit-$stamp.out" -RedirectStandardError "$runDir/compact-recruit-$stamp.err"
                $compactStartsThisTick++
                $auxFree=$false
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
        }
    }
    # This second single-threaded CPU actor stays within its measured 2 GiB commitment allowance.
    # Recheck whether the same-budget comparator is ready before reopening a finished training loop.
    if (-not $contextShopJobs.Count -and (Test-Path "$contextShopDir/protocol.json") -and -not (Test-Path "$contextShopDir/dev/results.json")) {
        $contextPending = -not (Test-Path "$contextShopDir/29003/context/update-192.json")
        $matchedReady = (Test-Path "$compactDir/online/closed.json") -or (Test-Path "$compactDir/29003/online-192.json")
        $cpuload = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        $needed = if ($compactCommand -and -not $compactJobs.Count) {10} else {8}
        if (($contextPending -or $matchedReady) -and $commitGiB -ge $needed -and $null -ne $cpuload -and $cpuload -lt 65 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 6) {
            $priorBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_contextual_shop37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/contextual-shop-$stamp.out" -RedirectStandardError "$runDir/contextual-shop-$stamp.err"
                $compactStartsThisTick++
                $waveCapacity.Available = [Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-$needed)/5)))
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
        }
    }
    if ($auxFree -and (Test-Path "$sequenceImproveDir/protocol.json") -and -not (Test-Path "$sequenceImproveDir/held.json") -and $commitGiB -ge 7.5) {
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpu -and $cpu -lt 75 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4) {
            $priorBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS = '1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/learn_sequential_recruit37.py','fit') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/sequential-recruit-fit-$stamp.out" -RedirectStandardError "$runDir/sequential-recruit-fit-$stamp.err"
                $auxFree=$false
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
        }
    }
    if (-not $compactProbeJobs.Count -and -not $compactStartsThisTick -and $commitGiB -ge 8 -and (Test-Path "$compactProbeDir/protocol.json") -and -not (Test-Path "$compactProbeDir/results.json")) {
        $cpuload = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpuload -and $cpuload -lt 65 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.5) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/probe_compact_investment37.py','run') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/compact-pay-probe-$stamp.out" -RedirectStandardError "$runDir/compact-pay-probe-$stamp.err"
            $compactStartsThisTick++
            $waveCapacity.Available = [Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8)/5)))
        }
    }
    if (-not $stratifiedJobs.Count -and -not $compactStartsThisTick -and $commitGiB -ge 8.8 -and (Test-Path "$stratifiedDir/protocol.json") -and -not (Test-Path "$stratifiedDir/dev/results.json")) {
        $cpuload = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpuload -and $cpuload -lt 68 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 6) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_stratified_recruit37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/stratified-recruit-$stamp.out" -RedirectStandardError "$runDir/stratified-recruit-$stamp.err"
            $compactStartsThisTick++
            $waveCapacity.Available = [Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8.8)/5)))
        }
    }
    $cpuActors = [int]($compactJobs.Count -gt 0) + [int]($contextShopJobs.Count -gt 0) + [int]($stratifiedJobs.Count -gt 0)
    if (-not $maskedStudiesParked -and -not $adaptiveJobs.Count -and $cpuActors -lt 3 -and -not $compactStartsThisTick -and $commitGiB -ge 8.8 -and (Test-Path "$adaptiveDir/protocol.json") -and -not (Test-Path "$adaptiveDir/dev-384/results.json")) {
        $canContinue = -not (Test-Path "$adaptiveDir/29003/course/update-384.json") -or (Test-Path "$stratifiedDir/29003/stratified/update-128.json")
        $cpuload = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($canContinue -and $null -ne $cpuload -and $cpuload -lt 68 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 6) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_adaptive_rosters37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/adaptive-rosters-$stamp.out" -RedirectStandardError "$runDir/adaptive-rosters-$stamp.err"
            $compactStartsThisTick++
            $waveCapacity.Available = [Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8.8)/5)))
        }
    }
    # The fixed earlier run closed. Admit its separate continuation from the signed update 384 pair.
    if (-not $compactLongJobs.Count -and -not $compactStartsThisTick -and $auxFree -and $commitGiB -ge 7.8 -and
        (Test-Path "$compactDir/online/training-curve-384.json") -and (Test-Path "$compactDir/online/closed.json") -and
        (-not (Test-Path "$compactLongDir/recovery-0579/blocked.json") -or (Test-Path "$compactLongDir/recovery-0579/resolved.json")) -and
        -not (Test-Path "$compactLongDir/closed.json")) {
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpu -and $cpu -lt 68 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5) {
            $priorBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/continue_compact_native37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/compact-long-$stamp.out" -RedirectStandardError "$runDir/compact-long-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
            $compactStartsThisTick++
            $auxFree=$false
            $waveCapacity.Available=[Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-7.8)/5)))
        }
    }
    # Reuse a released CPU position for already recorded trajectories.
    if (-not $recordedJobs.Count -and -not $compactStartsThisTick -and -not $compactJobs.Count -and
        (Test-Path "$compactDir/online/closed.json") -and $commitGiB -ge 7.8 -and $auxFree) {
        $recordedScript = if (-not (Test-Path "$compactProbeDir/deployment-followup/results.json") -and
            (Test-Path "$compactProbeDir/natural-payments/results.json")) {'trace_compact_deployments37'}
            elseif ((-not (Test-Path "$pairedFitDir/models.json") -and (Test-Path "$stratifiedDir/29003/stratified/update-064.json")) -or
                    (-not (Test-Path "$pairedFitDir/results.json") -and (Test-Path "$stratifiedDir/29003/stratified/update-128.json"))) {'fit_paired_investment37'}
            elseif ((Test-Path "$compactDir/online/first-paid-timing-384.json") -and -not (Test-Path "$compactDir/online/endpoint-entities/results.json")) {'trace_compact_endpoint37'}
            elseif ((Test-Path "$paymentValueDir/protocol.json") -and -not (Test-Path "$paymentValueDir/results.json")) {'measure_endpoint_payment_value37'}
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($recordedScript -and $null -ne $cpu -and $cpu -lt 68 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5) {
            $argsForRun = @('-u','-X','utf8',"scripts/$recordedScript.py")
            if ($recordedScript -in @('fit_paired_investment37','measure_endpoint_payment_value37')) {$argsForRun += 'run'}
            $priorBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList $argsForRun -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/$recordedScript-$stamp.out" -RedirectStandardError "$runDir/$recordedScript-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
            $auxFree=$false
            $waveCapacity.Available=[Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-7.8)/5)))
        }
    }
    if (-not (Test-Path "$correctedDir/design.json") -and -not $crownJobs.Count -and -not $compactStartsThisTick -and $auxFree -and $commitGiB -ge 8.2 -and
        (Test-Path "$compactLongDir/29003/update-0385.json") -and
        -not (Test-Path "$crownDir/development/results.json") -and
        (-not (Test-Path "$crownDir/locked.json") -or (Test-Path "$compactLongDir/development-0768/results.json"))) {
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpu -and $cpu -lt 65 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.5) {
            $priorBlas=$env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_crown_target37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/compact-crown-$stamp.out" -RedirectStandardError "$runDir/compact-crown-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
            $auxFree=$false
            $waveCapacity.Available=[Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8.2)/5)))
        }
    }
    $largeCpuJobs = [int]($compactLongJobs.Count -gt 0) + [int]($crownJobs.Count -gt 0) + [int]($stratifiedJobs.Count -gt 0) + [int]($adaptiveJobs.Count -gt 0)
    if (-not $maskedStudiesParked -and -not ((Test-Path "$correctedDir/design.json") -and (Test-Path "$operationTrainingDir/29003/conditional/update-0512.json")) -and
        -not $operationTrainingJobs.Count -and -not $compactStartsThisTick -and $auxFree -and $largeCpuJobs -lt 4 -and
        $commitGiB -ge 8.4 -and (Test-Path "$operationTrainingDir/engineering.json") -and
        -not (Test-Path "$operationTrainingDir/dev/results.json") -and
        (-not (Test-Path "$operationTrainingDir/locked.json") -or (Test-Path "$compactLongDir/29003/update-0640.json"))) {
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpu -and $cpu -lt 65 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.5) {
            $priorBlas=$env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_recorded_operations37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/recorded-operation-$stamp.out" -RedirectStandardError "$runDir/recorded-operation-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$priorBlas}
            $auxFree=$false
            $waveCapacity.Available=[Math]::Min($waveCapacity.Available,[Math]::Max(0,[Math]::Floor(($commitGiB-8.4)/5)))
        }
    }
    if ($auxFree -and (Test-Path "$consequenceDir/training-protocol.json") -and (Test-Path "$consequenceDir/prepared.json") -and -not (Test-Path "$consequenceDir/held.json") -and $commitGiB -ge $cpuCommitMinimum -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpu -and $cpu -lt 68) {
            $oldBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_recruit_consequences37.py','fit') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/consequence-pretrain-$stamp.out" -RedirectStandardError "$runDir/consequence-pretrain-$stamp.err"
                $auxFree=$false
            } finally {$env:OPENBLAS_NUM_THREADS=$oldBlas}
        }
    }
    if ($auxFree -and $commitGiB -ge $cpuCommitMinimum -and (Test-Path "$legacyCalDir/build-*.json") -and (Test-Path "$legacyCalDir/protocol.json") -and -not (Test-Path "$legacyCalDir/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpu -and $cpu -lt 68) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/calibrate_legacy_observer37.py','run') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/legacy-calibration-$stamp.out" -RedirectStandardError "$runDir/legacy-calibration-$stamp.err"
            $auxFree=$false
        }
    }
    if ($auxFree -and (Test-Path "$centralDir/protocol.json") -and -not (Test-Path "$centralDir/results.json") -and $commitGiB -ge $cpuCommitMinimum -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $cpu = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($null -ne $cpu -and $cpu -lt 70) {
            $oldBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS='1'
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/qualify_private_critic37.py','run') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/central-critic-$stamp.out" -RedirectStandardError "$runDir/central-critic-$stamp.err"
            } finally {$env:OPENBLAS_NUM_THREADS=$oldBlas}
        }
    }
    if (-not $lockedEvalJobs.Count -and $waveCapacity.Available -gt 0) {
        $warmGates = [ordered]@{memory=$memoryDir;standing=$standingPpoDir;golden=$goldenDir;serial=$serialDir;redraw=$redrawDir;credit=$survivalCreditDir}
        foreach ($family in $warmGates.Keys) {
            $record = Join-Path $warmGates[$family] 'normal/results.json'
            $dest = Join-Path (Split-Path $ledgerDir) "validation-development/locked-$family-v1/results.json"
            if (-not (Test-Path $record) -or (Test-Path $dest)) {continue}
            $outcome = Get-Content -Raw -LiteralPath $record | ConvertFrom-Json
            $passed = switch ($family) {
                'memory' {$outcome.eligible.current -or $outcome.eligible.recurrent}
                'standing' {$outcome.qualifies}
                'redraw' {$outcome.qualifies}
                'credit' {$outcome.qualifies}
                'golden' {$outcome.eligible_for_40}
                'serial' {$outcome.passes}
            }
            if ($passed -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
                $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
                if ($freeGpu.Count -and [int]$freeGpu[0] -ge 3000) {
                    Start-NativeResearchWorker @('-u','-X','utf8','scripts/evaluate_locked_operations37.py','run',$family) "locked-validation-$family"
                    break
                }
            }
        }
    }
    if (-not $decoderJobs.Count -and (Test-Path "$decoderDir/behavior-support.json") -and -not (Test-Path "$decoderDir/normal/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 3000) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_recruit_decoding37.py','train') 'intent-decoder'
        }
    }
    if (-not $spellJobs.Count -and (Test-Path "$spellDir/operating-protocol.json") -and -not (Test-Path "$spellDir/normal/results.json") -and -not (Test-Path "$spellDir/normal/skipped.json") -and -not (Test-Path "$spellDir/retired.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 3000) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_spell_allocation37.py','train') 'spell-allocation'
        }
    }
    if (-not $memoryJobs.Count -and (Test-Path "$memoryDir/normal-protocol.json") -and (Test-Path "$memoryDir/engineering.json") -and -not (Test-Path "$memoryDir/retired.json") -and -not (Test-Path "$memoryDir/normal/results.json") -and -not (Test-Path "$memoryDir/normal/skipped.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.0) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 3600) {
            $argsMemory = if ((Test-Path "$memoryDir/lock-032.json") -and -not (Test-Path "$memoryDir/screen-032.json")) {@('scripts/evaluate_round_memory_ppo37.py','32')}
                elseif ((Test-Path "$memoryDir/lock-096.json") -and -not (Test-Path "$memoryDir/screen-096.json")) {@('scripts/evaluate_round_memory_ppo37.py','96')}
                elseif (Test-Path "$memoryDir/trained.json") {@('scripts/evaluate_round_memory_ppo37.py','fresh')}
                else {@('scripts/train_round_memory_ppo37.py','train')}
            Start-NativeResearchWorker (@('-u','-X','utf8') + $argsMemory) 'round-memory'
        }
    }
    if (-not $carryJobs.Count -and (Test-Path "$carryDir/protocol.json") -and -not (Test-Path "$carryDir/normal/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 2600) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_shop_carry37.py','train') 'shop-carry'
        }
    }
    if (-not $strengthJobs.Count -and (Test-Path "$strengthDir/qualification-protocol.json") -and -not (Test-Path "$strengthDir/qualified.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 2500) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/qualify_recorded_strength_course37.py','run') 'recorded-strength'
        }
    }
    if (-not $goldenJobs.Count -and (Test-Path "$goldenDir/training-protocol.json") -and -not (Test-Path "$goldenDir/normal/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 2600) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_golden_investment_order37.py','train') 'golden-order'
        }
    }
    $standingBlocked = (Test-Path "$standingPpoDir/diagnostic-pending.json") -and -not (Test-Path "$standingPpoDir/diagnostic-resolved.json")
    if (-not $standingPpoJobs.Count -and -not $standingBlocked -and (Test-Path "$standingPpoDir/protocol.json") -and -not (Test-Path "$standingPpoDir/retired.json") -and -not (Test-Path "$standingPpoDir/normal/results.json") -and -not (Test-Path "$standingPpoDir/normal/skipped.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.0) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 3600) {
            $standingEntrypoint = if (Test-Path "$standingPpoDir/diagnostic-resolved.json") {"scripts/continue_public_standing_ppo37.py"} else {"scripts/train_public_standing_ppo37.py"}
            Start-NativeResearchWorker @('-u','-X','utf8',$standingEntrypoint,'train') 'standing-ppo'
        }
    }
    if (-not $serialJobs.Count -and (Test-Path "$serialDir/law-fixture.json") -and -not (Test-Path "$serialDir/normal/results.json") -and -not (Test-Path "$serialDir/normal/skipped.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.0) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 3600) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_serial_rivals37.py','train') 'serial-rivals'
        }
    }
    if (-not $survivalJobs.Count -and (Test-Path "$survivalDir/protocol.json") -and -not (Test-Path "$survivalDir/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 2600) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/qualify_survival_splitting37.py','run') 'survival-splitting'
        }
    }
    if (-not $sequenceEvalJobs.Count -and (Test-Path "$sequenceImproveDir/normal/protocol.json") -and (Test-Path "$sequenceImproveDir/held.json") -and -not (Test-Path "$sequenceImproveDir/normal/results.json") -and -not (Test-Path "$sequenceImproveDir/normal/skipped.json")) {
        if ((Get-Content -Raw "$sequenceImproveDir/held.json" | ConvertFrom-Json).qualifies) {
            $gpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
            if ($waveCapacity.Available -gt 0 -and $gpu.Count -and [int]$gpu[0] -ge 2600 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
                Start-NativeResearchWorker @('-u','-X','utf8','scripts/evaluate_sequential_recruit37.py','run') 'sequential-recruit-eval'
            }
        } elseif ($commitGiB -ge 6.5) {
            & $python -X utf8 scripts/evaluate_sequential_recruit37.py run
            if ($LASTEXITCODE -ne 0) {throw 'Could not record the sequential gate decision'}
        }
    }
    if ($waveCapacity.Available -gt 0 -and -not $asymmetricJobs.Count -and (Test-Path "$asymmetricDir/protocol.json")) {
        $decision = if (Test-Path "$asymmetricDir/normal/results.json") {Get-Content -Raw "$asymmetricDir/normal/results.json" | ConvertFrom-Json}
        $command = if (-not $decision) {'scripts/train_asymmetric_baseline37.py','train'}
            elseif ($decision.qualifies -and -not (Test-Path "$(Split-Path $ledgerDir)/validation-development/locked-asymmetric-v1/results.json")) {'scripts/evaluate_asymmetric_baseline37.py'}
        if ($command -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.8) {
            $gpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
            if ($gpu.Count -and [int]$gpu[0] -ge 3500) {
                Start-NativeResearchWorker (@('-u','-X','utf8') + @($command)) 'asymmetric-baseline'
            }
        }
    }
    if (-not $reserveOrderBaseline -and -not $survivalCreditJobs.Count -and (Test-Path "$survivalCreditDir/protocol.json") -and -not (Test-Path "$survivalCreditDir/normal/results.json")) {
        $ram = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        $gpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($gpu.Count -and [int]$gpu[0] -ge 3500 -and $ram -ge 4.8 -and $waveCapacity.Available -gt 0) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_survival_credit37.py','train') 'survival-credit'
        }
    }
    if (-not $reserveOrderBaseline -and -not $redrawJobs.Count -and (Test-Path "$redrawDir/training-protocol.json") -and -not (Test-Path "$redrawDir/normal/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.0) {
        $freeGpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($freeGpu.Count -and [int]$freeGpu[0] -ge 2200) {
            Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_paid_shop_redraw37.py','train') 'paid-shop-redraw'
        }
    }
    if (-not $reserveOrderBaseline -and -not $consequencePpoJobs.Count -and (Test-Path "$consequencePpoDir/protocol.json") -and (Test-Path "$consequenceDir/held.json") -and -not (Test-Path "$consequencePpoDir/skipped.json") -and -not (Test-Path "$consequencePpoDir/normal/results.json")) {
        if ((Get-Content -Raw "$consequenceDir/held.json" | ConvertFrom-Json).qualifies) {
            $gpu = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
            if ($waveCapacity.Available -gt 0 -and $gpu.Count -and [int]$gpu[0] -ge 3500 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.8) {
                Start-NativeResearchWorker @('-u','-X','utf8','scripts/train_consequence_policy37.py','train') 'consequence-ppo'
            }
        } elseif ($commitGiB -ge 6.5) {
            & $python -X utf8 scripts/train_consequence_policy37.py train
            if ($LASTEXITCODE -ne 0) {throw 'Could not record the held gate decision'}
        }
    }
    if (-not $actionReturnJobs.Count -and (Test-Path "$actionReturnDir/credit-protocol.json") -and -not (Test-Path "$actionReturnDir/qualification.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.0) {
        $savedThreads = $env:OPENBLAS_NUM_THREADS
        try {
            $env:OPENBLAS_NUM_THREADS = '1'
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/prepare_native_action_returns37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/native-action-returns-$stamp.out" -RedirectStandardError "$runDir/native-action-returns-$stamp.err"
        } finally {
            $env:OPENBLAS_NUM_THREADS = $savedThreads
        }
    }
    if (-not $actionReturnJobs.Count -and (Test-Path "$actionReturnDir/normal/protocol.json") -and (Test-Path "$actionReturnDir/optimizer-fixture.json")) {
        $headroom = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        $fitVacant = (Test-Path "$duelDir/screen.json") -or ((Test-Path "$operDir/screen.json") -and (Test-Path "$heroDir/held.json"))
        if ($fitVacant -and $headroom.Count -and [int]$headroom[0] -ge 4000 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.4) {
            $command = if (-not (Test-Path "$actionReturnDir/trained.json")) {@('-u','-X','utf8','scripts/train_native_action_returns37.py','train')}
              elseif (-not (Test-Path "$actionReturnDir/normal/results.json")) {@('-u','-X','utf8','scripts/evaluate_native_action_returns37.py')}
            if ($command) {
                Start-NativeResearchWorker -Arguments $command -LogName 'native-action-fit'
            }
        }
    }
    if (-not $growthJobs.Count -and (Test-Path "$growthDir/protocol.json") -and -not (Test-Path "$growthDir/held.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.4) {
        $previousThreadCount = $env:OPENBLAS_NUM_THREADS
        try {
            $env:OPENBLAS_NUM_THREADS = '1'
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/learn_recruit_round_growth37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/round-growth-$stamp.out" -RedirectStandardError "$runDir/round-growth-$stamp.err"
        } finally {
            $env:OPENBLAS_NUM_THREADS = $previousThreadCount
        }
    }
    $laneFreed = (Test-Path "$sequenceDir/results.json") -or (Test-Path "$acquisitionDir/results.json") -or (Test-Path "$threeDir/screen.json")
    if (-not $swapJobs.Count -and (Test-Path "$swapDir/protocol.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.2) {
        $freeGPU = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        $slot = (Test-Path "$heroDir/normal/results.json") -or (Test-Path "$heroDir/normal/skipped.json") -or (Test-Path "$operDir/normal/results.json") -or (Test-Path "$operDir/normal/skipped.json") -or (Test-Path "$duelDir/normal-replication/results.json") -or (Test-Path "$duelDir/normal-replication/skipped.json")
        $swapMode = if (-not (Test-Path "$swapDir/engineering.json")) {'smoke'}
          elseif ($slot -and (Test-Path "$swapDir/normal/protocol.json") -and -not (Test-Path "$swapDir/held.json") -and (Get-Content "$swapDir/engineering.json" -Raw|ConvertFrom-Json).eligible) {'train'}
        if ($swapMode -and $freeGPU.Count -and [int]$freeGPU[0] -ge 3200) {
            Start-NativeResearchWorker -Arguments @('-u','-X','utf8','scripts/train_growth_replacements37.py',$swapMode) -LogName 'growth-swap'
        } elseif ((Test-Path "$swapDir/held.json") -and -not (Test-Path "$swapDir/normal/results.json") -and -not (Test-Path "$swapDir/normal/skipped.json") -and $freeGPU.Count -and [int]$freeGPU[0] -ge 2800) {
            Start-NativeResearchWorker -Arguments @('-u','-X','utf8','scripts/evaluate_growth_replacements37.py') -LogName 'growth-swap-fresh'
        }
    }
    if (-not $duelFit.Count -and (Test-Path "$duelDir/optimizer-fixture.json") -and (Test-Path "$duelDir/normal-replication/protocol.json") -and (Test-Path "$goalDir/normal/results.json") -and -not (Test-Path "$duelDir/screen.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.8) {
        $deviceFree = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        if ($deviceFree.Count -and [int]$deviceFree[0] -ge 4800) {
            Start-NativeResearchWorker -Arguments @('-u','-X','utf8','scripts/train_final_duel37.py','train') -LogName 'final-duel-train'
        }
    }
    if (-not $duelEval.Count -and (Test-Path "$duelDir/screen.json") -and -not (Test-Path "$duelDir/normal-replication/results.json") -and -not (Test-Path "$duelDir/normal-replication/skipped.json")) {
        Start-NativeResearchWorker -Arguments @('-u','-X','utf8','scripts/evaluate_final_duel37.py') -LogName 'final-duel-fresh'
    }
    $fitLaneFree = (Test-Path "$duelDir/screen.json") -or (Test-Path "$matchedDir/screen.json")
    if (-not $playJobs.Count -and (Test-Path "$playDir/protocol.json") -and -not (Test-Path "$playDir/held.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/learn_native_play_effects37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/play-effects-$stamp.out" -RedirectStandardError "$runDir/play-effects-$stamp.err"
    }
    # Start the second lightweight rollout worker only after the first actually commits a block,
    # or let it take the next vacant lane when both full-network trainers finish.
    $heroActive = @(Get-ChildItem "$heroDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count -gt 0
    $rosterReady = ($heroActive -and $fitLaneFree) -or ((Test-Path "$duelDir/screen.json") -and (Test-Path "$matchedDir/screen.json"))
    if (-not $operJobs.Count -and (Test-Path "$operDir/normal/protocol.json") -and -not (Test-Path "$operDir/retired.json")) {
        $hostFree = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB
        $deviceFree = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
        $enough = $hostFree -ge 5.0 -and $deviceFree.Count -and [int]$deviceFree[0] -ge 3000
        $operCmd = if (-not (Test-Path "$operDir/fixture.json") -and $enough) {@('-u','-X','utf8','scripts/train_effect_operations37.py','smoke')}
          elseif ((Test-Path "$operDir/fixture.json") -and -not (Test-Path "$operDir/screen.json") -and $rosterReady -and $enough) {@('-u','-X','utf8','scripts/train_effect_operations37.py','train')}
          elseif ((Test-Path "$operDir/screen.json") -and -not (Test-Path "$operDir/normal/results.json") -and -not (Test-Path "$operDir/normal/skipped.json") -and $enough) {@('-u','-X','utf8','scripts/evaluate_effect_operations37.py')}
        if ($operCmd) {
            Start-NativeResearchWorker -Arguments $operCmd -LogName 'effect-operations'
        }
    }
    if (-not $heroJobs.Count -and $fitLaneFree -and (Test-Path "$heroDir/engineering.json") -and (Test-Path "$heroDir/normal/protocol.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.2) {
        $heroCmd = if (-not (Test-Path "$heroDir/held.json")) {@('-u','-X','utf8','scripts/train_hero_operations37.py','train')}
            elseif (-not (Test-Path "$heroDir/normal/skipped.json") -and -not (Test-Path "$heroDir/normal/results.json")) {@('-u','-X','utf8','scripts/evaluate_hero_operations37.py')}
        if ($heroCmd) {
            Start-NativeResearchWorker -Arguments $heroCmd -LogName 'hero-operations'
        }
    }
    $triggerLane = ((Test-Path "$duelDir/screen.json") -and (Test-Path "$matchedDir/screen.json") -and ((Test-Path "$operDir/screen.json") -or (Test-Path "$heroDir/held.json"))) -or ((Test-Path "$operDir/screen.json") -and (Test-Path "$heroDir/held.json"))
    if (-not $triggerJobs.Count -and (Test-Path "$triggerDir/execution-protocol.json") -and $triggerLane -and -not (Test-Path "$triggerDir/retired.json") -and -not (Test-Path "$triggerDir/screen.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.2) {
        Start-NativeResearchWorker -Arguments @('-u','-X','utf8','scripts/train_recruit_triggers37.py','train') -LogName 'trigger-cycles'
    }
    if (-not $effectJobs.Count -and (Test-Path "$effectDir/protocol.json") -and -not (Test-Path "$effectDir/held.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_recruit_advantages37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/action-effects-$stamp.out" -RedirectStandardError "$runDir/action-effects-$stamp.err"
    } elseif (-not $effectJobs.Count -and (Test-Path "$effectDir/held.json") -and (Test-Path "$effectDir/normal/protocol.json") -and -not (Test-Path "$effectDir/normal/results.json") -and -not (Test-Path "$effectDir/normal/skipped.json")) {
        $normalEligible=(Get-Content "$effectDir/held.json" -Raw|ConvertFrom-Json).eligible_for_normal
        if (-not $normalEligible -or (Test-Path "$matchedDir/screen.json")) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_recruit_advantages37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/action-effects-eval-$stamp.out" -RedirectStandardError "$runDir/action-effects-eval-$stamp.err"
        }
    }
    if (-not $duelJobs.Count -and (Test-Path "$duelDir/engineering.json") -and (Test-Path "$matchedDir/curve-100000.json") -and -not (Test-Path "$duelDir/qualification.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.8) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/qualify_final_duels37.py','qualify') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/final-duel-qualification-$stamp.out" -RedirectStandardError "$runDir/final-duel-qualification-$stamp.err"
    }
    if (-not $bundleJobs.Count -and (Test-Path "$bundleDir/protocol.json") -and (Test-Path "$goalDir/data-complete.json") -and -not (Test-Path "$bundleDir/offline-results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 2.8) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_timewarp_bundles37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/timewarp-bundle-fit-$stamp.out" -RedirectStandardError "$runDir/timewarp-bundle-fit-$stamp.err"
    }
    if (-not $bundleJobs.Count -and (Test-Path "$bundleDir/offline-results.json") -and (Test-Path "$bundleDir/normal/protocol.json") -and -not (Test-Path "$bundleDir/normal/skipped.json") -and -not (Test-Path "$bundleDir/normal/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 2.6) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_timewarp_bundles37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/timewarp-bundle-eval-$stamp.out" -RedirectStandardError "$runDir/timewarp-bundle-eval-$stamp.err"
    }
    if (-not $matchedEval.Count -and (Test-Path "$matchedDir/normal-replication/protocol.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.0) {
        $readyCurve = @(Get-ChildItem "$matchedDir/*/*/weight-100000.json" -ErrorAction SilentlyContinue).Count -eq 4
        $evalMode = if ($readyCurve -and -not (Test-Path "$matchedDir/curve-100000.json")) { 'curve' }
          elseif ((Test-Path "$matchedDir/screen.json") -and -not (Test-Path "$matchedDir/normal-replication/results.json") -and -not (Test-Path "$matchedDir/normal-replication/skipped.json")) { 'fresh' }
        if ($evalMode) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_matched_return37.py',$evalMode) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/matched-$evalMode-$stamp.out" -RedirectStandardError "$runDir/matched-$evalMode-$stamp.err"
        }
    }
    if (-not $inheritedJobs.Count -and (Test-Path "$inheritedDir/engineering.json") -and -not (Test-Path "$inheritedDir/qualification.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.0) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/qualify_inherited_warbands37.py','qualify') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/inherited-qualification-$stamp.out" -RedirectStandardError "$runDir/inherited-qualification-$stamp.err"
    }
    if (-not $matchedJobs.Count -and (Test-Path "$matchedDir/training-protocol.json") -and -not (Test-Path "$matchedDir/screen.json")) {
        if (-not (Test-Path "$matchedDir/qualification.json") -and (Test-Path "$goalDir/29003/block-020.json")) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/qualify_matched_return37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/matched-qualification-$stamp.out" -RedirectStandardError "$runDir/matched-qualification-$stamp.err"
        } elseif ((Test-Path "$matchedDir/qualification.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.8) {
            $eligible = (Get-Content "$matchedDir/qualification.json" -Raw | ConvertFrom-Json).eligible
            if ($eligible) {
                $matchedMode = if (Test-Path "$matchedDir/optimizer-fixture.json") { 'train' } else { 'smoke' }
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_matched_return37.py',$matchedMode) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/matched-$matchedMode-$stamp.out" -RedirectStandardError "$runDir/matched-$matchedMode-$stamp.err"
            }
        }
    }
    if (-not $goalJobs.Count -and (Test-Path "$goalDir/data-complete.json") -and (Test-Path "$goalDir/optimizer-fixture.json") -and -not (Test-Path "$goalDir/trained.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.8) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_goal_recruit37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/goal-recruit-fit-$stamp.out" -RedirectStandardError "$runDir/goal-recruit-fit-$stamp.err"
    }
    if (-not $goalJobs.Count -and (Test-Path "$goalDir/trained.json") -and (Test-Path "$goalDir/normal/protocol.json") -and -not (Test-Path "$goalDir/normal/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.8) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_goal_recruit37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/goal-recruit-eval-$stamp.out" -RedirectStandardError "$runDir/goal-recruit-eval-$stamp.err"
    }
    if (-not $goalJobs.Count -and (Test-Path "$goalDir/engineering.json") -and -not (Test-Path "$goalDir/data-complete.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.8) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/collect_goal_recruit37.py','collect') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/goal-recruit-data-$stamp.out" -RedirectStandardError "$runDir/goal-recruit-data-$stamp.err"
    }
    if ($laneFreed -and -not $reachableJobs.Count -and (Test-Path "$reachableDir/engineering.json") -and -not (Test-Path "$reachableDir/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.5) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_reachable_warbands37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/reachable-warbands-$stamp.out" -RedirectStandardError "$runDir/reachable-warbands-$stamp.err"
    }
    if (-not $acquisitionJobs.Count -and (Test-Path "$acquisitionDir/protocol.json") -and -not (Test-Path "$acquisitionDir/results.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.5) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_observed_acquisitions37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/observed-acquisitions-$stamp.out" -RedirectStandardError "$runDir/observed-acquisitions-$stamp.err"
    }
    if (-not $threeFresh.Count -and (Test-Path "$threeDir/screen.json") -and (Test-Path "$threeDir/fresh/protocol.json") -and -not (Test-Path "$threeDir/fresh/results.json") -and -not (Test-Path "$threeDir/fresh/skipped.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.3) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_three_rival_course37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/three-rival-fresh-$stamp.out" -RedirectStandardError "$runDir/three-rival-fresh-$stamp.err"
    }
    if (-not $threeCoverage.Count -and (Test-Path "$threeDir/qualification-protocol.json") -and -not (Test-Path "$threeDir/qualification.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.2) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/qualify_three_rival_course37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/three-rival-qualification-$stamp.out" -RedirectStandardError "$runDir/three-rival-qualification-$stamp.err"
    }
    $equityFinished = (Test-Path "$equityDir/retired.json") -or (Test-Path "$equityDir/completed.json")
    if ($equityFinished -and -not $equityJobs.Count -and -not $threeJobs.Count -and (Test-Path "$threeDir/qualification.json") -and (Test-Path "$threeDir/training-protocol.json") -and -not (Test-Path "$threeDir/screen.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.2) {
        if ((Get-Content "$threeDir/qualification.json" -Raw | ConvertFrom-Json).eligible) {
            $method = if (Test-Path "$threeDir/optimizer-fixture.json") {'train'} else {'smoke'}
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_three_rival_course37.py',$method) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/three-rival-$method-$stamp.out" -RedirectStandardError "$runDir/three-rival-$method-$stamp.err"
        }
    }
    if (-not $sequenceJobs.Count -and (Test-Path "$sequenceDir/sequence-model.json") -and -not (Test-Path "$sequenceDir/retired.json") -and -not (Test-Path "$sequenceDir/results.json") -and (Test-Path "$patternDir/retired.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.5) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_recruit_sequence37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/operation-sequence-$stamp.out" -RedirectStandardError "$runDir/operation-sequence-$stamp.err"
    }
    if (-not $equityJobs.Count -and (Test-Path "$equityDir/engineering.json") -and -not (Test-Path "$equityDir/completed.json") -and -not (Test-Path "$equityDir/retired.json") -and (Test-Path "$residualDir/retired.json") -and -not $suffixJobs.Count -and -not $residualJobs.Count -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.2) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_combat_equity37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/independent-combat-$stamp.out" -RedirectStandardError "$runDir/independent-combat-$stamp.err"
    }
    if (-not $phaseJobs.Count -and (Test-Path "$phaseDir/protocol.json") -and -not (Test-Path "$phaseDir/results.json") -and -not $residualJobs.Count -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 4.0) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/partition_residual_operations37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/residual-phases-$stamp.out" -RedirectStandardError "$runDir/residual-phases-$stamp.err"
    }
    if (-not $trajectoryData.Count -and (Test-Path "$trajectoryDir/data-protocol.json") -and -not (Test-Path "$trajectoryDir/data-complete.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 2.75) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/prepare_trajectory_preferences37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/trajectory-fragments-$stamp.out" -RedirectStandardError "$runDir/trajectory-fragments-$stamp.err"
    }
    if ((Test-Path "$residualDir/dev/400000-29003/starting-policy-and-controls.json") -and -not (Test-Path "$residualDir/retired.json") -and -not (Test-Path "$residualDir/continue-after-400000.json")) {
        & $python -X utf8 scripts/review_economic_residual37.py
        if ($LASTEXITCODE -ne 0) {throw 'Could not apply the registered economic residual continuation rule.'}
    }
    if (-not $patternJobs.Count -and (Test-Path "$patternDir/prior-identities.json") -and (Test-Path "$cycleDir/retired.json") -and -not (Test-Path "$patternDir/retired.json") -and -not (Test-Path "$patternDir/completed.json")) {
        if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 3.5) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_warband_patterns37.py','train') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/patterns-$stamp.out" -RedirectStandardError "$runDir/patterns-$stamp.err"
        }
    }
    $winningEligible = (Test-Path "$winningDir/register.json") -and (Get-Content "$winningDir/register.json" -Raw | ConvertFrom-Json).eligible
    if ($winningEligible -and -not $winningJobs.Count -and -not (Test-Path "$winningDir/roots-29003.json") -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 2.5) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/qualify_winning_starts37.py','capture') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/winning-capture-$stamp.out" -RedirectStandardError "$runDir/winning-capture-$stamp.err"
    }
    if ((Test-Path "$suffixDir/dev/400000-29003/metrics.json") -and -not (Test-Path "$suffixDir/retired.json") -and -not (Test-Path "$suffixDir/continue-after-400000.json")) {
        & $python -X utf8 scripts/review_suffix_milestone37.py
        if ($LASTEXITCODE -ne 0) {throw 'Could not apply the frozen suffix continuation rule.'}
    }
    if (-not $deferredJobs.Count -and (Test-Path "$deferredDir/protocol.json") -and -not (Test-Path "$deferredDir/completed.json") -and -not (Test-Path "$deferredDir/retired.json")) {
        $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        if ($free -ge 2.5) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_deferred_economy37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/deferred-economy-$stamp.out" -RedirectStandardError "$runDir/deferred-economy-$stamp.err"
        }
    }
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
    if (-not $groupWorkers.Count -and (Test-Path "$groupDir/native-collector-smoke.json") -and (Test-Path "$adapterDir/completed.json") -and -not (Test-Path "$groupDir/completed.json") -and -not (Test-Path "$groupDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_grouped_recruit37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/group-$stamp.out" -RedirectStandardError "$runDir/group-$stamp.err"
    }
    if (-not $groupEval.Count -and (Test-Path "$groupDir/weight-19001-50000.json") -and -not (Test-Path "$groupDir/dev/400000-29003/metrics.json") -and -not (Test-Path "$groupDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_grouped_recruit37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/group-dev-$stamp.out" -RedirectStandardError "$runDir/group-dev-$stamp.err"
    }
    $componentDir = Join-Path $validationDir 'grouped-50000-components'
    if (-not $components.Count -and (Test-Path "$componentDir/protocol.json") -and -not (Test-Path "$componentDir/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/diagnose_operating_components37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/components-$stamp.out" -RedirectStandardError "$runDir/components-$stamp.err"
    }
    if (-not $mix.Count -and (Test-Path "$mixDir/protocol.json") -and -not (Test-Path "$mixDir/completed.json") -and -not (Test-Path "$mixDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_recruit_field_mix37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/mix-$stamp.out" -RedirectStandardError "$runDir/mix-$stamp.err"
    }
    if (-not $invest.Count -and (Test-Path "$investDir/protocol.json") -and -not (Test-Path "$investDir/completed.json") -and -not (Test-Path "$investDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_investment_gate37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/investment-gate-$stamp.out" -RedirectStandardError "$runDir/investment-gate-$stamp.err"
    }
    if (-not $turnJobs.Count -and (Test-Path "$turnDir/native-smoke.json") -and (Test-Path "$warbandDir/completed.json") -and -not (Test-Path "$turnDir/completed.json") -and -not (Test-Path "$turnDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_recruit_turn_options37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/turn-options-$stamp.out" -RedirectStandardError "$runDir/turn-options-$stamp.err"
    }
    if (-not $shopJobs.Count -and (Test-Path "$shopDir/protocol.json") -and -not (Test-Path "$shopDir/completed.json") -and -not (Test-Path "$shopDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_shop_targets37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/shop-target-$stamp.out" -RedirectStandardError "$runDir/shop-target-$stamp.err"
    }
    if (-not $creditJobs.Count -and (Test-Path "$creditDir/native-smoke.json") -and ((Test-Path "$investDir/completed.json") -or (Test-Path "$investDir/retired.json")) -and -not (Test-Path "$creditDir/completed.json") -and -not (Test-Path "$creditDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_turn_credit37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/turn-credit-$stamp.out" -RedirectStandardError "$runDir/turn-credit-$stamp.err"
    }
    if (-not $undoJobs.Count -and (Test-Path "$undoDir/protocol.json") -and -not (Test-Path "$undoDir/completed.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/diagnose_recruit_undo37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/undo-$stamp.out" -RedirectStandardError "$runDir/undo-$stamp.err"
    }
    if (-not $fullBoardJobs.Count -and (Test-Path "$fullBoardDir/native-smoke.json") -and (Test-Path "$shopDir/retired.json") -and -not (Test-Path "$fullBoardDir/completed.json") -and -not (Test-Path "$fullBoardDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_full_board37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/full-board-$stamp.out" -RedirectStandardError "$runDir/full-board-$stamp.err"
    }
    $releasedSlot = @($turnDir,$creditDir,$fullBoardDir | Where-Object { (Test-Path "$_/retired.json") -or (Test-Path "$_/completed.json") })
    if (-not $lateJobs.Count -and $releasedSlot.Count -gt 0 -and (Test-Path "$lateDir/native-smoke.json") -and -not (Test-Path "$lateDir/completed.json") -and -not (Test-Path "$lateDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_late_conversion37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/late-conversion-$stamp.out" -RedirectStandardError "$runDir/late-conversion-$stamp.err"
    }
    # Reserve the first released worker slot for the registered late-game curriculum.
    $jointSlots = @($turnDir,$creditDir,$fullBoardDir,$lateDir | Where-Object { (Test-Path "$_/retired.json") -or (Test-Path "$_/completed.json") })
    if (-not $anchoredJobs.Count -and $jointSlots.Count -ge 2 -and (Test-Path "$anchoredDir/float32-smoke.json") -and -not (Test-Path "$anchoredDir/completed.json") -and -not (Test-Path "$anchoredDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_anchored_recruit37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/anchored-recruit-$stamp.out" -RedirectStandardError "$runDir/anchored-recruit-$stamp.err"
    }
    $postPayment = Join-Path (Split-Path $ledgerDir) 'economic-postpayment-24'
    $postQueued = (Test-Path "$postPayment/protocol.json") -and -not (Test-Path "$postPayment/results.json")
    $techTransfer = Join-Path (Split-Path $ledgerDir) 'native-tech-trades-v1/transfer'
    $techQueued = (Test-Path "$techTransfer/observation-check.json") -and -not (Test-Path "$techTransfer/results.json")
    $peerFinalGains = @(foreach ($s in 19001,29003) {
        $metric = "$peerDir/dev/1200000-$s/metrics.json"
        if (Test-Path $metric) {
            $result = Get-Content $metric -Raw | ConvertFrom-Json
            if ($result.paid_games -gt 0 -and $result.vs_parent."parent-$s".gain -gt 0) { $result.vs_parent."parent-$s".gain }
        }
    })
    $peerExamQueued = $peerFinalGains.Count -eq 2 -and ($peerFinalGains | Measure-Object -Average).Average -ge 0.10 -and -not (Test-Path "$validationDir/peer-recruit-1200000/results.json")
    $reserveExam = $stageJobs.Count -and $economyJobs.Count -and ($validation.Count -or $postQueued -or $peerExamQueued -or $techQueued)
    # A fourth short overlap is feasible on this host when the measured resources permit.
    # Keep a complete optimizer update's host/GPU buffers free before dispatch.
    $osFree = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
    $gpuFree = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)
    } else { 0 }
    $roomForOverlap = $osFree -ge 5.25 -and $gpuFree -ge 7500
    $roomForEvaluation = $osFree -ge 4.50 -and $gpuFree -ge 3200
    $economicDone = (Test-Path "$economyDir/completed.json") -or (Test-Path "$economyDir/retired.json")
    $stagedDone = (Test-Path "$stageDir/completed.json") -or (Test-Path "$stageDir/retired.json")
    $shortCycleOverlap = -not $validation.Count -and (Test-Path "$validationDir/high-tier-suffix-100000/paired-controls.json") -and $roomForEvaluation
    if (($economicDone -or $stagedDone -or $shortCycleOverlap) -and -not $cycleJobs.Count -and (Test-Path "$cycleDir/native-smoke.json") -and -not (Test-Path "$cycleDir/completed.json") -and -not (Test-Path "$cycleDir/retired.json") -and ($roomForEvaluation -or -not $validation.Count)) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_hand_cycle37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/hand-cycle-$stamp.out" -RedirectStandardError "$runDir/hand-cycle-$stamp.err"
        return
    }
    if ($roomForOverlap) { $reserveExam = $false }
    $launchedSuffix = $false
    if (-not $reserveExam -and -not $suffixReviewPending -and -not $residualJobs.Count -and -not $suffixJobs.Count -and -not $peerJobs.Count -and ((Test-Path "$peerDir/retired.json") -or (Test-Path "$peerDir/completed.json")) -and (Test-Path "$suffixDir/optimizer-smoke.json") -and -not (Test-Path "$suffixDir/completed.json") -and -not (Test-Path "$suffixDir/retired.json")) {
        $launchedSuffix = $true
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_high_tier_suffix37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/high-tier-suffix-$stamp.out" -RedirectStandardError "$runDir/high-tier-suffix-$stamp.err"
    }
    $suffixFinished = (Test-Path "$suffixDir/completed.json") -or (Test-Path "$suffixDir/retired.json") -or $suffixReviewPending
    $residualGate = (Test-Path "$residualDir/dev/400000-19001/starting-policy-and-controls.json") -and (Test-Path "$residualDir/dev/400000-29003/starting-policy-and-controls.json") -and -not (Test-Path "$residualDir/continue-after-400000.json")
    if (-not $reserveExam -and $suffixFinished -and -not $residualGate -and -not $suffixJobs.Count -and -not $peerJobs.Count -and -not $residualJobs.Count -and (Test-Path "$residualDir/optimizer-smoke.json") -and -not (Test-Path "$residualDir/completed.json") -and -not (Test-Path "$residualDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_economic_residual37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/economic-residual-$stamp.out" -RedirectStandardError "$runDir/economic-residual-$stamp.err"
        $launchedSuffix = $true
    }
    if (-not $economyJobs.Count -and -not $timewarpJobs.Count -and ((Test-Path "$timewarpDir/retired.json") -or (Test-Path "$timewarpDir/completed.json")) -and (Test-Path "$economyDir/native-smoke.json") -and -not (Test-Path "$economyDir/completed.json") -and -not (Test-Path "$economyDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_opening_economy37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/opening-economy-$stamp.out" -RedirectStandardError "$runDir/opening-economy-$stamp.err"
    }
    if (-not $stageJobs.Count -and -not $economyJobs.Count -and ((Test-Path "$economyDir/completed.json") -or (Test-Path "$economyDir/retired.json")) -and (Test-Path "$stageDir/native-smoke.json") -and -not (Test-Path "$stageDir/completed.json") -and -not (Test-Path "$stageDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_economic_stages37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/economic-stages-$stamp.out" -RedirectStandardError "$runDir/economic-stages-$stamp.err"
    }
    if (-not $timewarpJobs.Count -and (Test-Path "$fullBoardDir/retired.json") -and (Test-Path "$timewarpDir/native-smoke.json") -and -not (Test-Path "$timewarpDir/completed.json") -and -not (Test-Path "$timewarpDir/retired.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_timewarp_choices37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/timewarp-choice-$stamp.out" -RedirectStandardError "$runDir/timewarp-choice-$stamp.err"
    }
    # Only one full-size neural PPO optimizer uses this machine at a time.
    if (-not $anchoredJobs.Count -and -not $peerJobs.Count -and ((Test-Path "$anchoredDir/completed.json") -or (Test-Path "$anchoredDir/retired.json")) -and (Test-Path "$peerDir/optimizer-smoke.json") -and -not (Test-Path "$peerDir/completed.json") -and -not (Test-Path "$peerDir/retired.json")) {
        $peerEntry = if (Test-Path "$peerDir/collector-amendment.json") {
            if (-not (Test-Path "$peerDir/collector-amendment-fixture.json")) {throw "Peer boundary repair has not passed its reproducing cohort."}
            'scripts/resume_peer_recruit37.py'
        } else {'scripts/train_peer_recruit37.py'}
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8',$peerEntry) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/peer-recruit-$stamp.out" -RedirectStandardError "$runDir/peer-recruit-$stamp.err"
    }
    # Forks and 40-source evaluation share the temporary evaluation slot.
    if ($forkJobs.Count) {return}
    if (-not $validation.Count -and (Test-Path "$trajectoryDir/data-complete.json") -and (Test-Path "$trajectoryDir/non-tie-gradient-fixture.json") -and -not (Test-Path "$trajectoryDir/trained.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/train_trajectory_preferences37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/trajectory-fit-$stamp.out" -RedirectStandardError "$runDir/trajectory-fit-$stamp.err"
        return
    }
    if (-not $validation.Count -and (Test-Path "$trajectoryDir/trained.json") -and -not (Test-Path "$trajectoryDir/normal/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_trajectory_preferences37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/trajectory-normal-$stamp.out" -RedirectStandardError "$runDir/trajectory-normal-$stamp.err"
        return
    }
    if (-not $validation.Count -and (Test-Path "$mixedTableDir/coverage-protocol.json") -and -not (Test-Path "$mixedTableDir/coverage.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/check_mixed_table_coverage37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/mixed-table-$stamp.out" -RedirectStandardError "$runDir/mixed-table-$stamp.err"
        return
    }
    if (-not $winningJobs.Count -and (Test-Path "$winningDir/roots-29003.json") -and -not (Test-Path "$winningDir/results.json")) {
        $headroom = -not $validation.Count
        if (-not $headroom -and $validation.Count -le 2 -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
            $vram = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
            $headroom = [int]$vram[0] -ge 3584 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -ge 5.5
        }
        if ($headroom) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/qualify_winning_starts37.py','evaluate') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/winning-eval-$stamp.out" -RedirectStandardError "$runDir/winning-eval-$stamp.err"
            return
        }
    }
    if (-not $validation.Count -and (Test-Path "$fieldCalibration/native-fixture.json") -and -not (Test-Path "$fieldCalibration/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/compare_recorded_end37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/field-calibration-$stamp.out" -RedirectStandardError "$runDir/field-calibration-$stamp.err"
        return
    }
    if (-not $validation.Count -and (Test-Path "$midgameDir/protocol.json") -and (Test-Path "$validationDir/hand-cycle-12/paired-controls.json") -and -not (Test-Path "$midgameDir/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/check_midgame_investment37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/midgame-investment-$stamp.out" -RedirectStandardError "$runDir/midgame-investment-$stamp.err"
        return
    }
    if (-not $validation.Count) {
        foreach ($level in 16,48) {
            if (Test-Path "$deferredDir/normal-$level/results.json") {continue}
            $eligible = @(foreach ($seed in 19001,29003) {
                $file = Join-Path "$deferredDir/$seed" ('held-{0:000}.json' -f $level)
                if (Test-Path $file) {
                    $v = Get-Content $file -Raw | ConvertFrom-Json
                    if ($v.changed -gt 0 -and $v.gain -ge 0) {$seed}
                }
            })
            if ($eligible.Count -eq 2) {
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_deferred_economy37.py',$level) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/deferred-eval-$stamp.out" -RedirectStandardError "$runDir/deferred-eval-$stamp.err"
                return
            }
        }
    }
    if (-not $validation.Count) {
        foreach ($level in 8,24,64) {
            if (Test-Path "$validationDir/warband-patterns-$level/paired-controls.json") {continue}
            $patternGains = @(foreach ($seed in 19001,29003) {
                $file = "$patternDir/dev/$level-$seed/metrics.json"
                if (Test-Path $file) {
                    $r = Get-Content $file -Raw | ConvertFrom-Json
                    $gain = $r.paired."parent-$seed".estimate[0]
                    if ($r.paid_games -gt 0 -and $r.changes_against_economic_at_same_state -gt 0 -and $gain -gt 0 -and $r.paired.economic.estimate[0] -gt 0) {$gain}
                }
            })
            if ($patternGains.Count -eq 2 -and ($patternGains | Measure-Object -Average).Average -ge .10) {
                Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_warband_patterns37.py',$level) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/patterns-eval-$stamp.out" -RedirectStandardError "$runDir/patterns-eval-$stamp.err"
                return
            }
        }
    }
    if (-not $validation.Count -and -not $donorJobs.Count -and (Test-Path "$validationDir/late-conversion-12/shared-donor.json") -and (Test-Path "$forkDir/protocol.json") -and -not (Test-Path "$forkDir/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/measure_donor_investment37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/donor-investment-$stamp.out" -RedirectStandardError "$runDir/donor-investment-$stamp.err"
        return
    }
    $purchaseDir = Join-Path (Split-Path $ledgerDir) 'purchase-investment-v1'
    if (-not $validation.Count -and -not $donorJobs.Count -and (Test-Path "$validationDir/anchored-recruit-100000/shared-donor.json") -and (Test-Path "$purchaseDir/protocol.json") -and -not (Test-Path "$purchaseDir/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/measure_purchase_investment37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/purchase-investment-$stamp.out" -RedirectStandardError "$runDir/purchase-investment-$stamp.err"
        return
    }
    if (-not $donorJobs.Count -and (Test-Path "$validationDir/controls/composition-29003-generation48/design.json")) {
        $next = Get-ChildItem $validationDir -Directory | Where-Object { $_.Name -match '^(full-board|late-conversion|anchored-recruit)-\d+$' -and (Test-Path (Join-Path $_.FullName 'results.json')) -and -not (Test-Path (Join-Path $_.FullName 'shared-donor.json')) } | Sort-Object Name | Select-Object -First 1
        if ($next) {
            Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_operating_donor37.py',$next.Name) -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/donor-development-$stamp.out" -RedirectStandardError "$runDir/donor-development-$stamp.err"
        }
    }
    $smallLearners = [int]($stageJobs.Count -gt 0) + [int]($economyJobs.Count -gt 0) + [int]($cycleJobs.Count -gt 0) + [int]($patternJobs.Count -gt 0)
    if ($smallLearners -ge 2 -and ($peerJobs.Count -or $suffixJobs.Count -or $residualJobs.Count -or $launchedSuffix) -and ($smallLearners -ge 3 -or $launchedSuffix -or -not $roomForEvaluation)) { return }
    if (-not $validation.Count -and $postQueued -and -not $peerExamQueued) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/check_postinvestment_policy37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/postpayment-$stamp.out" -RedirectStandardError "$runDir/postpayment-$stamp.err"
        return
    }
    if (-not $validation.Count -and $techQueued -and -not $peerExamQueued -and -not $postQueued) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/evaluate_native_tech_trades37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/tech-transfer-$stamp.out" -RedirectStandardError "$runDir/tech-transfer-$stamp.err"
        return
    }
    $peerFresh = Join-Path $validationDir 'peer-recruit-400000-fresh'
    if (-not $validation.Count -and (Test-Path "$peerFresh/design.json") -and -not (Test-Path "$peerFresh/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/recheck_peer_progress37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/peer-fresh-$stamp.out" -RedirectStandardError "$runDir/peer-fresh-$stamp.err"
        return
    }
    $economicParts = Join-Path (Split-Path $ledgerDir) 'opening-economy-24-components'
    if (-not $validation.Count -and (Test-Path "$economicParts/protocol.json") -and (Test-Path "$validationDir/opening-economy-24/paired-donor.json") -and -not (Test-Path "$economicParts/results.json")) {
        Start-Process -FilePath $python -ArgumentList @('-u','-X','utf8','scripts/compare_economic_components37.py') -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/economic-components-$stamp.out" -RedirectStandardError "$runDir/economic-components-$stamp.err"
        return
    }
    if (-not $validation.Count) {
        $nextCheck = $null
        if ((Test-Path "$validationDir/high-tier-suffix-400000/results.json") -and -not (Test-Path "$validationDir/high-tier-suffix-400000/paired-controls.json")) {
            $nextCheck = @{kind='high-tier-suffix'; level=400000}
        }
        foreach ($protocol in (Get-ChildItem -Path "$validationDir/*/protocol.json" -ErrorAction SilentlyContinue)) {
            if ($nextCheck) {break}
            if ($protocol.DirectoryName -like '*-components') { continue }
            if (Test-Path (Join-Path $protocol.DirectoryName 'results.json')) { continue }
            $nextCheck = Get-Content $protocol.FullName -Raw | ConvertFrom-Json
            break
        }
        if (-not $nextCheck) {
            $candidates = @(
                @{kind='episodic'; levels=@(8,16); dir=$adapterDir}
                @{kind='warband'; levels=@(0,8,24,48); dir=$warbandDir}
                @{kind='grouped'; levels=@(50000,150000,400000); dir=$groupDir}
                @{kind='field-mix'; levels=@(100000,300000,600000); dir=$mixDir}
                @{kind='investment-gate'; levels=@(8,24,48); dir=$investDir}
                @{kind='turn-options'; levels=@(12,36,60); dir=$turnDir}
                @{kind='anchored-recruit'; levels=@(100000,400000,1200000); dir=$anchoredDir}
                @{kind='peer-recruit'; levels=@(100000,400000,1200000); dir=$peerDir}
                @{kind='high-tier-suffix'; levels=@(100000,400000,1200000); dir=$suffixDir}
                @{kind='economic-residual'; levels=@(100000,400000,1200000); dir=$residualDir}
                @{kind='opening-economy'; levels=@(8,24,72); dir=$economyDir}
                @{kind='economic-stages'; levels=@(20,60,160); dir=$stageDir}
                @{kind='hand-cycle'; levels=@(12,36,84); dir=$cycleDir}
                @{kind='timewarp-choice'; levels=@(12,36,96); dir=$timewarpDir}
                @{kind='late-conversion'; levels=@(12,36,96); dir=$lateDir}
                @{kind='full-board'; levels=@(8,24,64); dir=$fullBoardDir}
                @{kind='turn-credit'; levels=@(16,48,128); dir=$creditDir}
                @{kind='shop-target'; levels=@(12,32,64); dir=$shopDir}
            )
            foreach ($candidate in $candidates) {
                foreach ($level in $candidate.levels) {
                    if (Test-Path "$validationDir/$($candidate.kind)-$level/results.json") { continue }
                    $positive = @(foreach ($seed in 19001,29003) {
                        $file = if ($candidate.kind -in @('grouped','field-mix','investment-gate','turn-options','shop-target','turn-credit','full-board','late-conversion','anchored-recruit','peer-recruit','timewarp-choice','opening-economy','economic-stages','high-tier-suffix','economic-residual','hand-cycle')) {
                            Join-Path $candidate.dir "dev/$level-$seed/metrics.json"
                        } else {
                            Join-Path $candidate.dir ('{0}/evaluation-{1:000}.json' -f $seed,$level)
                        }
                        if (Test-Path $file) {
                            $stats = Get-Content $file -Raw | ConvertFrom-Json
                            $stageChoice = $candidate.kind -ne 'economic-stages' -or @($stats.stage_modes.PSObject.Properties | Where-Object { ($_.Value[1] + $_.Value[2] + $_.Value[3]) -gt 0 }).Count -gt 0
                            $residualChoice = $true
                            if ($candidate.kind -eq 'economic-residual') {
                                $ref = Join-Path (Split-Path $file) 'starting-policy-and-controls.json'
                                $residualChoice = (Test-Path $ref) -and ((Get-Content $ref -Raw | ConvertFrom-Json).paired.economic_initial.estimate[0] -gt 0)
                            }
                            $cycleChoice = $candidate.kind -ne 'hand-cycle' -or (($stats.cycle_events.deployment_seen -gt 0) -and ($stats.vs_parent.economic.gain -gt 0))
                            if ($cycleChoice -and $residualChoice -and $stageChoice -and ($candidate.kind -ne 'timewarp-choice' -or ($stats.learned_candidate -and $stats.changed_visits -gt 0)) -and ($candidate.kind -ne 'full-board' -or $stats.learned_candidate) -and $stats.paid_games -gt 0 -and $stats.vs_parent."parent-$seed".gain -gt 0) { $stats.vs_parent."parent-$seed".gain }
                        }
                    })
                    if ($positive.Count -eq 2 -and ($candidate.kind -notin @('field-mix','investment-gate','turn-options','shop-target','turn-credit','full-board','late-conversion','anchored-recruit','peer-recruit','timewarp-choice','opening-economy','economic-stages','high-tier-suffix','economic-residual','hand-cycle') -or ($positive | Measure-Object -Average).Average -ge 0.10)) {
                        $nextCheck = @{kind=$candidate.kind; level=$level}
                        break
                    }
                }
                if ($nextCheck) { break }
            }
        }
        if ($nextCheck) {
            $arguments = if ($nextCheck.kind -eq 'hand-cycle') {
                @('-u','-X','utf8','scripts/evaluate_hand_cycle37.py',$nextCheck.level)
            } elseif ($nextCheck.kind -eq 'economic-residual') {
                @('-u','-X','utf8','scripts/evaluate_economic_residual37.py',$nextCheck.level)
            } elseif ($nextCheck.kind -eq 'high-tier-suffix') {
                @('-u','-X','utf8','scripts/evaluate_high_tier_suffix37.py',$nextCheck.level)
            } elseif ($nextCheck.kind -eq 'economic-stages') {
                @('-u','-X','utf8','scripts/evaluate_economic_stages37.py',$nextCheck.level)
            } elseif ($nextCheck.kind -eq 'opening-economy') {
                @('-u','-X','utf8','scripts/evaluate_opening_economy37.py',$nextCheck.level)
            } elseif ($nextCheck.kind -eq 'timewarp-choice') {
                @('-u','-X','utf8','scripts/evaluate_timewarp_choices37.py',$nextCheck.level)
            } elseif ($nextCheck.kind -eq 'peer-recruit') {
                @('-u','-X','utf8','scripts/evaluate_peer_recruit37.py',$nextCheck.level)
            } elseif ($nextCheck.kind -in @('field-mix','investment-gate','turn-options','shop-target','turn-credit','full-board','late-conversion','anchored-recruit')) {
                @('-u','-X','utf8','scripts/evaluate_field_mix_validation37.py',$nextCheck.level,'--kind',$nextCheck.kind)
            } else {
                @('-u','-X','utf8','scripts/evaluate_operating_validation37.py',$nextCheck.kind,$nextCheck.level)
            }
            Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $workspace -WindowStyle Hidden -RedirectStandardOutput "$runDir/validation-$stamp.out" -RedirectStandardError "$runDir/validation-$stamp.err"
        }
    }
}
if ($Action -eq 'status') {
    [pscustomobject]@{job='paid-contenders';workers=@($contenderWorkers|Select-Object ProcessId,CommandLine);selections=@(Get-ChildItem "$contenderDir/*/selection-*.json" -ErrorAction SilentlyContinue).Count;futures=@(Get-ChildItem "$contenderDir/*/new-futures-*.json.gz" -ErrorAction SilentlyContinue).Count;finished=(Test-Path "$contenderDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='recurring-recipient';workers=@($recipientWorkers|Select-Object ProcessId,CommandLine);verified=@(Get-ChildItem "$recipientDir/*/archive-*.json.gz" -ErrorAction SilentlyContinue).Count;finished=(Test-Path "$recipientDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='recurring-recipient-policy';workers=@($recipientFitWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$recipientFitDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;locked=(Test-Path "$recipientFitDir/locked.json");evaluated=(Test-Path "$recipientFitDir/evaluation/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='native-economic-transfer';workers=@($transferEcoWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$transferEcoDir/*/*/*.json.gz" -ErrorAction SilentlyContinue).Count;finished=(Test-Path "$transferEcoDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='native-implicit-value';workers=@($implicitWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$implicitDir/*/data-*.json" -ErrorAction SilentlyContinue).Count;epochs=@(Get-ChildItem "$implicitDir/*/*/epoch-*.json" -ErrorAction SilentlyContinue).Count;data_locked=(Test-Path "$implicitDir/data-lock.json");policies_locked=(Test-Path "$implicitDir/locked.json");evaluated=(Test-Path "$implicitDir/evaluation/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='native-round-options';workers=@($roundOptionWorkers|Select-Object ProcessId,CommandLine);epochs=@(Get-ChildItem "$roundOptionDir/*/epoch-*.json" -ErrorAction SilentlyContinue).Count;policies_locked=(Test-Path "$roundOptionDir/locked.json");evaluated=(Test-Path "$roundOptionDir/execution/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='native-option-values';workers=@($optionValueWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$optionValueDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;fits=@(Get-ChildItem "$optionValueDir/*/fit-*.json" -ErrorAction SilentlyContinue).Count;policies_locked=(Test-Path "$optionValueDir/locked.json");evaluated=(Test-Path "$optionValueDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='round-route-repeatability';workers=@($optionRepeatWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$optionValueDir/future-check/*/block-*.json" -ErrorAction SilentlyContinue).Count;evaluated=(Test-Path "$optionValueDir/future-check/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='native-menu-exits';workers=@($menuExitWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$menuExitDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;epochs=@(Get-ChildItem "$menuExitDir/*/*/epoch-*.json" -ErrorAction SilentlyContinue).Count;evaluated=(Test-Path "$menuExitDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='menu-transfer';workers=@($menuTransferWorkers|Select-Object ProcessId,CommandLine);parent_blocks=@(Get-ChildItem "$menuExitDir/transfer/parents/*/*/*.json" -ErrorAction SilentlyContinue).Count;validation_blocks=@(Get-ChildItem "$menuExitDir/transfer/validation/*/*/*.json" -ErrorAction SilentlyContinue).Count} | ConvertTo-Json -Compress
    [pscustomobject]@{job='menu-investment';workers=@($menuInvestmentWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$menuExitDir/investment/exact-inference/*/*/*.json" -ErrorAction SilentlyContinue).Count;evaluated=(Test-Path "$menuExitDir/investment/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='midgame-stopping';workers=@($stoppingWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$stoppingDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;engineering=(Test-Path "$stoppingDir/engineering.json");evaluated=(Test-Path "$stoppingDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='postpaid-target-operating-policy';workers=@($postpaidWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$postpaidDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;engineering=(Test-Path "$postpaidDir/engineering.json");screened=(Test-Path "$postpaidDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='lobby-midgame-specialists';workers=@($specialistWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$specialistDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;engineering=(Test-Path "$specialistDir/29003/engineering.json");screened=(Test-Path "$specialistDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='postpayment-sibling-credit';workers=@($postCreditWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$postCreditDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;screened=(Test-Path "$postCreditDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='mature-postpayment-continuation';workers=@($matureWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$matureDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;registered=(Test-Path "$matureDir/protocol.json");screened=(Test-Path "$matureDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='postpayment-ppo';workers=@($paidPpoWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$paidPpoDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;registered=(Test-Path "$paidPpoDir/protocol.json");locked=(Test-Path "$paidPpoDir/locked.json");screened=(Test-Path "$paidPpoDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='purchase-horizon';workers=@($purchaseHorizonWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$purchaseHorizonDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;weights=@(Get-ChildItem "$purchaseHorizonDir/*/*-weights.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$purchaseHorizonDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='recruit-pair-goals';workers=@($pairSkillWorkers|Select-Object ProcessId,CommandLine);epochs=@(Get-ChildItem "$pairSkillDir/*/*/epoch-*.json" -ErrorAction SilentlyContinue).Count;normal_blocks=@(Get-ChildItem "$pairSkillDir/development/*/*/block-*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$pairSkillDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='sale-financed-purchase';workers=@($saleFinanceWorkers|Select-Object ProcessId,CommandLine);engineering=(Test-Path "$saleFinanceDir/engineering.json");blocks=@(Get-ChildItem "$saleFinanceDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;models=(Test-Path "$saleFinanceDir/models.json");complete=(Test-Path "$saleFinanceDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='normal-market-40-development';workers=@($marketTransferWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$marketTransferDir/*/*/*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$marketTransferDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='routed-market-ppo';workers=@($routedMarketWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$routedMarketDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;locked=(Test-Path "$routedMarketDir/locked.json");evaluated=(Test-Path "$routedMarketDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='routed-payment-attribution';workers=@($routedPaymentWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$routedPaymentDir/*/17*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$routedPaymentDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='market-donor-continuation';workers=@($marketDonorWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$marketDonorDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$marketDonorDir/closed.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='routed-payment-stopping';workers=@($routedStoppingWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$routedStoppingDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;models=(Test-Path "$routedStoppingDir/models.json");complete=((Test-Path "$routedStoppingDir/results.json") -or (Test-Path "$routedStoppingDir/insufficient.json"))} | ConvertTo-Json -Compress
    [pscustomobject]@{job='routed-timewarp';workers=@($seasonalWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$seasonalDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;complete=((Test-Path "$seasonalDir/results.json") -or (Test-Path "$seasonalDir/insufficient.json"))} | ConvertTo-Json -Compress
    [pscustomobject]@{job='postinvestment-card-trades';workers=@($cardTradesWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$cardTradesDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;locked=(Test-Path "$cardTradesDir/locked.json");complete=((Test-Path "$cardTradesDir/development/results.json") -or (Test-Path "$cardTradesDir/insufficient.json"))} | ConvertTo-Json -Compress
    [pscustomobject]@{job='learned-timewarp-visits';workers=@($seasonalChooserWorkers|Select-Object ProcessId,CommandLine);receipts=@(Get-ChildItem "$seasonalChooserDir/*/*/*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$seasonalChooserDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='source-cohort-qualification';workers=@($sourceCohortWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$sourceCohortDir/*/*/*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$sourceCohortDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='source-cohort-training';workers=@($cohortLearningWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$cohortLearningDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;locked=(Test-Path "$cohortLearningDir/locked.json");complete=(Test-Path "$cohortLearningDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='repeated-freeze-market';workers=@($frozenMarketWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$frozenMarketDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;engineering=@(Get-ChildItem "$frozenMarketDir/*/engineering.json" -ErrorAction SilentlyContinue).Count;locked=(Test-Path "$frozenMarketDir/locked.json");complete=(Test-Path "$frozenMarketDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='matched-funding-continuation';workers=@($matchedMarketWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$matchedMarketDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;locked=(Test-Path "$matchedMarketDir/locked.json");testing_blocks=@(Get-ChildItem "$matchedMarketDir/assessment/*/block-*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$matchedMarketDir/assessment/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='normal-market-operator';workers=@($marketOperatorWorkers|Select-Object ProcessId,CommandLine);engineering=(Test-Path "$marketOperatorDir/29003/prefix-engineering.json");blocks=@(Get-ChildItem "$marketOperatorDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;scheduled=64;complete=(Test-Path "$marketOperatorDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='early-recruit-paths';workers=@($earlyPathWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$earlyPathsDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;scheduled=64;complete=(Test-Path "$earlyPathsDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='reverse-recruit';workers=@($reverseWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$reverseDir/captures/*/*.json" -ErrorAction SilentlyContinue).Count;updates=@(Get-ChildItem "$reverseDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;end=448;evaluated=(Test-Path "$reverseDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='first-place-prefix';workers=@($firstPrefixWorkers|Select-Object ProcessId,CommandLine);pairs=@(Get-ChildItem "$firstPrefixDir/*/futures-*.json.gz" -ErrorAction SilentlyContinue).Count;finished=(Test-Path "$firstPrefixDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='sustained-investment';workers=@($sustainedWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$sustainedDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;interim=(Test-Path "$sustainedDir/interim/results.json");retired=(Test-Path "$sustainedDir/retired.json");endpoint=(Test-Path "$sustainedDir/endpoint/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='gem-economy';workers=@($gemWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$gemDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=512;locked=(Test-Path "$gemDir/locked.json");retired=(Test-Path "$gemDir/retired.json");evaluation=(Test-Path "$gemDir/evaluation/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='recorded-operation-training';worker_pids=@($operationTrainingJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$operationTrainingDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=1024;engineered=(Test-Path "$operationTrainingDir/engineering.json");complete=(Test-Path "$operationTrainingDir/dev/results.json")} | ConvertTo-Json -Compress
    $memory = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    [pscustomobject]@{job='host-memory';available_ram_gib=[Math]::Round($memory.AvailableMBytes/1024,2);available_commit_gib=[Math]::Round(($memory.CommitLimit-$memory.CommittedBytes)/1GB,2);gpu_research_worker_cap=2;global_pause=(Test-Path $pauseFile)} | ConvertTo-Json -Compress
    [pscustomobject]@{job='central-critic-qualification';worker_pids=@($centralJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$centralDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=96;closed=(Test-Path "$centralDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='correlated-recruit-modes';worker_pids=@($modeJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$modeDir/*/windows-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=96;locked=(Test-Path "$modeDir/locked.json");held=(Test-Path "$modeDir/held.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='public-standing-ppo';rejection_fixture=(Test-Path "$standingPpoDir/diagnostic-resolved.json");worker_pids=@($standingPpoJobs|Select-Object -ExpandProperty ProcessId);registered=(Test-Path "$standingPpoDir/protocol.json");updates=@(Get-ChildItem "$standingPpoDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=384;engineered=(Test-Path "$standingPpoDir/engineering.json");closed=((Test-Path "$standingPpoDir/normal/skipped.json") -or (Test-Path "$standingPpoDir/normal/results.json") -or (Test-Path "$standingPpoDir/retired.json"))} | ConvertTo-Json -Compress
    [pscustomobject]@{job='public-standing-value';worker_pids=@($standingJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$standingDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=96;complete=(Test-Path "$standingDir/qualified.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='golden-investment-order';worker_pids=@($goldenJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$goldenDir/*/order-[0-9][0-9][0-9].json.gz" -ErrorAction SilentlyContinue).Count;scheduled=96;engineered=(Test-Path "$goldenDir/engineering.json");complete=(Test-Path "$goldenDir/normal/results.json")} | ConvertTo-Json -Compress
    $courseQualified = if (Test-Path "$strengthDir/qualified.json") {(Get-Content -Raw "$strengthDir/qualified.json" | ConvertFrom-Json).use_course} else {$null}
    [pscustomobject]@{job='recorded-strength';worker_pids=@($strengthJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$strengthDir/*/*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=48;qualified=$courseQualified} | ConvertTo-Json -Compress
    [pscustomobject]@{job='shop-carry';worker_pids=@($carryJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$carryDir/phase-*/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=192;engineered=(Test-Path "$carryDir/engineering.json");complete=(Test-Path "$carryDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='round-memory-ppo';worker_pids=@($memoryJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$memoryDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;per_update=8192;milestones=@(32,96);first_screen=(Test-Path "$memoryDir/screen-032.json");fixed_screen=(Test-Path "$memoryDir/screen-096.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='spell-allocation';worker_pids=@($spellJobs|Select-Object -ExpandProperty ProcessId);panels=@(Get-ChildItem "$spellDir/*/panel-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=96;locked=(Test-Path "$spellDir/regimes-locked.json");held=(Test-Path "$spellDir/operating-held.json");closed=((Test-Path "$spellDir/retired.json") -or (Test-Path "$spellDir/normal/skipped.json") -or (Test-Path "$spellDir/normal/results.json"))} | ConvertTo-Json -Compress
    [pscustomobject]@{job='rival-persistence';worker_pids=@($rivalJobs|Select-Object -ExpandProperty ProcessId);sources=@(Get-ChildItem "$rivalDir/links/*.json" -ErrorAction SilentlyContinue).Count;scheduled=183;complete=(Test-Path "$rivalDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='survival-splitting';worker_pids=@($survivalJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$survivalDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=64;engineered=(Test-Path "$survivalDir/engineering.json");complete=(Test-Path "$survivalDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='outcome-batch-support';worker_pids=@($outcomeJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$outcomeDir/*/gradient-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=96;complete=(Test-Path "$outcomeDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='recurrent-payment-utilization';worker_pids=@($usageJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$usageDir/*/*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=36;complete=(Test-Path "$usageDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='legacy-observation-calibration';worker_pids=@($legacyCalJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$legacyCalDir/*/*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=24;closed=(Test-Path "$legacyCalDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='legacy-operation-transfer';worker_pids=@($legacyJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$legacyDir/normal/*/*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=56;engineered=(Test-Path "$legacyDir/engineering.json");closed=(Test-Path "$legacyDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='recruit-consequence-encoder';worker_pids=@($consequenceJobs|Select-Object -ExpandProperty ProcessId);epochs=@(Get-ChildItem "$consequenceDir/*/*/epoch-*.json" -ErrorAction SilentlyContinue).Count;scheduled=24;prepared=(Test-Path "$consequenceDir/prepared.json");closed=(Test-Path "$consequenceDir/held.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='consequence-encoder-ppo';worker_pids=@($consequencePpoJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$consequencePpoDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=384;registered=(Test-Path "$consequencePpoDir/protocol.json");held_gate=(Test-Path "$consequenceDir/held.json");skipped=(Test-Path "$consequencePpoDir/skipped.json");complete=(Test-Path "$consequencePpoDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='sequential-recruit-improvement';fit_pids=@($sequenceFitJobs|Select-Object -ExpandProperty ProcessId);eval_pids=@($sequenceEvalJobs|Select-Object -ExpandProperty ProcessId);prepared=@(Get-ChildItem "$sequenceImproveDir/*/data-*.json" -ErrorAction SilentlyContinue).Count;weights=@(Get-ChildItem "$sequenceImproveDir/*/weights.json" -ErrorAction SilentlyContinue).Count;held=(Test-Path "$sequenceImproveDir/held.json");closed=((Test-Path "$sequenceImproveDir/normal/results.json") -or (Test-Path "$sequenceImproveDir/normal/skipped.json"))} | ConvertTo-Json -Compress
    [pscustomobject]@{job='compact-full-recruit';worker_pids=@($compactJobs|Select-Object -ExpandProperty ProcessId);shards=@(Get-ChildItem "$compactDir/*/extra-*.json" -ErrorAction SilentlyContinue).Count;epochs=@(Get-ChildItem "$compactDir/*/distill-*.json" -ErrorAction SilentlyContinue).Count;online_updates=@(Get-ChildItem "$compactDir/*/online-*.json" -ErrorAction SilentlyContinue).Count;complete=(Test-Path "$compactDir/online/closed.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='contextual-shop-ppo';worker_pids=@($contextShopJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$contextShopDir/*/context/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=384;engineered=(Test-Path "$contextShopDir/engineering.json");complete=(Test-Path "$contextShopDir/dev/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='stratified-recruit-ppo';worker_pids=@($stratifiedJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$stratifiedDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=512;engineered=(Test-Path "$stratifiedDir/engineering.json");complete=(Test-Path "$stratifiedDir/dev/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='paid-deployment-followup';worker_pids=@($recordedJobs|Where-Object CommandLine -Match 'trace_compact_deployments37'|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$compactProbeDir/deployment-followup/*/*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=16;complete=(Test-Path "$compactProbeDir/deployment-followup/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='compact-384-entities';worker_pids=@($recordedJobs|Where-Object CommandLine -Match 'trace_compact_endpoint37'|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$compactDir/online/endpoint-entities/*/deployments/*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=12;complete=(Test-Path "$compactDir/online/endpoint-entities/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='paired-investment-fit';worker_pids=@($recordedJobs|Where-Object CommandLine -Match 'fit_paired_investment37'|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$pairedFitDir/*/prefix-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=256;models_locked=(Test-Path "$pairedFitDir/models.json");complete=(Test-Path "$pairedFitDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='early-investment-suffix';workers=@($earlyWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$earlyDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=128;locked=(Test-Path "$earlyDir/locked.json");comparison=(Test-Path "$earlyDir/evaluation/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='prompt-completion';workers=@($promptWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$promptDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=192;locked=(Test-Path "$promptDir/locked.json");comparison=(Test-Path "$promptDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='sequential-payment';workers=@($paymentWorkers|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$paymentDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=384;engineering=(Test-Path "$paymentDir/engineering.json");retired=(Test-Path "$paymentDir/retired.json");locked=(Test-Path "$paymentDir/locked.json");comparison=(Test-Path "$paymentDir/evaluation/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='paid-hand-exchange';workers=@($exchangeWorkers|Select-Object ProcessId,CommandLine);blocks=@(Get-ChildItem "$exchangeDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;scheduled=72;locked=(Test-Path "$exchangeDir/locked.json");comparison=(Test-Path "$exchangeDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='native-order-ppo';workers=@(($orderFit+$orderEval)|Select-Object ProcessId,CommandLine);updates=@(Get-ChildItem "$orderDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=1024;locked=(Test-Path "$orderDir/locked.json");initial=(Test-Path "$orderDir/evaluation/initial/results.json");parents=(Test-Path "$orderDir/evaluation/parents/results.json");endpoint=(Test-Path "$orderDir/evaluation/endpoint/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='corrected-native-recruit';workers=@($correctedJobs|Select-Object ProcessId,CommandLine);ordinary_updates=@(Get-ChildItem "$correctedDir/ordinary/*/update-*.json" -ErrorAction SilentlyContinue).Count;crown_updates=@(Get-ChildItem "$correctedDir/crown/*/update-*.json" -ErrorAction SilentlyContinue).Count;history_updates=@(Get-ChildItem "$correctedDir/*al/*/update-*.json" -ErrorAction SilentlyContinue).Count;filtered_variants_parked=$maskedStudiesParked} | ConvertTo-Json -Compress
    [pscustomobject]@{job='compact-long-recruit';worker_pids=@($compactLongJobs|Select-Object -ExpandProperty ProcessId);updates_beyond_384=@(Get-ChildItem "$compactLongDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;milestones=@(768,1536);blocked=(Test-Path "$compactLongDir/recovery-0579/blocked.json");closed=(Test-Path "$compactLongDir/closed.json");fresh_complete=(Test-Path "$compactLongDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='compact-crown-target';worker_pids=@($crownJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$crownDir/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=768;locked=(Test-Path "$crownDir/locked.json");complete=(Test-Path "$crownDir/development/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='adaptive-recorded-training';worker_pids=@($adaptiveJobs|Select-Object -ExpandProperty ProcessId);course=@(Get-ChildItem "$adaptiveDir/*/course/update-*.json" -ErrorAction SilentlyContinue).Count;normal_extension=@(Get-ChildItem "$adaptiveDir/*/normal/update-*.json" -ErrorAction SilentlyContinue).Count;engineered=(Test-Path "$adaptiveDir/engineering.json");complete=(Test-Path "$adaptiveDir/dev-384/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='compact-payment-probe';worker_pids=@($compactProbeJobs|Select-Object -ExpandProperty ProcessId);blocks=@(Get-ChildItem "$compactProbeDir/19001/*/*.json.gz","$compactProbeDir/29003/*/*.json.gz" -ErrorAction SilentlyContinue).Count;repaired_blocks=@(Get-ChildItem "$compactProbeDir/common-prefix-repair/*/*/*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled=80;complete=(Test-Path "$compactProbeDir/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='asymmetric-baseline-ppo';worker_pids=@($asymmetricJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$asymmetricDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=512;engineered=(Test-Path "$asymmetricDir/engineering.json");closed=(Test-Path "$asymmetricDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='survival-credit-ppo';worker_pids=@($survivalCreditJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$survivalCreditDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=512;engineered=(Test-Path "$survivalCreditDir/engineering.json");closed=(Test-Path "$survivalCreditDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='paid-shop-redraw';worker_pids=@($redrawJobs|Select-Object -ExpandProperty ProcessId);updates=@(Get-ChildItem "$redrawDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=384;closed=(Test-Path "$redrawDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='serial-rivals-ppo';worker_pids=@($serialJobs|Select-Object -ExpandProperty ProcessId);registered=(Test-Path "$serialDir/protocol.json");updates=@(Get-ChildItem "$serialDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled=256;engineered=(Test-Path "$serialDir/engineering.json");closed=((Test-Path "$serialDir/normal/results.json") -or (Test-Path "$serialDir/normal/skipped.json"))} | ConvertTo-Json -Compress
    [pscustomobject]@{job='recruit-intent-decoder';worker_pids=@($decoderJobs|Select-Object -ExpandProperty ProcessId);generations=@(Get-ChildItem "$decoderDir/*/*/gen-*.json" -ErrorAction SilentlyContinue).Count;scheduled=64;locked=(Test-Path "$decoderDir/locked.json");evaluated=(Test-Path "$decoderDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='round-growth';worker_pids=@($growthJobs|Select-Object -ExpandProperty ProcessId);weights_locked=(Test-Path "$growthDir/locked.json");held_complete=(Test-Path "$growthDir/held.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='native-action-returns';worker_pids=@($actionReturnJobs|Select-Object -ExpandProperty ProcessId);return_blocks=@(Get-ChildItem "$actionReturnDir/*/target-*.json" -ErrorAction SilentlyContinue).Count;prepared=(Test-Path "$actionReturnDir/qualification.json");trained=(Test-Path "$actionReturnDir/trained.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='growth-replacements';worker_pids=@($swapJobs|Select-Object -ExpandProperty ProcessId);engineering=(Test-Path "$swapDir/engineering.json");completed_blocks=@(Get-ChildItem "$swapDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled_blocks=96;held_complete=(Test-Path "$swapDir/held.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='effect-guided-operations';worker_pids=@($operJobs|Select-Object -ExpandProperty ProcessId);effect_forecast_fit=(Test-Path "$playDir/held.json");fixture=(Test-Path "$operDir/fixture.json");completed_generations=@(Get-ChildItem "$operDir/*/*/gen-*.json" -ErrorAction SilentlyContinue).Count;scheduled_generations=80;normal_complete=(Test-Path "$operDir/screen.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='hero-operations';worker_pids=@($heroJobs|Select-Object -ExpandProperty ProcessId);completed_blocks=@(Get-ChildItem "$heroDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled_blocks=96;weights_locked=(Test-Path "$heroDir/locked.json");held_complete=(Test-Path "$heroDir/held.json");normal_complete=(Test-Path "$heroDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='final-duel-ppo';worker_pids=@($duelFit|Select-Object -ExpandProperty ProcessId);completed_updates=@(Get-ChildItem "$duelDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;scheduled_updates=120;normal_complete=(Test-Path "$duelDir/screen.json");fresh_complete=(Test-Path "$duelDir/normal-replication/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='trigger-cycles';worker_pids=@($triggerJobs|Select-Object -ExpandProperty ProcessId);support_checked=(Test-Path "$triggerDir/fixture.json");retired=(Test-Path "$triggerDir/retired.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='goal-conditioned-recruit';worker_pids=@($goalJobs|Select-Object -ExpandProperty ProcessId);completed_native_blocks=@(Get-ChildItem "$goalDir/*/block-*.json" -ErrorAction SilentlyContinue).Count;scheduled_native_blocks=96;completed_training_epochs=@(Get-ChildItem "$goalDir/*/*/epoch-*.json" -ErrorAction SilentlyContinue).Count;normal_complete=(Test-Path "$goalDir/normal/results.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='matched-return-ppo';worker_pids=@($matchedJobs|Select-Object -ExpandProperty ProcessId);qualified=$(if(Test-Path "$matchedDir/qualification.json"){(Get-Content "$matchedDir/qualification.json" -Raw|ConvertFrom-Json).eligible}else{$null});completed_updates=@(Get-ChildItem "$matchedDir/*/*/update-*.json" -ErrorAction SilentlyContinue).Count;normal_complete=(Test-Path "$matchedDir/screen.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='inherited-warband-course';worker_pids=@($inheritedJobs|Select-Object -ExpandProperty ProcessId);completed_qualification_blocks=@(Get-ChildItem "$inheritedDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;qualification_complete=(Test-Path "$inheritedDir/qualification.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='final-duel-course';worker_pids=@($duelJobs|Select-Object -ExpandProperty ProcessId);completed_qualification_blocks=@(Get-ChildItem "$duelDir/*/block-*.json.gz" -ErrorAction SilentlyContinue).Count;qualification_complete=(Test-Path "$duelDir/qualification.json")} | ConvertTo-Json -Compress
    [pscustomobject]@{job='timewarp-bundle-return';worker_pids=@($bundleJobs|Select-Object -ExpandProperty ProcessId);completed_epochs=@(Get-ChildItem "$bundleDir/*/*/epoch-*.json" -ErrorAction SilentlyContinue).Count;held_complete=(Test-Path "$bundleDir/offline-results.json")} | ConvertTo-Json -Compress
    $reachableState = if (Test-Path "$reachableDir/results.json") {'completed'} elseif ($reachableJobs.Count) {'process present; check finished follow-ups'} else {'queued or unregistered'}
    [pscustomobject]@{job='reachable-warband-archive';state=$reachableState;independent_blocks=@(Get-ChildItem "$reachableDir/*/continuations-*.json.gz" -ErrorAction SilentlyContinue).Count;scheduled_blocks=16} | ConvertTo-Json -Compress
    $purchaseState = if (Test-Path "$acquisitionDir/results.json") {'completed'} elseif ($acquisitionJobs.Count) {'process present; check populated blocks'} else {'queued or unregistered'}
    [pscustomobject]@{job='observed-acquisitions';state=$purchaseState;completed_training_blocks=@(Get-ChildItem "$acquisitionDir/*/*/*.gz" -ErrorAction SilentlyContinue | Where-Object {$_.Directory.Parent.Name -in @('19001','29003')}).Count;scheduled_training_blocks=120} | ConvertTo-Json -Compress
    $threeState = if (Test-Path "$threeDir/screen.json") {'trained and screened'} elseif ($threeJobs.Count) {'optimization or fixture process present'} elseif (-not (Test-Path "$threeDir/qualification.json")) {'qualification pending'} elseif (-not (Get-Content "$threeDir/qualification.json" -Raw | ConvertFrom-Json).eligible) {'qualification failed'} else {'queued for optimizer'}
    [pscustomobject]@{job='three-rival-course';state=$threeState;measured_coverage_blocks=@(Get-ChildItem "$threeDir/*/coverage-*.json.gz" -ErrorAction SilentlyContinue).Count;completed_updates=@(Get-ChildItem "$threeDir/*/update-*.json" -ErrorAction SilentlyContinue).Count} | ConvertTo-Json -Compress
    $sequenceState = if (Test-Path "$sequenceDir/results.json") {'completed'} elseif (Test-Path "$sequenceDir/retired.json") {'retired'} elseif ($sequenceJobs.Count) {'process present; check completed generations'} else {'queued or unregistered'}
    [pscustomobject]@{job='operation-sequence';state=$sequenceState;completed_generations=@(Get-ChildItem "$sequenceDir/*/*/gen-*.json" -ErrorAction SilentlyContinue).Count;expected_generations=48} | ConvertTo-Json -Compress
    $trajectoryState = if (Test-Path "$trajectoryDir/normal/results.json") {'normal evaluation complete'}
        elseif (Test-Path "$trajectoryDir/trained.json") {'weights locked; normal evaluation pending or active'}
        elseif ($trajectoryFit.Count) {'offline fitting process present'}
        elseif (Test-Path "$trajectoryDir/data-complete.json") {'archive ready for fitting'}
        elseif ($trajectoryData.Count) {'archive recovery process present'} else {'no live collector'}
    [pscustomobject]@{job='trajectory-preferences'; state=$trajectoryState; recovered_blocks=@(Get-ChildItem "$trajectoryDir/*/block-*.json" -ErrorAction SilentlyContinue).Count; expected_blocks=80; fitted_epochs=@(Get-ChildItem "$trajectoryDir/*/*/epoch-*.json" -ErrorAction SilentlyContinue).Count; expected_epochs=12} | ConvertTo-Json -Compress
    [pscustomobject]@{trainer_pids=@($training | Select-Object -ExpandProperty ProcessId); evaluator_pids=@($evaluating | Select-Object -ExpandProperty ProcessId); adapter_pids=@($adapter | Select-Object -ExpandProperty ProcessId); warband_pids=@($warband | Select-Object -ExpandProperty ProcessId); validation_pids=@($validation | Select-Object -ExpandProperty ProcessId); component_pids=@($components | Select-Object -ExpandProperty ProcessId); grouped_pids=@($groupWorkers | Select-Object -ExpandProperty ProcessId); grouped_evaluation_pids=@($groupEval | Select-Object -ExpandProperty ProcessId); field_mix_pids=@($mix | Select-Object -ExpandProperty ProcessId); investment_gate_pids=@($invest | Select-Object -ExpandProperty ProcessId); turn_option_pids=@($turnJobs | Select-Object -ExpandProperty ProcessId); donor_development_pids=@($donorJobs | Select-Object -ExpandProperty ProcessId); hand_cycle_pids=@($cycleJobs | Select-Object -ExpandProperty ProcessId); economic_residual_pids=@($residualJobs | Select-Object -ExpandProperty ProcessId); high_tier_suffix_pids=@($suffixJobs | Select-Object -ExpandProperty ProcessId); sale_combat_pids=@($saleJobs | Select-Object -ExpandProperty ProcessId); economic_stages_pids=@($stageJobs | Select-Object -ExpandProperty ProcessId); opening_economy_pids=@($economyJobs | Select-Object -ExpandProperty ProcessId); timewarp_choice_pids=@($timewarpJobs | Select-Object -ExpandProperty ProcessId); donor_fork_pids=@($forkJobs | Select-Object -ExpandProperty ProcessId); peer_ppo_pids=@($peerJobs | Select-Object -ExpandProperty ProcessId); anchored_ppo_pids=@($anchoredJobs | Select-Object -ExpandProperty ProcessId); late_conversion_pids=@($lateJobs | Select-Object -ExpandProperty ProcessId); full_board_pids=@($fullBoardJobs | Select-Object -ExpandProperty ProcessId); undo_diagnostic_pids=@($undoJobs | Select-Object -ExpandProperty ProcessId); turn_credit_pids=@($creditJobs | Select-Object -ExpandProperty ProcessId); shop_target_pids=@($shopJobs | Select-Object -ExpandProperty ProcessId); pause_requested=(Test-Path $pauseFile)} | ConvertTo-Json -Compress
    $os = Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{timestamp_utc=[DateTime]::UtcNow.ToString('o'); free_host_GiB=[math]::Round($os.FreePhysicalMemory/1MB,2); worker_RSS_GiB=[math]::Round(($jobs | Measure-Object WorkingSetSize -Sum).Sum/1GB,2); free_run_disk_GiB=[math]::Round((Get-PSDrive E).Free/1GB,2); logs=$runDir} | ConvertTo-Json -Compress
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv
    }
    foreach ($item in @(
        @{name='opening-economy'; folder=$economyDir; pattern='gen-*.json'; workers=$economyJobs; unit='generations'}
        @{name='deferred-economy'; folder=$deferredDir; pattern='nodes-*.json.gz'; workers=$deferredJobs; unit='reconstructed four-route blocks'}
        @{name='warband-patterns'; folder=$patternDir; pattern='gen-*.json'; workers=$patternJobs; unit='paired complete-game generations'}
        @{name='hand-cycle'; folder=$cycleDir; pattern='block-*.json.gz'; workers=$cycleJobs; unit='three-arm blocks'}
        @{name='economic-stages'; folder=$stageDir; pattern='block-*.json.gz'; workers=$stageJobs; unit='four-arm blocks'}
        @{name='high-tier-suffix'; folder=$suffixDir; pattern='update-*.json'; workers=$suffixJobs; unit='PPO decisions'}
        @{name='economic-residual'; folder=$residualDir; pattern='update-*.json'; workers=$residualJobs; unit='PPO decisions'}
        @{name='combat-equity-ppo'; folder=$equityDir; pattern='update-*.json'; workers=$equityJobs; unit='PPO decisions'}
    )) {
        $counts = [ordered]@{}
        $latestWrite = $null
        foreach ($seed in 19001,29003) {
            $entries = @(Get-ChildItem -LiteralPath "$($item.folder)/$seed" -Filter $item.pattern -File -ErrorAction SilentlyContinue | Sort-Object Name)
            $counts["$seed"] = if ($entries.Count -and $item.unit -eq 'PPO decisions') {
                (Get-Content $entries[-1].FullName -Raw | ConvertFrom-Json).total
            } else { $entries.Count }
            if ($entries.Count -and ($null -eq $latestWrite -or $entries[-1].LastWriteTimeUtc -gt $latestWrite)) { $latestWrite = $entries[-1].LastWriteTimeUtc }
        }
        $state = if (Test-Path "$($item.folder)/completed.json") { 'completed' }
                 elseif (Test-Path "$($item.folder)/retired.json") { 'retired' }
                 elseif (@($item.workers).Count) { 'live process; check receipt time' }
                 elseif (Test-Path $pauseFile) { 'pause requested' }
                 elseif ($item.name -eq 'hand-cycle' -and -not ((Test-Path "$economyDir/completed.json") -or (Test-Path "$economyDir/retired.json") -or (Test-Path "$stageDir/completed.json") -or (Test-Path "$stageDir/retired.json"))) { 'queued for a learning worker' }
                 elseif ($item.name -eq 'economic-residual' -and ($counts['19001'] -ge 400000) -and ($counts['29003'] -ge 400000) -and -not (Test-Path "$residualDir/continue-after-400000.json")) { 'awaiting development evidence' }
                 elseif ($item.name -eq 'high-tier-suffix' -and $suffixReviewPending) { 'paused for locked 400k development review' }
                 elseif ($item.name -eq 'economic-residual' -and -not ($suffixReviewPending -or (Test-Path "$suffixDir/completed.json") -or (Test-Path "$suffixDir/retired.json"))) { 'queued after high-tier-suffix' }
                 else { 'no live worker; inspect logs or resume' }
        [pscustomobject]@{job=$item.name;state=$state;unit=$item.unit;committed=$counts;last_receipt_utc=$latestWrite} | ConvertTo-Json -Compress
    }
    Get-ChildItem "$runDir/*.out" | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 5 Name,LastWriteTimeUtc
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
        $mixProgress = Join-Path (Split-Path $runDir) "field-mix-v1/$seed/progress.json"
        if (Test-Path $mixProgress) {Get-Content -LiteralPath $mixProgress -Raw}
        if (Test-Path "$investDir/$seed") {
            Get-ChildItem "$investDir/$seed/block-*.json.gz" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        if (Test-Path "$turnDir/$seed") {
            Get-ChildItem "$turnDir/$seed/block-*.json.gz" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        if (Test-Path "$anchoredDir/$seed") {
            Get-ChildItem "$anchoredDir/$seed/update-*.json" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        if (Test-Path "$peerDir/$seed") {
            Get-ChildItem "$peerDir/$seed/update-*.json" | Sort-Object Name -Descending | Select-Object -First 1 FullName,LastWriteTimeUtc
        }
        if (Test-Path "$suffixDir/$seed") {
            Get-ChildItem "$suffixDir/$seed/update-*.json" | Sort-Object Name -Descending | Select-Object -First 1 FullName,LastWriteTimeUtc
        }
        if (Test-Path "$economyDir/$seed") {
            Get-ChildItem "$economyDir/$seed/gen-*.json" | Sort-Object Name -Descending | Select-Object -First 1 FullName,LastWriteTimeUtc
        }
        if (Test-Path "$timewarpDir/$seed") {
            Get-ChildItem "$timewarpDir/$seed/block-*.json.gz" | Sort-Object Name -Descending | Select-Object -First 1 FullName,LastWriteTimeUtc
        }
        if (Test-Path "$lateDir/$seed") {
            Get-ChildItem "$lateDir/$seed/block-*.json.gz" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        if (Test-Path "$fullBoardDir/$seed") {
            Get-ChildItem "$fullBoardDir/$seed/gen-*.json" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        if (Test-Path "$creditDir/$seed") {
            Get-ChildItem "$creditDir/$seed/block-*.json.gz" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
        if (Test-Path "$shopDir/$seed") {
            Get-ChildItem "$shopDir/$seed/block-*.json.gz" | Sort-Object Name -Descending | Select-Object -First 1 Name,LastWriteTimeUtc
        }
    }
    $latest = Get-ChildItem "$runDir/*.err" | Where-Object Length -gt 0 | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if ($latest) {Write-Output "Recorded stderr: $($latest.Name)"; Get-Content -LiteralPath $latest.FullName -Tail 4}
}
} finally {
    if ($dispatchMutex) { $dispatchMutex.ReleaseMutex(); $dispatchMutex.Dispose() }
}
