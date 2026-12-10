# Timewarped Thief in build 258741

Two training replays show a three-choice Discover from ordinary `BG34_Treasure_966` with two distinct instances of the same card. One player chose a normal Timewarped minion and the other chose a golden minion. Each selected entity entered hand with 20 attack and 20 health. The simulator originally discarded repeated card IDs when building this menu. [Replay evidence](../rules/live.json)

The candidate shuffles the previous board's individual slots, takes the first three and keeps each choice as a separate minion instance. Choosing a displayed slot adds that exact minion to hand. The exercise covers normal, golden and Timewarped forms. The data establish that duplicate card IDs can appear. The exact probabilities of prior-board offers remain unmeasured. Both recorded menus came from Timewarped Thief. [Candidate patch](../../../../simulator/37.2/firestone-dec05-966.patch)

The frozen runtime has source fingerprint `6c2afe6701810e7c`. Candidate `9c922eea7412b96a` resides in a separate directory. On the configured Windows host, run these commands from the project root. The wheel, import directory, source and Cargo build products go to `~/.local/share/heartstone-37.2/firestone-dec05/engine-966/`.

```powershell
$candidate = "$env:USERPROFILE/.local/share/heartstone-37.2/firestone-dec05/engine-966"
./scripts/build_firestone_966_candidate.ps1 -Step Prepare
./scripts/build_firestone_966_candidate.ps1 -Step Regression *> "$candidate/regression.log"
./scripts/build_firestone_966_candidate.ps1 -Step Wheel
./scripts/build_firestone_966_candidate.ps1 -Step Verify
./scripts/build_firestone_966_candidate.ps1 -Step PythonTests *> "$candidate/python-tests.log"
```

The wheel passed 916 Rust tests and 61 Python integration tests. A separate evaluator checked all 384 positional selections in 128 synthetic menus. In 212 selections, another option had the same card ID. The selected entity entered hand in all 212 cases. [Build receipt](candidate.json) · [Independent branch exercise](../rules/candidate.json)
