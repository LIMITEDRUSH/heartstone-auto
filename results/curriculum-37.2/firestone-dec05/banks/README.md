# December 5 Firestone opponent banks

All 264 ordinary solo sources from build 258741 contributed at least one pre-attack board. The local banks contain 1,623 boards from 185 training games, 336 from 40 validation games and 342 from 39 held-out games. The single friendly game used a different controller pair. The held-out files were read for structural checks. Model performance was not measured on them.

The independent identity receipt freezes each source and recording account's role. The release receipt records SHA-256 hashes, counts by turn, rejected turns, source coverage, exact content overlaps and native round trips. The raw spot check joins the first six eligible training file hashes to a fresh XML pass and identifies the three unsupported card IDs. [Identity](../identity/audit.json) · [Bank release](release.json) · [Raw-field verification](raw-spot-check.json)

On the original Windows host the following commands reproduce the private cache and banks from the local replay delivery and previously frozen source manifests.

```powershell
$python = "$env:USERPROFILE/.local/share/heartstone-stage-a/.venv/Scripts/python.exe"
$xml = 'E:/Downloads/Firestone-37.2-New-2026-12-05'
& $python -B -X utf8 scripts/decode_firestone_dec05.py $xml
& $python -B -X utf8 scripts/check_firestone_dec05_reconnects.py $xml
& $python -B -X utf8 scripts/index_firestone_dec05_native.py
& $python -B -X utf8 scripts/build_firestone_dec05.py
& $python -B -X utf8 scripts/verify_firestone_dec05.py
```

De-identified banks are stored in `~/.local/share/heartstone-37.2/firestone-dec05/banks/`. Each row has a source game, turn, opposing hero and tavern tier, ordered minion IDs, attack, health, golden status, observed keywords and evidence for the snapshot time. Early packets uniquely matched the recorded setup on public minion fields in every released board. Hand contents and private counters remain unknown. Source labels carry no verified regional rank.
