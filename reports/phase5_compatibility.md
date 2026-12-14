# Compatibility evidence · 14 December 2026

## The original failure

The [portable producer log at ca1a54d](https://github.com/heyaftab/LogicLens/actions/runs/49250026691/job/151517461984) identifies ubuntu-26.04. Python setup could not find 3.13.12 for x64 on that image. The producer stopped before model execution and consumers were skipped. The [ordinary smoke run](https://github.com/heyaftab/LogicLens/actions/runs/49250026590) passed with moving minor versions. This was a runner distribution mismatch.

## Verification at bb6d6a6

The [portable workflow](../.github/workflows/portable-bundles.yml) uses ubuntu-24.04 for the producer and Linux scientific pilot. This preserves the exact experiment pin across hosts. Windows and macOS remain hosted latest images. The workflow installs Julia 1.11.9 for the real jobs and selects its executable for JuliaPkg. CPU-only, no new platform-specific Python dependency.

* [Smoke matrix](https://github.com/heyaftab/LogicLens/actions/runs/49252929038) passed all six combinations of Ubuntu, Windows and macOS with Python 3.12 and 3.13. These exclude integration tests.
* [Transfer and symbolic jobs](https://github.com/heyaftab/LogicLens/actions/runs/49252929004) use Python 3.13.12. The table links individual jobs.
* Local macOS arm64 passed `python -m pytest -q --tb=short` with 77 passed and 4 deselected in 36.53 s. The targeted `python -m pytest -q -m integration tests/test_integration.py --tb=short` passed 2 in 14.42 s. PySR warned about the intentionally fixed Julia thread setting. Two other integration tests were outside this focused pass.

Platform | Deterministic transfer fixture | Real PySR 2.7.3 with Julia 1.11.9
---|---|---
Ubuntu 24.04 | [Produced and uploaded](https://github.com/heyaftab/LogicLens/actions/runs/49252929004/job/151527283801) | [Two passed](https://github.com/heyaftab/LogicLens/actions/runs/49252929004/job/151527283311)
Windows | [Downloaded and consumed](https://github.com/heyaftab/LogicLens/actions/runs/49252929004/job/151527759892) | [Two passed](https://github.com/heyaftab/LogicLens/actions/runs/49252929004/job/151527283768)
macOS | [Downloaded and consumed](https://github.com/heyaftab/LogicLens/actions/runs/49252929004/job/151527759912) | [Two passed](https://github.com/heyaftab/LogicLens/actions/runs/49252929004/job/151527283652)

[Transfer fixture](../check_transfer.py) substitutes a constant model and intentionally fails a second fit. Each consumer must load the completed record with fitting disabled, retain the failure during merge, replay the copied learning observations after interruption, preserve failure history and merge the recovered result with the first one. This proves the tested Ubuntu-to-Windows and Ubuntu-to-macOS storage paths.

[Real tests](../tests/test_integration.py) independently fit a linear oracle, check exported code and run a small real PySR bundle with local cache and merge replay on each OS. The workflow does not transfer live Julia optimizer state or compare independently trained formulas across machines. A passing CI job does not establish identical floating-point search paths, reliable long-duration performance or adequate resources on each personal laptop. Use the [laptop checklist](../docs/research/team_contributions.md) before approval.
