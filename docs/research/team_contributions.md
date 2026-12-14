# Team assignments and runbook

All roles are planned. No individual literature review is signed off. The [400-row assignment list](assignments.csv) is generated from [phase5.py](../../phase5.py) and the [manifest](../../configs/phase5.json) with pinned versions. It contains expected identifiers, no results.

Member | Assigned reading | Proposed contribution | Jobs | Portable shard
---|---|---|---:|---
A · Aftab | A1–A5 | Architecture, split design, integration and protocol freeze | 100 | A.json
B · Sadika | B1–B5 | Benchmark provenance, algebra checks and score audit | 100 | B.json
C · Amit | C1–C5 | Observable behavior, leakage checks, boundary and export verification | 100 | C.json
D · Anik | D1–D5 | Acquisition baselines, efficiency and paired analysis | 100 | D.json

## Before approval

Each owner checks the five original papers against [the register](literature_registry.md), records section or table references, limitations and publication status, and asks another member to check the extraction. Reconcile any discrepancy before citing it as a result.

Use the same frozen checkout, ordinary CPU, Python 3.13.12 and Julia 1.11.9. No GPU, API key, hosted service or paid dependency is required. Install Julia on PATH. From the repository root run `python -m venv .venv`. Activate and select Julia for the current shell.

macOS or Linux

~~~sh
source .venv/bin/activate
export PYTHON_JULIAPKG_EXE="$(command -v julia)"
~~~

Windows PowerShell

~~~powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHON_JULIAPKG_EXE = (Get-Command julia).Source
~~~

All members

~~~sh
git rev-parse HEAD
git status --short
python --version
julia --version
python -m pip install -r requirements.txt
python verify_environment.py --strict --json
python -m pytest -q
python -m pytest -q -m integration tests/test_integration.py
python phase5.py
~~~

The last command only prints the plan. Check matching Git revisions and clean scientific files. Confirm the actual Julia version in the environment output. First use may download and compile packages. Record CPU, RAM, OS and power settings. Run on mains power with other CPU-intensive tasks stopped.

* Scientific source SHA-256 is `8ce3bb47530781d24ab842c205958362e8bd45a9f24e7b8fd211806afd07b92b`.
* Manifest digest is `db96251c813716f92aded934b4c60d86cd5bfb0670ba06966c446daf40d70bdf`.

The source hash and assignment IDs now include the post-fit evaluation implementation. The owner-inclusive manifest digest remains unchanged from bfdd82b. Regenerate the roster after any approved source or settings change. Keep one host for all ten arms and both budgets within a given engine and seed. Blocks rotate among hosts. Report within-host differences and disclose machine changes. Fixed execution order and cold starts may bias runtime.

## Only after explicit approval

Each person runs just the assigned command. Use a fresh results root for this freeze.

Member | Command
---|---
Aftab | `python phase5.py --member A --approve-research`
Sadika | `python phase5.py --member B --approve-research`
Amit | `python phase5.py --member C --approve-research`
Anik | `python phase5.py --member D --approve-research`

After interruption repeat the same command. Keep the full member directory with record.json and observations.json. Quiesce the writer before copying it. Cached completions are replayed. Interrupted fits can reuse query batches, but PySR restarts its search. Recorded failures remain terminal. A nonzero exit after the recorded failure count can still produce a complete shard. Systemic startup or storage failures can stop the process and require correction. Do not suppress failures or choose a better rerun.

Copy the four trusted JSON shards to the same `results/phase5/` directory on one coordinator's checkout. Retain originals. Each person can reproduce the merge with all four files.

~~~sh
python phase5.py --merge
~~~

The output is `results/phase5/merged.json`. Check 200 records per budget, 100 per member and unique IDs against the CSV. Verify missing pairs, failure reasons and structural diagnostic errors. The merger validates shard membership, completeness, source and runtime, config hashes, disjoint observations, aligned holdouts and replay metrics. Preserve each shard and the merged file outside disposable caches. The [protocol](phase5_protocol.md) explains the primary comparison, recovery summaries and boundary evidence. Peak memory remains optional.

## Estimate per member

Each member has 50 small and 50 large jobs. [Acquisition pilots](../../reports/preflight/acquisition.json) took 1.656 and 6.212 seconds on service_fee. [Seed 43](../../reports/preflight/0e74d0d-43.json) and [seed 44](../../reports/preflight/0e74d0d-44.json) averaged 4.423 seconds for warm simple-engine reconstruction and scoring. That gives 50 × (1.656 + 6.212 + 2 × 4.423) ≈ 836 seconds, **14 minutes per person**. At five times the fit cost, allow about **43 minutes each**. The 20 global and 80 conditional jobs per person could spend seven hours in searches alone if every possible search uses 60 seconds. This scenario excludes setup, I/O and diagnostics. None of these estimates measures the final engines. Re-estimate after the first approved matched blocks.
