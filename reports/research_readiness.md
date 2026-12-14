# LogicLens research readiness · 14 December 2026

**Decision: ready for protocol review. Hold the full run.** The reviewed Phase 4 source remains at `0e74d0d21019269b8401466ac93a276452bb410d`. All existing results and reports are unchanged. The changes here are local. No Phase 5 benchmark jobs ran. Before launch, obtain approval, freeze the same revision on all hosts, check the new CI jobs and pass the team environment checks below.

## What actually ran

[GitHub Actions run 49243447792](https://github.com/heyaftab/LogicLens/actions/runs/49243447792) finished successfully for the reviewed commit. [Job IDs and conclusions](preflight/actions.json) were fetched from GitHub.

| Runner | Python 3.12 | Python 3.13 | Real Julia execution in these jobs |
|---|---|---|---|
| Ubuntu | Pass | Pass | Excluded |
| Windows | Pass | Pass | Excluded |
| macOS | Pass | Pass | Excluded |

There were no failed jobs to diagnose. The workflow runs the default pytest suite, which excludes integration tests. The new code and Linux-to-Windows/macOS transfer workflow have no remote result yet. Actual Windows/Linux Julia execution and physical machine transfers remain unverified.

Local macOS arm64, Python 3.13.12, Julia 1.11.9 and [exact Python requirements](../requirements.txt) including PySR 2.7.3, NumPy 2.5.5, scikit-learn 1.10.0 and SymPy 1.14.0 yielded the following results.

| Command | Result |
|---|---|
| `python -m pytest -q --tb=short` | 77 passed, 4 deselected, 37.00 s |
| `python -m pytest -q -m integration --tb=short` | 4 passed, 77 deselected, 40.13 s |
| `python phase5.py` | Dry plan only, 100 jobs each for A–D |
| `python check_transfer.py produce transfer` followed by `python check_transfer.py consume transfer` on a copy | Pass in separate local processes with a deterministic model fixture |

PySR warned about the deliberately fixed Julia thread count. The sandbox denied a CPU brand query and metadata fell back to the architecture. Archived Quick Mode evidence passed replay for all 12 records and again had zero exact branch recovery. Legacy records store test labels, but lack the original fitted predictions. Their replay checks exported predictions against saved metrics. New bundles retain both.

## Matched replication

[The pilot](../preflight_pilot.py) extracted the original `3ba010e34f4e38d0eaf8a0bf7e7d60b0596e1c69` and integrated `0e74d0d` modules from Git into separate temporary directories and processes. Both used their own original split function and PySR builder. Phase 4 used `UnifiedReconstructor.fit` with explicit splits. The higher-level active sampler counts validation inside the learning budget and tests separately, so setting its budget to 500 would have changed the experiment.

The simple_two_branch engine supplied **300 training + 100 validation + 100 independent test** observations per seed. Signed residuals, depth 2, minimum leaf 25, serial deterministic PySR, 100 iterations, 60 seconds per search, six populations, 100 cycles, size 25 and expression depth 8 matched. [Six records](preflight/) include module hashes, versions, operators, raw splits, expressions, predictions, export outputs and timings. Run `python preflight_pilot.py` in a fresh checkout with a new empty evidence destination to repeat. Existing files are skipped. The pilot uses a single Julia thread. Historical thread settings were not recorded.

| Seed | Original seconds | Integrated seconds | Learned cutoff | Exact branches in each | Test MAE in each |
|---|---:|---:|---:|---:|---:|
| 42 | 16.635 | 17.671 | 99.473202 | 2/2 | 0 |
| 43 | 4.395 | 4.404 | 99.827713 | 2/2 | 0 |
| 44 | 4.380 | 4.441 | 100.125904 | 2/2 | 0 |

All six fits completed. Inputs, labels, predictions and threshold scores matched between implementations seed by seed. RMSE and maximum export difference were zero, R² and threshold F1 were 1.0. These agree with the archived Phase 2.1 scores. Integrated diagnostics additionally report branch coverage of 1.0. The first seed in each process includes startup and compilation. These timings do not establish a performance advantage.

The two formulas were recovered under the historical evaluation criterion. The true cutoff is 100. Predictions can differ in the narrow interval between the learned and true boundaries. The original scorer predates the integrated 0.95 overlap criterion, so historical branch fractions need interpretation alongside the matched predictions. The Quick Mode search, data and allocation differ. This replication isolates neither the cause of its zero recovery nor any advantage from adaptive sampling.

## Bundle and failure policy

New records include evaluation X, y and fitted predictions, learning and validation data, selected logic, configuration, runtime versions, hardware, hash and timing. Standalone exports include evidence.json. Merge independently replays the exported program and checks query counts, disjoint rows, test metrics, checksums and matched holdouts. Structural metrics are computed after selection. Only load trusted team files, since expressions are evaluated locally.

Cache identity includes normalized source and config files, dependencies, Python and Julia versions, engine and scientific settings. Machine name and hardware do not determine identity. Mutable journals use atomic replacement and bind saved inputs and outputs to the experiment. A restart replays observed queries and refits from scratch. PySR optimizer state is not checkpointed. Copy the entire stopped job directory, including observations.json, for recovery. Use one writer per directory. Leave divergent or damaged checkpoints intact for diagnosis.

The generic batch CLI records fit failures and continues, writes its requested summary and exits nonzero if any failed. The generic retry path retains previous failures. The Phase 5 runner preserves terminal failures on restart, preventing selective retries. Shared startup problems such as missing dependencies, invalid settings or unavailable storage can still stop a shard. After a hard interruption rerun the same command. Do not omit failed records. Genuine missing jobs block the final merge. Tests cover a mixed batch, cache reuse, checkpoint damage, altered labels, duplicate jobs, missing jobs, mismatched settings and a synthetic four-shard all-failure case. Synthetic records exist only in tests.

## Proposed Phase 5 protocol

[Manifest](../configs/phase5.json) · [Runner and merger](../phase5.py) · [Mode settings](../configs/execution_modes.json) · [Model settings](../configs/integrated.json)

* Development only: simple_two_branch, service_fee, shipping_tiers. Freeze the protocol before scoring electricity_billing, inventory_reorder, manufacturing_cost and tax_calculator. These are existing synthetic engines, some previously studied. The split is prospective for Phase 5 and does not establish generalization to unseen real systems.
* Use fresh seeds 101–105. For each engine and seed, share a 5,000-row pool, 30 starting labels, 10 validation rows and 100 independent evaluation rows. Acquire batches of 10. Learning budgets 200 and 500 mean 190 and 490 fit rows respectively. Evaluation costs an extra 100 per job. Use separate fits at each budget. Five committee members each use 20 trees. Adaptive base weights are 0.45, 0.20, 0.35. Use one worker, serial PySR, 100 iterations, 60 seconds per search, maximum partition depth 2 and minimum leaf 20.
* Compare signed residuals with random, adaptive hybrid, diversity, committee uncertainty and uncertainty-plus-diversity sampling. Compare global PySR under both random and adaptive sampling. Include random tree-plus-SR and adaptive standard and absolute-residual partitioning. The latter two isolate the partition criterion. Uncertainty-plus-diversity removes the boundary term and changes weights, so it is a compound ablation. Compare global and conditional models at equal observation budgets. Conditional fits may use more searches. Report time and complexity alongside fidelity.
* Primary endpoint is held-out MAE divided by the held-out target range at 500 labels. Within each engine and seed subtract random signed-residual error from adaptive signed-residual error. Negative favors adaptive. Report every paired difference, mean by engine and equal-weight mean over all four engines. Report missing pairs and withhold the overall value when any engine has no pairs. Zero target range gives an undefined normalized score. Treat 200-label results and other comparisons as secondary. Five seeds support descriptive comparisons only.
* Report failures divided by all assigned attempts per engine, budget and arm, alongside successful-only MAE, RMSE, normalized errors, R², elapsed seconds, rule coverage, fallback rows, expression complexity, maximum export difference and literal formula stability. Do not impute failed scores or discard unreliable completions. Separately report structural diagnostic errors. Exact branch recovery requires symbolic equality and at least 0.95 test-mask intersection over union. Approximate-only recovery uses absolute tolerance 1e-6 or scaled relative tolerance 1e-3. Threshold F1 uses one-to-one same-feature matches within the maximum of 1% domain width, 1% absolute learned cutoff and 1e-6. These are sampled structural diagnostics.
* 4 engines × 5 seeds × 2 budgets × 10 arms = **400 jobs**, 140,000 learning queries plus 40,000 test queries if all complete. Each person gets 100 jobs. Assignment rotates by engine and seed to keep every matched block on the same machine and spread engines across hosts.

### Workload estimate

[Development acquisition timing](preflight/acquisition.json) measured 1.656 and 6.212 seconds at 200 and 500 observations on service_fee, seed 42, adaptive sampling only. The two warm integrated simple-engine pilots averaged 4.423 seconds including fit and scoring. Extrapolating gives 200 × (1.656 + 4.423) + 200 × (6.212 + 4.423) ≈ **56 machine-minutes**, about **14 minutes per member** at equal speed, before setup and I/O. This is a planning proxy. Harder four-feature engines, differing leaf counts and machine speeds can dominate. At five times the warm fit time the same arithmetic gives about 2.9 machine-hours or 43 minutes each. A global search can consume 60 seconds and a depth-two partition can invoke up to five searches. If every possible search consumed 60 seconds, 80 global and 320 conditional jobs would consume 28 machine-hours in search alone. This is a stress scenario, not a wall-time guarantee. Re-estimate from the first matched blocks after approval.

## Team runbook

Use the same frozen preflight checkout. From the repository root create a Python 3.13.12 environment with `python -m venv .venv`. Activate with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in PowerShell. Ensure JuliaCall resolves Julia 1.11.9. Each member runs these checks before requesting launch.

```sh
python -m pip install -r requirements.txt
python verify_environment.py --strict --json
python -m pytest -q
python -m pytest -q -m integration
python phase5.py
```

Compare version output, source and manifest hashes among all four hosts. Preflight source hash is `bc7b7bd4b97701a5a6c615324f1723c554089de17be358b53f819fd4d17edba7`. Manifest hash is `1391caed0880769da3f932bd69e4510c7b161e5f47bd3b26a28e144bb798db15`. Any scientific change requires a new freeze. Each member retains the working directory locally.

**Only after approval**, run only the assigned line.

| Member | Command | File to exchange |
|---|---|---|
| A | `python phase5.py --member A --approve-research` | `results/phase5/A.json` |
| B | `python phase5.py --member B --approve-research` | `results/phase5/B.json` |
| C | `python phase5.py --member C --approve-research` | `results/phase5/C.json` |
| D | `python phase5.py --member D --approve-research` | `results/phase5/D.json` |

Each shard file contains completed and failed records. A nonzero exit after a recorded failure count still produces a shard. Keep all four files in the same `results/phase5/` directory on the coordinator's machine. Any member with those files can run `python phase5.py --merge`. It validates assignment, environment, integrity and completeness, then writes `results/phase5/merged.json` with separate budgets, per-arm summaries, matched differences and structural diagnostics. Archive shard files and the merged output separately from Git-ignored working caches.
