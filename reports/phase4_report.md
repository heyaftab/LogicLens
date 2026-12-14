# Phase 4 integrated reconstruction report

**Don't read the code. Learn the logic.**

## Decision

The integrated CPU pipeline ran successfully on macOS arm64. The comparison verifies
acquisition, model selection, export and scoring. All eight integrated fits selected a global
model. No method recovered a full ground-truth branch under the Phase 2.1 matching criterion.
A high predictive R² is insufficient evidence of exact reconstruction.

## Corrections and provenance

The implementation plan was to audit the frozen evidence, repair and replay export failures,
then integrate the existing committee, conditional models and runtime. The last steps were
Quick comparisons, portable exports, team merging and onboarding. No Phase 5 work or full
Research run was executed.

The archived Phase 3.1 data contain 177 completions and three failures in 180 records.
The old export check reused fitted objects and compared with allclose. Matching NaNs can
produce a mismatch even when routing agrees. Local PySR hall-of-fame files supplied the
candidate equations in `tests/fixtures/phase31.json`. They were selected by maximum score
within 1.5 times minimum loss and replayed on regenerated Phase 3.1 splits.

| Failed record | Observation before correction | After correction |
| --- | --- | --- |
| simple_two_branch, diversity, 46 | At 50 queries sqrt(amount − customer_type) was undefined on held-out data | Finite, matching replay |
| shipping_tiers, adaptive_hybrid, 44, weights 0.45/0.20/0.35 | At 200 queries the sine denominator made a square-root argument negative | Finite, matching replay |
| shipping_tiers, adaptive_hybrid, 44, weights absent | Default-weight replay at 200 with the available shipping fixture did not reproduce the error | Finite, matching replay. Original cause unresolved |

These are checkpoint regressions. No replay replaces a historical record. The unweighted failure
has no saved weight vector or fitted predictor, and the seed directory was shared across runs.
No distinct third root cause can be inferred. Preserve configuration IDs and inputs on future failures.

Models now freeze a training-only mean for undefined predictions, serialize it with the selected
program and count guard use on evaluation. This guard ensures a finite prediction but can be
inaccurate. Exports recompile expressions, broadcast constants, mirror sklearn float32 routing,
require exactly one covered rule, and exclude rejected models. A restored checkpoint cannot
independently verify itself. Local-error split refinement now uses internal decision paths.

### Corrected Phase 3.1 analysis

Run `python audit_phase31.py` to regenerate the [record audit](../results/phase4/phase31_audit.json),
[matched differences](../results/phase4/phase31_pairs.csv) and [summary](../results/phase4/phase31_summary.csv).
The original source data and reports are unchanged. Missing symbolic checkpoints and incomplete
areas are unavailable. Persistence and stability are unavailable when full recovery was never observed.

The frozen analysis uses signed residuals and one selected adaptive configuration (0.45/0.20/0.35).
It assigns earlier or alternative adaptive settings to development and absolute residuals to diagnostics.
There are 140 benchmark records (138 completed), 30 development (29 completed) and 10 diagnostics.
The selected simple-engine rows are counted once and remain development-selected evidence.
Matching on engine, seed, partition, pool and sampling budgets yields 118 non-random versus random
pairs, four metrics each. Missing failures were excluded without replacing them with zeros.

| Engine | Selected adaptive pairs | Mean exact fraction difference | Mean R² difference |
| --- | ---: | ---: | ---: |
| simple_two_branch | 5 | +0.4000 | +0.000310 |
| service_fee | 5 | 0 | +0.000938 |
| shipping_tiers | 4 | −0.0833 | −0.049446 |
| inventory_reorder | 5 | 0 | −0.003682 |

On the simple development engine the mean exact fraction was 0.70 versus 0.30 for random.
The other three engines had zero mean exact fraction for the selected adaptive method.
The sample is too small for a general claim.

## Matched Quick comparison

```bash
python -m logiclens --mode quick --compare --engines simple_two_branch service_fee --seeds 42 --output experiments/comparison.json
python audit_phase4.py
```

The audit reads the archived [quick.json](../results/phase4/quick.json). It regenerates
[quick_summary.csv](../results/phase4/quick_summary.csv) without new oracle queries.
The archived bundle includes held-out rows copied from the batch journal for independent replay.
The CPU model was filled from a separate local hardware query after sandbox restrictions returned
only the architecture. The working tree extended commit `a460f78`. Each record includes the
integrated source digest, configuration hash, versions, host details, timings and learned logic.

The 12 jobs shared seed 42 and 500 unlabelled candidates per engine. Each spent 90 training and
10 validation queries. The same 50 independent rows per engine were evaluated after fitting.
All methods used four PySR iterations and a 15-second timeout per search. Both baselines used
random acquisition. The tree baseline includes target-based depth selection and per-leaf searches.
Equal query budgets do not imply equal fit counts or CPU cost.

| Engine | Method | MAE | RMSE | R² | Validation MAE | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| simple_two_branch | random | 2.05850 | 2.90763 | 0.99784 | 2.92849 | 12.02608 |
| simple_two_branch | diversity | 2.51009 | 3.18926 | 0.99740 | 2.92831 | 0.45116 |
| simple_two_branch | query_by_committee | 2.50522 | 3.19703 | 0.99739 | 2.90889 | 0.42383 |
| simple_two_branch | adaptive_hybrid | 2.10768 | 3.00742 | 0.99769 | 3.07249 | 0.41894 |
| simple_two_branch | Global PySR | 2.05830 | 2.90767 | 0.99784 | 2.92900 | 0.25439 |
| simple_two_branch | Tree + SR | 0.34934 | 0.59850 | 0.99991 | 0.43071 | 1.54224 |
| service_fee | random | 62.55029 | 75.48486 | 0.93922 | 61.96751 | 0.37020 |
| service_fee | diversity | 35.58830 | 42.59424 | 0.98065 | 40.95616 | 0.42042 |
| service_fee | query_by_committee | 26.75389 | 34.35306 | 0.98741 | 35.23440 | 0.53787 |
| service_fee | adaptive_hybrid | 34.95499 | 41.27303 | 0.98183 | 35.08682 | 0.56751 |
| service_fee | Global PySR | 62.55045 | 75.48425 | 0.93922 | 61.96924 | 0.25109 |
| service_fee | Tree + SR | 32.71911 | 40.99902 | 0.98207 | 38.79052 | 0.71710 |

Wall time was 20.427 s. The first job includes Julia startup and compilation. Timing is
descriptive for this machine only. The best simple-engine MAE came from Tree + SR, which
split the two real regions into four leaves. Committee sampling achieved the lowest service-fee MAE.
Adaptive hybrid did not win either comparison. No tuning was performed on the evaluation rows.

All 12 serialized exports matched the selected fitted predictors with maximum absolute difference
0 across 600 evaluation predictions. All generated Python programs reproduced JSON predictions
and saved MAEs. No guard fired. All selected rules were visited. This says nothing about exhaustive
domain coverage. See the [example program](../results/phase4/example_tree/predict.py) and
[full paths](../results/phase4/example_tree/math.txt).

The controlled diagnostic uses only post-fit ground truth, requiring branch mask IoU ≥ 0.95 before
checking symbolic equality or approximate formula agreement (absolute 1e-6 or scaled 1e-3).
Global models receive no conditional matches. No exported leaf met the full match criteria.
Unknown black boxes receive observational metrics only. Formula stability needs multiple seeds.
The engineering reliability flag is a warning screen, never a correctness guarantee.

## Validation and portability

- Lightweight tests passed 70/70 in 15.42 s. Three real tests were deselected.
- Real PySR tests passed 3/3 in 18.79 s. PySR warned about the deliberately fixed thread count.
- Strict environment verification passed on Apple M4, macOS 27.2.1 arm64, Python 3.13.12,
  Julia 1.11.9 and PySR 2.7.3. The run used one committee worker and one Julia compute thread.
- Four separate two-record bundles merged into eight unique records locally using cached jobs.
  This verifies the file workflow on one host. Windows 10/11, Linux, Python 3.12 and low-memory
  hardware have not been verified. The CI matrix requests lightweight tests only.
- No full Research run, GPU, paid service, cloud infrastructure or frontend was used.

See [platform setup](../docs/CROSS_PLATFORM.md) and [architecture, API and team assignments](../docs/PHASE4_API.md).
Resume is at saved observation batches and completed experiments. A partially fitted PySR search
restarts. The memory allowance guides chunking and cannot enforce an OS-wide process limit.
The callable contract assumes deterministic finite responses. Nominal categories require careful
encoding because splits treat their integer codes as ordered.

## Recommended Phase 5 plan

1. Verify identical Quick protocols on Windows, Linux and 8–16 GB hosts. Record failures per host.
2. Freeze the signed, absolute, local-error and tree baselines before collecting additional results.
   Use separate development and untouched evaluation engines. Save complete failure fixtures.
3. With explicit approval, distribute matched seeds and budgets. Compare error curves, boundary
   recovery, guard frequency and formula stability. Report matched uncertainty and failure rates.
4. Investigate global selection and overpartitioning through limited ablations of pruning,
   validation size and category handling. Keep hardware-specific timing separate.

---

## Archived initial Phase 4 implementation notes

The original report below describes the earlier workflow.py preset and test suite.

### Scope

Phase 4 integrates the existing reconstruction and workflow code into a
stable, cross-platform engineering API. It does not introduce a new symbolic
regression algorithm or claim research novelty.

### Implemented features

- Automatic operating-system, architecture, CPU and RAM detection.
- Safe resource settings for CPU workers, Julia threads, memory and chunk size.
- Manual JSON and environment-variable overrides.
- Quick, Development and Research execution-mode configuration.
- Quick Mode as the default safe development workflow.
- Research Mode approval gate.
- Cache, checkpoint, incremental save, profiling and progress reporting.
- Spawn-based multiprocessing and platform-independent subprocess execution.
- Configurable committee size, tree count, PySR search and CPU parallelism.
- Unified `fit`, `predict`, `export_logic`, `predict_from_export`,
  `verify_export`, checkpoint save/load and checkpoint restore API.
- JSON/CSV result merging for distributed team results.
- Cross-platform requirements, setup instructions and troubleshooting.
- GitHub Actions smoke-test matrix for Windows, macOS and Linux.

### Actual Quick Mode evidence

Quick Mode was executed uncached with:

- Candidate pool: 200
- Seed: 42
- Initial observations: 30
- Acquisition batch: 10
- Total learning queries: 50
- Validation queries: 10
- Test queries: 50
- PySR iterations: 4
- Committee size: 3
- Tree count: 10

Both strategies completed:

- `random`
- `adaptive_hybrid`

The result records contain per-round acquisition history, selected observations,
committee metrics, symbolic metrics, exported logic, component profiling and
reproducibility configuration.

### Actual test evidence

The complete suite completed with:

```text
53 passed in 20.51s
```

The test output is saved in `results/workflow/test_results.txt`.

Strict environment verification succeeded on the local macOS Apple Silicon
machine with Python 3.13.12 and Julia 1.11.9.

### Windows compatibility statement

Windows compatibility is configured and covered by GitHub Actions smoke tests,
but it has not been executed successfully on a local Windows computer in this
session. No Windows-verified claim is made.

### Remaining limitations

- Full Research Mode was not executed; it remains gated by explicit approval.
- Development and Research execution modes are configurable but are not
  automatically run after code changes.
- GitHub Actions Windows/macOS/Linux compatibility has not been confirmed
  locally.
- Hardware-dependent runtime measurements are not directly comparable across
  computers.
- Exact bit-for-bit numerical reproduction across hardware is not promised.
- Phase 4 does not add a new symbolic-regression algorithm or claim novelty.

### Next approval point

The full Research Mode benchmark should be launched only after explicit
approval, as requested. Phase 5 should distribute experiments among team
members and merge their result files using `merge_results.py`.
