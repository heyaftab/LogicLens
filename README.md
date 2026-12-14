# LogicLens

**Don't read the code. Learn the logic.**

LogicLens: A Hybrid Active Learning and Symbolic Regression Framework for Data-Efficient Business Logic Reconstruction from Black-Box Software.

[Project Update 1 — research protocol and literature](docs/research/README.md) · [Phase 5.0 readiness](reports/phase5_readiness.md)

## Phase 4 quick start

Follow the [platform setup guide](docs/CROSS_PLATFORM.md), activate the environment and run from the repository root.

```bash
python verify_environment.py --strict
python -m pytest -q
python -m logiclens --engines simple_two_branch --strategies random --budget 100 --seeds 42 --output experiments/demo.json
```

The terminal prints the selected model type, scores, query counts, limitations and export directory.
Open `math.txt` there or use the standalone `predict.py` with NumPy and SymPy.
See the [API and four-person workflow](docs/PHASE4_API.md), [Phase 4 report](reports/phase4_report.md)
and [12-run Quick comparison](results/phase4/quick_summary.csv). The integrated command uses the
`logiclens/` package. The earlier `workflow.py` runner remains available with its original smaller Quick preset.

LogicLens is a CPU-friendly proof of concept for recovering mathematical
relationships from numerical input-output observations with symbolic
regression. Phase 0 established PySR equation discovery. Phase 1 adds
reproducible benchmarking and baseline ML comparisons. Phase 2 adds a
controlled synthetic business-logic benchmark and conditional hybrid learners.
Phase 3 adds CPU-friendly Query-by-Committee active learning for data-efficient
business-logic reconstruction.
Phase 3.1 adds a scientifically corrected 5,000-input candidate-pool evaluation,
adaptive sampling, and seed-level validation.

## Project layout

- `first_experiment.py` runs synthetic and PMLB experiments.
- `phase1_benchmark.py` runs the reproducible Phase 1 benchmark.
- `phase2_benchmark.py` runs the controlled Phase 2 business-logic benchmark.
- `phase2_1_benchmark.py` runs Phase 2.1 reconstruction optimization.
- `phase3_active_learning.py` implements the active-learning framework and
  five sampling strategies.
- `phase3_benchmark.py` runs the Phase 3 active-learning benchmark.
- `phase3_1_active_learning.py` implements the Phase 3.1 sampling strategies,
  chunked distance calculations, and query accounting.
- `phase3_1_benchmark.py` runs the Phase 3.1 development and benchmark sweep.
- `runtime_config.py` detects hardware and resolves safe resource settings.
- `experiment_workflow.py` provides cache, checkpoints, profiling, progress and
  incremental saving.
- `workflow.py` runs Quick, Development and Research execution modes.
- `verify_environment.py` verifies the local cross-platform environment.
- `phase4_reconstruction.py` provides the unified reconstruction API.
- `merge_results.py` merges distributed JSON or CSV experiment results.
- `business_engines.py` defines ten synthetic engines with separate hidden
  formulas and conditions.
- `phase2_models.py` implements decision-tree partitioning and residual-aware
  symbolic-regression hybrids.
- `phase2_1_models.py` implements validation-controlled conditional
  reconstruction, postprocessing, and rule-tree export.
- `download_dataset.py` downloads the academic benchmark through the official
  PMLB Python interface.
- `datasets/` stores downloaded datasets and the ignored PMLB cache.
- `models/` stores PySR search outputs for each experiment.
- `results/` stores metrics, test predictions, and plots.
- `reports/phase1_report.md` is the compact Phase 1 experimental report.
- `reports/phase2_report.md` is the compact Phase 2 research report.
- `reports/phase2_1_report.md` is the Phase 2.1 research report.
- `reports/phase2_1_correction_report.md` records the matched signed-residual
  correction for medium and complex engines.
- `reports/phase3_report.md` is the Phase 3 research report.
- `reports/phase3_1_report.md` is the Phase 3.1 research report.
- `docs/CROSS_PLATFORM.md` contains Windows, macOS, Linux and troubleshooting
  instructions.
- `docs/PHASE4_API.md` documents the unified reconstruction API.
- `reports/phase4_report.md` records actual Phase 4 implementation evidence.
- `tests/test_phase1.py` and `tests/test_phase2.py` verify loading, metrics,
  fixed-seed reproducibility, synthetic engines, and hybrid architecture.
- `tests/test_phase2_1.py` verifies export consistency, global fallback,
  threshold metrics, exact/approximate recovery, independent validation, and
  real PySR integration.
- `tests/test_phase3.py` verifies acquisition budget and duplicate controls,
  initial-sample identity, reproducible selection, uncertainty, metrics,
  test-set separation, and ground-truth isolation.
- `tests/test_phase3_1.py` verifies 5,000-input pool generation, oracle
  accounting, batch diversity, normalized boundaries, reproducible
  acquisitions, learning curves, recovery stability, and real PySR integration.
- `tests/test_workflow.py` verifies hardware overrides, execution modes,
  cache/checkpoint behavior, spawn multiprocessing and subprocess execution.
- `tests/test_phase4.py` verifies unified API export consistency,
  checkpoint round-trips, global fallback and result merging.
- `.venv/` is the project Python environment (not committed).

## Environment and installation

The project uses a CPU-only workflow. The
current verified environment is Python 3.13.12 (arm64) with Julia 1.11.9. Use
the project environment from the project root:

```bash
source .venv/bin/activate
python --version
python -m pip install -r requirements.txt
```

PySR also needs Julia. On first import, `juliacall` attempts to download a
compatible Julia runtime and install PySR's Julia dependencies. This setup
requires an internet connection and can take several minutes.

## Cross-platform workflow

LogicLens targets Python 3.12 and 3.13 on macOS (Apple Silicon),
Windows 10/11 (Intel or AMD), and Linux. The project does not require CUDA or
a vendor-specific CPU dependency. Windows and Linux have not been verified locally; the repository includes a GitHub Actions smoke-test matrix for
Windows, macOS and Linux.

Use the platform-specific setup commands and troubleshooting guidance in
[docs/CROSS_PLATFORM.md](docs/CROSS_PLATFORM.md).

Verify the local environment:

```bash
python verify_environment.py --strict
```

Quick Mode is the default workflow for implementation and debugging:

```bash
python workflow.py --mode quick
```

Quick Mode uses one seed, a 200-input candidate pool, a 50-query budget,
four PySR iterations and lightweight committee settings. It writes cache,
checkpoint, profiling and incremental result files under
`results/workflow/quick/`.

Development and Research configurations are defined in
`configs/execution_modes.json`. They are dry runs unless explicitly requested:

```bash
python workflow.py --mode development --dry-run
python workflow.py --mode research --dry-run
```

Development execution requires `--execute-development`. Research execution
requires `--approve-research`; this gate prevents automatic full-benchmark
execution after code changes.

Hardware detection adjusts CPU workers, Julia threads, memory limits and
chunk size. Scientific experiment parameters remain fixed by the selected
execution mode. Manual overrides can be supplied with
`--hardware-overrides configs/hardware_overrides.example.json`.

## Dataset

The academic benchmark is PMLB's `feynman_I_6_2a`, from the official
[PMLB dataset repository](https://github.com/EpistasisLab/pmlb/tree/master/datasets)
and listed in the [SRBench benchmark](https://cavalab.org/srbench/). Fetch it
with PMLB and save its numeric data as a local CSV:

```bash
python download_dataset.py
```

The script reports dimensions, columns, data types, missing values, and sample
rows after saving `datasets/feynman_I_6_2a.csv`. The installed PMLB release
does not yet include this SRBench dataset in its catalog, so the downloader
registers this one dataset with PMLB's `fetch_data` API and uses the official
repository's Git LFS download endpoint.

The downloaded dataset has 100,000 rows and two columns: the `theta` feature
and continuous `target`, both `float64`, with no missing values. The existing
TSV was confirmed identical to the official dataset and retained as
`datasets/feynman_I_6_2a.tsv`.

## Phase 1 reproducible benchmark

Run all 12 official PMLB/SRBench Feynman datasets, 5 model families, and 3
random seeds:

```bash
python phase1_benchmark.py --dataset all --seeds 42 43 44 --budget 1000 --models all
```

The benchmark uses an 80/20 train/test split, a 1,000-row observation budget,
and identical sampled splits within each dataset/seed. The model families are
Linear Regression, Polynomial Regression (degree 2), Decision Tree,
Random Forest, and PySR. PySR runs serially on CPU with deterministic settings.

The catalog covers 12 official datasets with 1-5 input variables and low,
medium, or high equation complexity. It records PMLB provenance, dimensions,
features, dtypes, missing values, and the available ground-truth equation.
The runner uses SymPy to check algebraic equivalence and evaluates the
discovered expression numerically on held-out test rows.

Commit-safe artifacts are written to `results/phase1/`:

- `experiment_results.csv` and `.json`: 180 per-run records
- `dataset_catalog.csv` and `.json`: dataset provenance and dimensions
- `summary.csv` and `.json`: averaged results by dataset/model
- `reproducibility.json`: seeds, budgets, versions, platform, and Julia runtime
- `*_by_dataset.png`: comparison graphs

Large PySR model artifacts remain under `models/phase1/` and are ignored by Git.
The compact report is `reports/phase1_report.md`.

Phase 1 quality improvements also:

- Fetch official PMLB metadata and verify every catalog formula against the
  official source and sampled dataset targets.
- Add range-normalized MAE and RMSE.
- Run a three-budget PySR sweep (`4`, `8`, and `12` iterations) on three
  representative datasets.
- Preserve the original Phase 1 baseline results as
  `results/phase1/experiment_results_phase1_baseline.csv/.json`.
- Generate reports from the actual command configuration.

Run the automated tests:

```bash
python -m pytest tests/test_phase1.py -q
```

## Phase 2 controlled business-logic benchmark

The Phase 2 data are explicitly synthetic experimental data. Ground-truth
formulas and conditions live in `business_engines.py`, while model training
receives only input-output observations. The ten engines cover delivery,
e-commerce, electricity, manufacturing, subscriptions, shipping, taxes,
inventory, and service fees, with linear, nonlinear, threshold, branch and
exception behavior.

Run the full benchmark:

```bash
python phase2_benchmark.py --engine all --seeds 42 43 44 --budget 200 --models all
```

The runner uses a 60/20/20 train, validation and test split and a 200-row
observation budget. It compares:

1. Standard Decision Tree
2. Random Forest
3. Standard PySR
4. Decision Tree partitioning with leaf-level PySR
5. Residual-aware hybrid: fit global PySR, partition absolute residuals with a
   decision tree, and fit separate PySR models in the discovered leaves.

Validation rows select the partitioned/global prediction path but are never
used for final test evaluation. The hybrid is residual-aware, not a claim of
research novelty; the implementation is intentionally simple and CPU-friendly.

Commit-safe artifacts are written to `results/phase2/`:

- `experiment_results.csv` and `.json`: discovered equations, rules, metrics,
  ground-truth comparison, failures and timing
- `engine_catalog.csv` and `.json`: synthetic engine definitions and thresholds
- `summary.csv` and `.json`: averaged model/engine results
- `reproducibility.json`: actual configuration and environment
- `test_results.txt`: actual automated test output
- `*_by_engine.png`: performance and recovery graphs

The compact report is `reports/phase2_report.md`. Large model artifacts remain
under `models/phase2/` and are ignored by Git.

## Phase 2.1 reconstruction optimization

Phase 2.1 preserves all Phase 2 evidence in a separate result directory.
It diagnoses conditional reconstruction on the simple two-branch engine,
compares four partition strategies, and improves exact equation recovery
without hardcoding ground-truth formulas.

Run the full suite:

```bash
python phase2_1_benchmark.py --mode all
```

The suite performs:

- Standard PySR budget sweep: 200, 500, 1000, and 2000 observations;
  4, 20, 50, and 100 iterations; three seeds.
- Four partition strategies: standard output variance, absolute residual,
  signed residual, and regression-aware local-error splitting.
- Validation-controlled depth selection and unnecessary-branch pruning.
- Deterministic coefficient simplification and validation-controlled
  postprocessing.
- Full rule-tree export with decision paths, expressions, training counts,
  validation errors, and global fallback.
- Exact SymPy equivalence, approximate numerical equivalence, independent
  validation, branch recovery, threshold precision/recall/F1, false-positive
  thresholds, normalized error, R², complexity and timing.

The Phase 2.1 suite completed 78/78 experiments. The key successful
configuration was signed-residual partitioning with 500 observations and 100
PySR iterations:

| Seed | R² | Exact branch recovery | Threshold precision | Threshold recall | Threshold F1 | False positives |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1.000000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| 43 | 1.000000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| 44 | 1.000000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |

This demonstrates reliable exact conditional formula reconstruction on the
simple benchmark under that controlled configuration. It is not a claim that
the same search budget reconstructs every medium or complex engine.

The representative medium and complex engines remained negative:

- `shipping_tiers`: mean R² 0.876113, exact branch recovery 0.
- `service_fee`: mean R² 0.995574, exact branch recovery 0.

Standard PySR without conditional partitioning remained at zero exact
recovery across all budget configurations, despite R² approaching 0.9995.
This confirms that predictive accuracy alone is an incorrect reconstruction
criterion.

Commit-safe artifacts are written to `results/phase2_1/`, including:

- `experiment_results.csv` and `.json`
- `summary.csv` and `.json`
- `reproducibility.json`
- `test_results.txt`
- `*_by_engine.png`

The report is `reports/phase2_1_report.md`. Large model artifacts remain under
`models/phase2_1/` and are ignored by Git.

## Phase 3 data-efficient active learning

Phase 3 keeps all previous evidence in separate result directories. It uses
Query-by-Committee as the primary methodology with lightweight bootstrapped
ExtraTrees regressors for candidate selection. PySR is used only for final
conditional reconstruction.

Run the full benchmark:

```bash
python phase3_benchmark.py --engine all --strategy all --seeds 42 43 44
```

The benchmark compares:

- Random sampling
- Diversity-based sampling
- Query-by-Committee disagreement
- Boundary-aware sampling using learned decision boundaries
- Hybrid uncertainty, diversity and learned-boundary sampling

Each run starts with 30 identical labelled observations, uses batches of 10,
accounts for 10 validation queries, and evaluates checkpoints at 50, 100, 200
and 500 total observations. Candidate, validation and test observations use
different deterministic seeds. Test observations are never used for
acquisition or model selection.

The 45/45 completed experiments covered `simple_two_branch`, `service_fee`
and `shipping_tiers`. Actual simple-engine sample-efficiency results were:

| Strategy | Seed 42 exact target | Seed 43 exact target | Seed 44 exact target |
| --- | ---: | ---: | ---: |
| Random | Not reached | 200 | 100 |
| Diversity | 100 | 100 | 200 |
| Query-by-Committee | 100 | 200 | Not reached |
| Boundary-aware | 50 | 50 | 500 |
| Hybrid | 200 | 200 | 200 |

The hybrid reached exact branch recovery by 200 observations for all three
seeds. It therefore demonstrated more consistent data efficiency than random
sampling on this simple controlled engine. However, exact branch recovery at
the final 500-observation reconstruction remained stochastic: the hybrid's
mean final exact recovery was 0.3333. This is a negative reliability result,
not a claim of universal active-learning superiority.

The representative medium and complex engines remained unresolved:

- `service_fee`: exact branch recovery 0 for every strategy.
- `shipping_tiers`: exact branch recovery 0 for every strategy.

The matched signed-residual correction at 500 observations and 100 PySR
iterations also produced zero exact or approximate branch recovery for both
engines. Predictive R² remained high, confirming that R² alone is not a
reconstruction metric.

Commit-safe artifacts are written to `results/phase3/`, including:

- `experiment_results.csv` and `.json`
- `summary.csv` and `.json`
- `reproducibility.json`
- `test_results.txt`
- `*_by_engine.png`
- `phase2_1_correction/`

The reports are `reports/phase3_report.md` and
`reports/phase2_1_correction_report.md`. Large model artifacts remain under
`models/phase3/` and are ignored by Git.

## Phase 3.1 active-learning optimization

Phase 3.1 preserves all Phase 3 evidence and uses a corrected 5,000-input
unlabelled candidate pool. Candidate inputs are generated without target
evaluation. The maximum learning budget is 500 actual oracle queries,
including 30 initial observations and 10 validation observations.

Run the development and benchmark sweep:

```bash
python phase3_1_benchmark.py --mode all --seeds 42 43 44 45 46
```

The benchmark compares the existing random, diversity, Query-by-Committee,
boundary-aware and fixed-weight hybrid baselines with:

- Feature-normalized boundary sampling
- Path-aware learned-boundary proximity
- Batch diversity
- Combined uncertainty and diversity
- Adaptive uncertainty/diversity/boundary weighting

All strategies receive identical initial observations, candidate pools and test
sets for each engine and seed. Test oracle queries are separate and never used
for acquisition or model selection.

Development hyperparameters were selected on `simple_two_branch` only. The
0.45 uncertainty / 0.20 diversity / 0.35 boundary adaptive configuration
achieved:

- Mean exact branch recovery: 0.70
- Target reached in all five seeds
- Mean R²: 0.999868

The selected configuration was evaluated on `service_fee`,
`shipping_tiers`, and `inventory_reorder`. Exact branch recovery remained zero
for all selected-configuration runs. This is an honest negative generalization
result.

The simple-engine development comparison also showed that the proposed
adaptive hybrid did not uniformly outperform simpler baselines:

- Query-by-Committee mean exact recovery: 0.60
- Diversity mean exact recovery: 0.625
- Adaptive hybrid mean exact recovery: 0.50

The 180-record Phase 3.1 suite contains 177 completed runs and three explicit
failed experiments. The failures were exported-logic consistency failures,
not hidden success-shaped fallbacks.

Original evidence is frozen in `results/phase3_1/`. New script runs use `results/phase3_1_reruns/` and `reports/reruns/`. Run `python audit_phase31.py` to regenerate corrected comparisons in `results/phase4/`. Archived files include

- `experiment_results.csv` and `.json`
- `learning_curves.csv`
- `acquisition_history.csv`
- `paired_comparisons.csv` and `.json`
- `summary.csv` and `.json`
- `reproducibility.json`
- `test_results.txt`
- `*_by_engine.png`

The report is `reports/phase3_1_report.md`. Large model artifacts remain under
`models/phase3_1/` and are ignored by Git.

## Phase 4 unified reconstruction API

Phase 4 integrates the existing conditional reconstruction implementation into
a callable-based API with portable configuration and exports. It does not introduce a new symbolic
algorithm or claim research novelty.

The API supports:

- Unified `fit`, `predict`, `export_logic`, and `predict_from_export`.
- Export-consistency verification with a documented numerical tolerance.
- Global-expression fallback.
- Checkpoint save/load without large model artifacts.
- Cross-platform JSON/CSV result merging.
- Result merging by engine, strategy, seed and optional key fields.

Run the lightweight Phase 4 tests:

```bash
python -m pytest tests/test_phase4.py -q
```

See [docs/PHASE4_API.md](docs/PHASE4_API.md)
for usage and checkpoint details.

## Run experiments

Run both experiments in sequence:

```bash
python first_experiment.py
```

Run just one:

```bash
python first_experiment.py --experiment synthetic
python first_experiment.py --experiment feynman
```

The synthetic experiment generates independent random inputs and observations
from `y = 3x1^2 + 5x2 + 10`; that equation is used only to generate labels, not
passed to PySR. The benchmark experiment uses a seeded random sample of at most
1,000 PMLB rows and a held-out 20% test split to keep the initial search
resource-conscious. Both reports include the discovered expression, MAE, RMSE,
R², and training time. Test predictions, JSON metrics, plots, and PySR search
outputs are saved under `results/` and `models/`.

## Verified experimental results

### Phase 1 actual run

The actual CPU run on this Apple Silicon environment completed 180/180
dataset/model/seed combinations. It used Python 3.13.12, arm64, NumPy 2.5.5,
scikit-learn 1.10.0, PySR 2.7.3, and Julia 1.11.9. Mean metrics across all
completed runs are:

| Model | Runs | Mean MAE | Mean RMSE | Mean R² | Mean fit time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 36 | 1.97993 | 2.77704 | 0.820564 | 0.001 s |
| Polynomial Regression | 36 | 0.645433 | 0.946518 | 0.957465 | 0.002 s |
| Decision Tree | 36 | 1.48033 | 2.05037 | 0.927534 | 0.002 s |
| Random Forest | 36 | 0.784150 | 1.13103 | 0.969823 | 0.141 s |
| PySR | 36 | 1.70366 | 2.43944 | 0.887532 | 0.466 s |

PySR recovered exact ground-truth equations in all three seeds for
`feynman_I_12_1`, `feynman_I_12_5`, and `feynman_I_25_13`. No experiment
failed. The short CPU search budget did not recover exact equations for the
remaining datasets; those runs remain valid approximation results rather than
claims of exact symbolic recovery.

All 12 catalog formulas matched the official PMLB metadata and matched sampled
dataset targets to floating-point precision. The representative PySR sweep
showed that 4, 8, and 12 iterations all recovered `feynman_I_12_1` exactly;
the 8- and 12-iteration runs improved mean test error on `feynman_I_6_2a`,
while `feynman_I_15_3x` remained approximate.

### Phase 2 actual run

The full CPU run completed 150/150 engine/model/seed combinations with no
failed experiments. It used 10 synthetic engines, 200 observations per engine,
three seeds and the 60/20/20 split. Mean results were:

| Model | Runs | Mean MAE | Norm. MAE | Mean RMSE | Norm. RMSE | Mean R² | Mean fit time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard Decision Tree | 30 | 600.724 | 0.091397 | 745.659 | 0.112252 | 0.769577 | 0.001 s |
| Random Forest | 30 | 333.842 | 0.042803 | 420.885 | 0.054358 | 0.941886 | 0.057 s |
| Standard PySR | 30 | 1047.34 | 0.091362 | 1284.52 | 0.111723 | 0.712282 | 0.221 s |
| Decision-tree partition + leaf PySR | 30 | 443.735 | 0.050757 | 586.749 | 0.065419 | 0.907461 | 0.215 s |
| Residual-aware hybrid | 30 | 589.656 | 0.057777 | 754.309 | 0.073617 | 0.875197 | 0.193 s |

The two-branch smoke test recovered the hidden `amount <= 100` threshold and
achieved R² above 0.999 for both partitioned approaches. In the full run,
exact symbolic branch recovery was zero for all models under the intentionally
short search budget. Threshold recovery was strongest for Random Forest
(0.90 mean), while the residual-aware hybrid recovered the simple two-branch
threshold in every seed. These are observed feasibility results, not claims of
exact business-rule reconstruction.

All automated tests completed with **14 passed**. The actual output is saved
in `results/phase1/test_results.txt` and `results/phase2/test_results.txt`.

Phase 2.1 automated tests completed with **21 passed**. The actual output is
saved in `results/phase2_1/test_results.txt`.

Phase 3 automated tests completed with **33 passed**. The actual output is
saved in `results/phase3/test_results.txt`.

Phase 3.1 automated tests completed with **44 passed**. The actual output is
saved in `results/phase3_1/test_results.txt`.

Cross-platform workflow and Phase 4 automated tests completed with **53 passed**
in the full suite. The actual output is saved in
`results/workflow/test_results.txt`.

### Phase 0 retained results

Results below were measured on the project's Apple Silicon environment
(Python 3.13.12, arm64, CPU-only). Training time measures `model.fit` and does
not include Julia's first-time installation.

| Experiment | Discovered expression | MAE | RMSE | R² | Fit time |
| --- | --- | ---: | ---: | ---: | ---: |
| Synthetic (400 train / 100 test) | `x2 + x2 + (x1*x1 + x2)*3.0 + 9.999999` | 0.000001 | 0.000001 | 1.000000 | 10.53 s |
| PMLB Feynman (800 train / 200 test) | `theta*(theta*0.07110223 - 0.40013915) - 1*(-0.57079315)` | 0.001482 | 0.001748 | 0.999340 | 3.24 s |

The synthetic expression is algebraically equivalent to `3x1^2 + 5x2 + 10`.
For Feynman, the search found a quadratic approximation on the sampled
`theta` range; the high R² is a feasibility result on a small sample, not a
claim that the expression is the exact underlying physics formula. Predictions,
metrics, and actual-vs-predicted plots are saved under `results/`.

## Known limitations

- Symbolic regression is stochastic and may find an equivalent or approximate
  expression rather than the simplest exact formula.
- Phase 1 uses a 1,000-row budget and short CPU search limits; it is a
  reproducible feasibility benchmark, not a full SRBench leaderboard.
- Phase 2 exact equation recovery is conservative: approximate constants are
  not counted as exact symbolic recovery.
- Phase 2 synthetic engines are controlled experimental data, not evidence
  about real production systems.
- Threshold recovery uses a fixed feature-scale tolerance and may overcount
  incidental tree thresholds.
- Julia must be downloaded and initialized successfully for PySR to run.
- This Phase 0 implementation handles numeric tabular data, not conditional
  business logic or mixed data types.

## Recommended next steps

1. Improve medium/complex branch reconstruction before expanding the engine
   catalog.
2. Investigate the stochastic final-reconstruction failures observed after
   successful learning-curve targets.
3. Add confidence intervals and seed-level uncertainty to active-learning
   comparisons.
4. Test additional CPU-friendly candidate-selection models and stopping rules.
