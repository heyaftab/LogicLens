# LogicLens

LogicLens is a CPU-friendly proof of concept for recovering mathematical
relationships from numerical input-output observations with symbolic
regression. Phase 0 established PySR equation discovery. Phase 1 adds
reproducible benchmarking and baseline ML comparisons.

## Project layout

- `first_experiment.py` runs synthetic and PMLB experiments.
- `phase1_benchmark.py` runs the reproducible Phase 1 benchmark.
- `download_dataset.py` downloads the academic benchmark through the official
  PMLB Python interface.
- `datasets/` stores downloaded datasets and the ignored PMLB cache.
- `models/` stores PySR search outputs for each experiment.
- `results/` stores metrics, test predictions, and plots.
- `reports/phase1_report.md` is the compact Phase 1 experimental report.
- `tests/test_phase1.py` verifies dataset loading, metrics, SymPy/numerical
  verification, and fixed-seed experiment reproducibility.
- `.venv/` is the project Python environment (not committed).

## Environment and installation

The project is configured for Apple Silicon and a CPU-only workflow. The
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

Run the automated tests:

```bash
python -m pytest tests/test_phase1.py -q
```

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
- Julia must be downloaded and initialized successfully for PySR to run.
- This Phase 0 implementation handles numeric tabular data, not conditional
  business logic or mixed data types.

## Recommended next steps

1. Increase observation budgets and PySR search budgets for a stronger
   Phase 1 follow-up.
2. Add per-dataset equation recovery diagnostics and confidence intervals.
3. Expand the catalog only after preserving the current reproducible baseline.
4. Add Active Learning only after the fixed-data benchmark is stable.
