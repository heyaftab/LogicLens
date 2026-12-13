# LogicLens

LogicLens is a CPU-friendly proof of concept for recovering mathematical
relationships from numerical input-output observations with symbolic
regression. Phase 0 uses PySR for equation discovery and evaluates the results
on held-out data.

## Project layout

- `first_experiment.py` runs synthetic and PMLB experiments.
- `download_dataset.py` downloads the academic benchmark through the official
  PMLB Python interface.
- `datasets/` stores the downloaded CSV dataset.
- `models/` stores PySR search outputs for each experiment.
- `results/` stores metrics, test predictions, and plots.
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
- The initial academic run uses a small sample and a limited search budget; its
  score is a feasibility check, not a benchmark leaderboard result.
- Julia must be downloaded and initialized successfully for PySR to run.
- This Phase 0 implementation handles numeric tabular data, not conditional
  business logic or mixed data types.

## Recommended next steps

1. Repeat the academic experiment with larger samples and search budgets.
2. Add controlled evaluation across multiple random seeds.
3. Implement a decision-tree baseline for piecewise/conditional rules.
4. Add Active Learning only after the fixed-data baselines are reproducible.
