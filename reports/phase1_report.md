# LogicLens Phase 1 Benchmark Report

## Scope

- 12 official PMLB/SRBench Feynman datasets
- 5 model families: linear_regression, polynomial_regression, decision_tree, random_forest, pysr
- Identical seeded train/test splits and 1000-row observation budgets
- Random seeds: 42, 43, 44

## Actual results

| Model | Runs | Mean MAE | Mean RMSE | Mean R² | Mean fit time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| decision_tree | 36 | 1.48033 | 2.05037 | 0.927534 | 0.002 |
| linear_regression | 36 | 1.97993 | 2.77704 | 0.820564 | 0.001 |
| polynomial_regression | 36 | 0.645433 | 0.946518 | 0.957465 | 0.002 |
| pysr | 36 | 1.70366 | 2.43944 | 0.887532 | 0.466 |
| random_forest | 36 | 0.78415 | 1.13103 | 0.969823 | 0.143 |

Detailed per-dataset, per-seed metrics and SymPy/numerical equivalence checks are in `results/phase1/experiment_results.csv`.

## Exact equation recovery

PySR recovered the exact ground-truth equation in every seed for:

- `feynman_I_12_1`
- `feynman_I_12_5`
- `feynman_I_25_13`

## Failed experiments

None.

## Automated tests

```text
14 passed in 2.81s
```

## Reproducibility

- Run `python phase1_benchmark.py --dataset all --seeds 42 43 44 --budget 1000 --models linear_regression polynomial_regression decision_tree random_forest pysr`.
- Data are fetched from the official PMLB repository; the local PMLB cache is ignored by Git.
- PySR uses serial CPU execution, deterministic mode, and a fixed seed.
- Model artifacts under `models/phase1/` are ignored and not committed.

## Limitations

- This is a CPU-compatible feasibility benchmark, not a full SRBench leaderboard.
- The 1,000-row budget and short PySR search limits are intentional.
- Numerical equivalence is checked against the catalog equation on the held-out test rows.
