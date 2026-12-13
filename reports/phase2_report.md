# LogicLens Phase 2 Research Report

## Scope

- Controlled synthetic business calculation engines
- 10 engines
- 5 model families
- 200 observations per engine
- Random seeds: 42, 43, 44
- 60% train, 20% validation, 20% test partitions

## Actual results

| Model | Runs | MAE | Norm. MAE | RMSE | Norm. RMSE | R² | Eq. recovery | Threshold recovery | Rule complexity | Fit time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decision_tree_partition_sr | 30 | 443.735 | 0.0507574 | 586.749 | 0.0654189 | 0.907461 | 0.0000 | 0.0833 | 22.83 | 0.215 |
| random_forest | 30 | 333.842 | 0.0428034 | 420.885 | 0.0543582 | 0.941886 | 0.0000 | 0.8667 | 2309.33 | 0.057 |
| residual_aware_hybrid | 30 | 589.656 | 0.0577768 | 754.309 | 0.0736173 | 0.875197 | 0.0000 | 0.1333 | 20.60 | 0.193 |
| standard_decision_tree | 30 | 600.724 | 0.0913972 | 745.659 | 0.112252 | 0.769577 | 0.0000 | 0.0833 | 7.87 | 0.001 |
| standard_pysr | 30 | 1047.34 | 0.0913615 | 1284.52 | 0.111723 | 0.712282 | 0.0000 | 0.0000 | 3.67 | 0.221 |

Detailed discovered equations, rules, metrics, and failures are saved in `results/phase2/experiment_results.csv`.

## Failed experiments

None.

## Automated tests

```text
14 passed in 3.24s
```

## Reproducibility

- Run `python phase2_benchmark.py --engine all --seeds 42 43 44 --budget 200 --models standard_decision_tree random_forest standard_pysr decision_tree_partition_sr residual_aware_hybrid`.
- Ground-truth formulas and conditions are held in `business_engines.py`; model training receives only observations.
- The hybrid uses absolute global-PySR residuals to train a residual decision tree, then fits separate PySR models in its leaves.
- Validation rows select between the global and partitioned prediction paths without being used for final test evaluation.
- PySR runs serially on CPU with deterministic settings.

## Limitations

- This is controlled synthetic experimental data, not a real production business dataset.
- Equation recovery is exact symbolic branch matching and may be conservative for approximate constants.
- Threshold recovery uses a feature-scale tolerance.
- The CPU-friendly search is intentionally short.
