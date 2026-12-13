# LogicLens Phase 2.1 Research Report

## Scope

- Separate Phase 2.1 results; previous Phase 2 evidence is preserved.
- 78 completed experiment records
- 3 engines
- Budgets: [200, 500, 1000, 2000]
- Iterations: [4, 20, 50, 100]
- Seeds: [42, 43, 44]

## Actual results

| Model | Runs | Mean R² | Exact branch recovery | Approx. branch recovery | Threshold F1 | Mean fit time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| absolute_residual | 15 | 0.97428 | 0.3333 | 0.0667 | 0.3111 | 3.135 |
| local_error | 3 | 0.999848 | 0.0000 | 0.0000 | 0.0000 | 1.266 |
| signed_residual | 9 | 0.999666 | 0.6667 | 0.1111 | 0.7407 | 2.876 |
| standard | 3 | 0.999848 | 0.0000 | 0.0000 | 0.0000 | 1.290 |
| standard_pysr | 48 | 0.998766 | 0.0000 | 0.0000 | 0.0000 | 1.139 |

## Two-branch seed variability

| Seed | R² | Exact branch recovery | Threshold precision | Threshold recall | Threshold F1 | False positives | Fit time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 5.791 |
| 43 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 4.540 |
| 44 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 4.394 |

## Standard PySR budget diagnosis

| Budget | Iterations | Mean R² | Exact recovery | Mean fit time (s) |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 4 | 0.997386 | 0.0000 | 1.856 |
| 200 | 20 | 0.998729 | 0.0000 | 0.235 |
| 200 | 50 | 0.999027 | 0.0000 | 0.575 |
| 200 | 100 | 0.999483 | 0.0000 | 1.189 |
| 500 | 4 | 0.997889 | 0.0000 | 0.098 |
| 500 | 20 | 0.999192 | 0.0000 | 0.366 |
| 500 | 50 | 0.999226 | 0.0000 | 0.920 |
| 500 | 100 | 0.999586 | 0.0000 | 1.963 |
| 1000 | 4 | 0.997744 | 0.0000 | 0.135 |
| 1000 | 20 | 0.998344 | 0.0000 | 0.640 |
| 1000 | 50 | 0.99931 | 0.0000 | 1.632 |
| 1000 | 100 | 0.999434 | 0.0000 | 3.505 |
| 2000 | 4 | 0.997769 | 0.0000 | 2.068 |
| 2000 | 20 | 0.998834 | 0.0000 | 0.370 |
| 2000 | 50 | 0.998881 | 0.0000 | 0.878 |
| 2000 | 100 | 0.999419 | 0.0000 | 1.800 |

## Representative medium and complex engines

| Engine | Runs | Mean R² | Exact branch recovery | Threshold recall | Mean fit time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| service_fee | 3 | 0.995574 | 0.0000 | 0.0000 | 3.464 |
| shipping_tiers | 3 | 0.876113 | 0.0000 | 0.0000 | 3.012 |

## Failed experiments

None.

## Automated tests

```text
21 passed in 15.21s
```

## Reproducibility

- Exact equivalence uses SymPy simplification.
- Approximate equivalence uses independent test-row numerical validation with 1e-3 relative and 1e-6 absolute tolerance.
- Threshold metrics use feature-scale tolerance and count false positive thresholds.
- Exported logic is checked against original model predictions.

## Limitations

- CPU-compatible search limits remain intentionally finite.
- Approximate equivalence is not presented as exact recovery.
- The simple engine is the primary diagnosis target.
