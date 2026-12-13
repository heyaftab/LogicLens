# LogicLens Phase 3 Research Report

## Scope

- Separate Phase 3 results; previous evidence is preserved.
- 45 experiment records
- Engines: simple_two_branch, service_fee, shipping_tiers
- Strategies: random, diversity, query_by_committee, boundary_aware, hybrid
- Seeds: [42, 43, 44]
- Initial samples: 30; acquisition batch: 10; validation queries: 10
- Observation checkpoints: 50, 100, 200, 500

## Actual results

| Strategy | Runs | Mean R² | Exact branch recovery | Threshold F1 | Mean total time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| boundary_aware | 9 | 0.972755 | 0.1667 | 0.5370 | 13.303 |
| diversity | 9 | 0.967614 | 0.2778 | 0.5741 | 13.801 |
| hybrid | 9 | 0.976738 | 0.1111 | 0.2407 | 13.566 |
| query_by_committee | 9 | 0.970509 | 0.1111 | 0.3148 | 13.203 |
| random | 9 | 0.969505 | 0.1667 | 0.2778 | 17.559 |

## Simple two-branch sample efficiency

| Strategy | Seed 42 | Seed 43 | Seed 44 | Reached all seeds |
| --- | ---: | ---: | ---: | --- |
| random | not reached | 200 | 100 | no |
| diversity | 100 | 100 | 200 | yes |
| query_by_committee | 100 | 200 | not reached | no |
| boundary_aware | 50 | 50 | 500 | yes |
| hybrid | 200 | 200 | 200 | yes |

## Medium and complex engine results

| Engine | Strategy | Mean R² | Exact branch recovery | Threshold F1 |
| --- | --- | ---: | ---: | ---: |
| service_fee | boundary_aware | 0.994396 | 0.0000 | 0.2222 |
| service_fee | diversity | 0.996368 | 0.0000 | 0.2222 |
| service_fee | hybrid | 0.995184 | 0.0000 | 0.0000 |
| service_fee | query_by_committee | 0.997278 | 0.0000 | 0.0000 |
| service_fee | random | 0.996608 | 0.0000 | 0.0000 |
| shipping_tiers | boundary_aware | 0.923868 | 0.0000 | 0.6667 |
| shipping_tiers | diversity | 0.906474 | 0.0000 | 0.6111 |
| shipping_tiers | hybrid | 0.935355 | 0.0000 | 0.2222 |
| shipping_tiers | query_by_committee | 0.914535 | 0.0000 | 0.3889 |
| shipping_tiers | random | 0.911906 | 0.0000 | 0.2222 |

## Failed experiments

None.

## Automated tests

```text
33 passed in 17.69s
```

## Reproducibility

- Candidate, validation and test observations are generated from different deterministic seeds.
- Validation queries are included in the observation budget.
- Test observations are never used for acquisition or selection.
- Initial samples are identical across strategies for each engine/seed.
- Ground-truth formulas and thresholds are evaluation-only.

## Limitations

- The active-learning committee uses lightweight bootstrapped ExtraTrees models; PySR is used only for final reconstruction.
- Exact branch recovery remains the primary reconstruction target.
- Results are CPU-compatible feasibility evidence, not a claim of universally superior active sampling.
