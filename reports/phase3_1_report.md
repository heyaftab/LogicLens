# LogicLens Phase 3.1 Research Report

## Scope

- Separate Phase 3.1 evidence; previous phases are preserved.
- 180 experiment records
- Engines: simple_two_branch, service_fee, shipping_tiers, inventory_reorder
- Strategies: random, diversity, query_by_committee, boundary_aware, hybrid, feature_normalized_boundary, path_aware_boundary, batch_diversity, uncertainty_diversity, adaptive_hybrid
- Seeds: [42, 43, 44, 45, 46]
- Candidate pool: 5,000 unlabeled inputs
- Initial observations: 30; batch: 10; validation queries: 10
- Maximum learning queries: 500
- Checkpoints: 50, 100, 200, 500

## Actual results

| Strategy | Runs | Mean R² ± SD | Exact recovery ± SD | Threshold F1 | Target seeds | Mean time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive_hybrid | 58 | 0.969867 ± 0.05774 | 0.2040 ± 0.3734 | 0.3563 | 28% | 20.596 |
| batch_diversity | 5 | 0.999814 ± 0.0002199 | 0.3000 ± 0.4472 | 0.8000 | 0% | 12.757 |
| boundary_aware | 20 | 0.973886 ± 0.0527 | 0.1250 ± 0.2751 | 0.2567 | 20% | 14.636 |
| diversity | 19 | 0.977991 ± 0.03709 | 0.1491 ± 0.2827 | 0.2105 | 11% | 13.774 |
| feature_normalized_boundary | 5 | 0.99987 ± 0.0002906 | 0.5000 ± 0.3536 | 0.7333 | 0% | 12.718 |
| hybrid | 20 | 0.972286 ± 0.05024 | 0.0167 ± 0.0745 | 0.2250 | 5% | 14.891 |
| path_aware_boundary | 5 | 0.99987 ± 0.0002906 | 0.5000 ± 0.3536 | 0.7333 | 0% | 12.829 |
| query_by_committee | 20 | 0.976693 ± 0.04252 | 0.1500 ± 0.3285 | 0.3333 | 25% | 14.507 |
| random | 20 | 0.978298 ± 0.0376 | 0.0917 ± 0.2506 | 0.2083 | 20% | 15.839 |
| uncertainty_diversity | 5 | 0.99983 ± 0.0002494 | 0.4000 ± 0.5477 | 0.5667 | 0% | 12.238 |

## Simple-engine sample efficiency

| Strategy | Mean first full recovery | Mean first full + error target | Recovery persists |
| --- | ---: | ---: | --- |
| adaptive_hybrid | 225.0 | 225.0 | yes |
| batch_diversity | nan | nan | yes |
| boundary_aware | 225.0 | 225.0 | no |
| diversity | 150.0 | 150.0 | yes |
| feature_normalized_boundary | nan | nan | yes |
| hybrid | 200.0 | 200.0 | yes |
| path_aware_boundary | nan | nan | yes |
| query_by_committee | 280.0 | 280.0 | no |
| random | 100.0 | 100.0 | no |
| uncertainty_diversity | nan | nan | yes |

### Learning-curve area

| Strategy | Committee R² AUC | Symbolic R² AUC | Exact recovery AUC |
| --- | ---: | ---: | ---: |
| adaptive_hybrid | 449.0 | 449.9 | 208.8 |
| batch_diversity | 449.9 | 0.0 | 0.0 |
| boundary_aware | 447.0 | 449.9 | 177.5 |
| diversity | 449.5 | 449.8 | 162.5 |
| feature_normalized_boundary | 447.0 | 0.0 | 0.0 |
| hybrid | 449.4 | 449.9 | 115.0 |
| path_aware_boundary | 447.0 | 0.0 | 0.0 |
| query_by_committee | 449.5 | 449.5 | 187.5 |
| random | 449.6 | 449.9 | 170.0 |
| uncertainty_diversity | 449.6 | 0.0 | 0.0 |

## Development hyperparameter selection

| Adaptive weights (uncertainty/diversity/boundary) | Mean exact recovery | Target seeds | Mean R² | Mean time (s) |
| --- | ---: | ---: | ---: | ---: |
| [0.45, 0.2, 0.35] | 0.7000 | 5/5 | 0.999868 | 31.519 |
| [0.55, 0.25, 0.2] | 0.5000 | 3/5 | 0.999936 | 31.239 |
| [0.7, 0.2, 0.1] | 0.6000 | 4/5 | 0.999792 | 27.688 |

The 0.45/0.20/0.35 configuration was selected on the simple development engine because it achieved the highest mean exact recovery and reached the target in all five seeds.


## Selected adaptive configuration on separate engines

| Engine | Runs | Mean R² | Exact branch recovery | Threshold F1 |
| --- | ---: | ---: | ---: | ---: |
| inventory_reorder | 5 | 0.991728 | 0.0000 | 0.0000 |
| service_fee | 5 | 0.995513 | 0.0000 | 0.0000 |
| shipping_tiers | 4 | 0.868905 | 0.0000 | 0.4167 |
| simple_two_branch | 5 | 0.999868 | 0.7000 | 0.7000 |

## Signed versus absolute residual diagnostic

| Engine | Partition | Runs | Mean R² | Exact branch recovery |
| --- | --- | ---: | ---: | ---: |
| service_fee | absolute_residual | 5 | 0.995122 | 0.0000 |
| service_fee | signed_residual | 10 | 0.995169 | 0.0000 |
| shipping_tiers | absolute_residual | 5 | 0.873379 | 0.0000 |
| shipping_tiers | signed_residual | 8 | 0.879251 | 0.0417 |

## Branch coverage and residual diagnostics

| Engine | Mean branch coverage | Mean residual std | Mean absolute residual |
| --- | ---: | ---: | ---: |
| inventory_reorder | 1.0000 | 8.1587 | 6.5818 |
| service_fee | 1.0000 | 17.4550 | 14.1633 |
| shipping_tiers | 1.0000 | 19.0780 | 15.8246 |

## Paired comparison versus random

| Engine | Strategy | Metric | Mean difference | SD difference |
| --- | --- | --- | ---: | ---: |
| inventory_reorder | adaptive_hybrid | exact_branch_recovery_fraction | 0 | 0 |
| inventory_reorder | adaptive_hybrid | normalized_mae | 0.00324652 | 0.00756 |
| inventory_reorder | adaptive_hybrid | r2 | -0.00275882 | 0.005397 |
| inventory_reorder | adaptive_hybrid | threshold_f1 | 0 | 0 |
| inventory_reorder | boundary_aware | exact_branch_recovery_fraction | 0 | 0 |
| inventory_reorder | boundary_aware | normalized_mae | 0.00158367 | 0.004248 |
| inventory_reorder | boundary_aware | r2 | -0.000652809 | 0.002661 |
| inventory_reorder | boundary_aware | threshold_f1 | 0 | 0 |
| inventory_reorder | diversity | exact_branch_recovery_fraction | 0 | 0 |
| inventory_reorder | diversity | normalized_mae | 9.37298e-05 | 0.005494 |
| inventory_reorder | diversity | r2 | 0.000245422 | 0.003168 |
| inventory_reorder | diversity | threshold_f1 | 0 | 0 |
| inventory_reorder | hybrid | exact_branch_recovery_fraction | 0 | 0 |
| inventory_reorder | hybrid | normalized_mae | 0.000697968 | 0.006344 |
| inventory_reorder | hybrid | r2 | -0.000615237 | 0.004148 |
| inventory_reorder | hybrid | threshold_f1 | 0 | 0 |
| inventory_reorder | query_by_committee | exact_branch_recovery_fraction | 0 | 0 |
| inventory_reorder | query_by_committee | normalized_mae | -5.68601e-05 | 0.007348 |
| inventory_reorder | query_by_committee | r2 | -0.000151656 | 0.005198 |
| inventory_reorder | query_by_committee | threshold_f1 | 0 | 0 |
| service_fee | adaptive_hybrid | exact_branch_recovery_fraction | 0 | 0 |
| service_fee | adaptive_hybrid | normalized_mae | -0.00136115 | 0.006211 |
| service_fee | adaptive_hybrid | r2 | 0.000578829 | 0.003577 |
| service_fee | adaptive_hybrid | threshold_f1 | -0.133333 | 0.276 |
| service_fee | boundary_aware | exact_branch_recovery_fraction | 0 | 0 |
| service_fee | boundary_aware | normalized_mae | -0.00195612 | 0.003977 |
| service_fee | boundary_aware | r2 | 0.00087253 | 0.002727 |
| service_fee | boundary_aware | threshold_f1 | -0.133333 | 0.2981 |
| service_fee | diversity | exact_branch_recovery_fraction | 0 | 0 |
| service_fee | diversity | normalized_mae | -0.00297595 | 0.00295 |
| service_fee | diversity | r2 | 0.00191863 | 0.001977 |
| service_fee | diversity | threshold_f1 | -0.133333 | 0.2981 |
| service_fee | hybrid | exact_branch_recovery_fraction | 0 | 0 |
| service_fee | hybrid | normalized_mae | 0.00102918 | 0.007042 |
| service_fee | hybrid | r2 | -0.000710708 | 0.004893 |
| service_fee | hybrid | threshold_f1 | -0.133333 | 0.2981 |
| service_fee | query_by_committee | exact_branch_recovery_fraction | 0 | 0 |
| service_fee | query_by_committee | normalized_mae | -0.00308825 | 0.006692 |
| service_fee | query_by_committee | r2 | 0.00174755 | 0.003903 |
| service_fee | query_by_committee | threshold_f1 | -0.133333 | 0.2981 |
| shipping_tiers | adaptive_hybrid | exact_branch_recovery_fraction | -0.0512821 | 0.1849 |
| shipping_tiers | adaptive_hybrid | normalized_mae | 0.0136453 | 0.03771 |
| shipping_tiers | adaptive_hybrid | r2 | -0.0433958 | 0.08294 |
| shipping_tiers | adaptive_hybrid | threshold_f1 | 0.358974 | 0.522 |
| shipping_tiers | boundary_aware | exact_branch_recovery_fraction | -0.0666667 | 0.1491 |
| shipping_tiers | boundary_aware | normalized_mae | -0.00100319 | 0.04629 |
| shipping_tiers | boundary_aware | r2 | -0.0181787 | 0.0928 |
| shipping_tiers | boundary_aware | threshold_f1 | 0.06 | 0.523 |
| shipping_tiers | diversity | exact_branch_recovery_fraction | 0 | 0 |
| shipping_tiers | diversity | normalized_mae | -6.18556e-05 | 0.004825 |
| shipping_tiers | diversity | r2 | 0.00057065 | 0.01068 |
| shipping_tiers | diversity | threshold_f1 | -0.1 | 0.2236 |
| shipping_tiers | hybrid | exact_branch_recovery_fraction | 0 | 0.2357 |
| shipping_tiers | hybrid | normalized_mae | 0.00755379 | 0.04396 |
| shipping_tiers | hybrid | r2 | -0.0227075 | 0.08391 |
| shipping_tiers | hybrid | threshold_f1 | 0.266667 | 0.4802 |
| shipping_tiers | query_by_committee | exact_branch_recovery_fraction | -0.0666667 | 0.1491 |
| shipping_tiers | query_by_committee | normalized_mae | 0.00108463 | 0.0237 |
| shipping_tiers | query_by_committee | r2 | -0.00825674 | 0.04799 |
| shipping_tiers | query_by_committee | threshold_f1 | 0.333333 | 0.4714 |
| simple_two_branch | adaptive_hybrid | exact_branch_recovery_fraction | 0.275 | 0.6781 |
| simple_two_branch | adaptive_hybrid | normalized_mae | -0.00259526 | 0.004443 |
| simple_two_branch | adaptive_hybrid | r2 | 0.000319931 | 0.000487 |
| simple_two_branch | adaptive_hybrid | threshold_f1 | 0.208333 | 0.6372 |
| simple_two_branch | batch_diversity | exact_branch_recovery_fraction | 0 | 0.7071 |
| simple_two_branch | batch_diversity | normalized_mae | -0.0016756 | 0.004592 |
| simple_two_branch | batch_diversity | r2 | 0.00025678 | 0.0005153 |
| simple_two_branch | batch_diversity | threshold_f1 | 0.333333 | 0.527 |
| simple_two_branch | boundary_aware | exact_branch_recovery_fraction | 0.2 | 0.5701 |
| simple_two_branch | boundary_aware | normalized_mae | -0.00306565 | 0.003317 |
| simple_two_branch | boundary_aware | r2 | 0.000312435 | 0.000386 |
| simple_two_branch | boundary_aware | threshold_f1 | 0.266667 | 0.4346 |
| simple_two_branch | diversity | exact_branch_recovery_fraction | 0.25 | 0.5 |
| simple_two_branch | diversity | normalized_mae | -0.00347615 | 0.004018 |
| simple_two_branch | diversity | r2 | 0.00037681 | 0.0004351 |
| simple_two_branch | diversity | threshold_f1 | 0.416667 | 0.5693 |
| simple_two_branch | feature_normalized_boundary | exact_branch_recovery_fraction | 0.2 | 0.5701 |
| simple_two_branch | feature_normalized_boundary | normalized_mae | -0.00306565 | 0.003317 |
| simple_two_branch | feature_normalized_boundary | r2 | 0.000312435 | 0.000386 |
| simple_two_branch | feature_normalized_boundary | threshold_f1 | 0.266667 | 0.4346 |
| simple_two_branch | hybrid | exact_branch_recovery_fraction | -0.3 | 0.4472 |
| simple_two_branch | hybrid | normalized_mae | 0.000866441 | 0.003623 |
| simple_two_branch | hybrid | r2 | -1.38176e-05 | 0.0004506 |
| simple_two_branch | hybrid | threshold_f1 | -0.0666667 | 0.7601 |
| simple_two_branch | path_aware_boundary | exact_branch_recovery_fraction | 0.2 | 0.5701 |
| simple_two_branch | path_aware_boundary | normalized_mae | -0.00306565 | 0.003317 |
| simple_two_branch | path_aware_boundary | r2 | 0.000312435 | 0.000386 |
| simple_two_branch | path_aware_boundary | threshold_f1 | 0.266667 | 0.4346 |
| simple_two_branch | query_by_committee | exact_branch_recovery_fraction | 0.3 | 0.5701 |
| simple_two_branch | query_by_committee | normalized_mae | -0.00236543 | 0.003615 |
| simple_two_branch | query_by_committee | r2 | 0.000243968 | 0.0004503 |
| simple_two_branch | query_by_committee | threshold_f1 | 0.3 | 0.3801 |
| simple_two_branch | uncertainty_diversity | exact_branch_recovery_fraction | 0.1 | 0.5477 |
| simple_two_branch | uncertainty_diversity | normalized_mae | -0.0019337 | 0.002398 |
| simple_two_branch | uncertainty_diversity | r2 | 0.000272425 | 0.0003044 |
| simple_two_branch | uncertainty_diversity | threshold_f1 | 0.1 | 0.3249 |

## Failed experiments

- shipping_tiers / adaptive_hybrid / seed 44: ValueError: Exported logic does not reproduce model predictions. / adaptive weights not recorded
- simple_two_branch / diversity / seed 46: ValueError: Exported logic does not reproduce model predictions. / adaptive weights not recorded
- shipping_tiers / adaptive_hybrid / seed 44: ValueError: Exported logic does not reproduce model predictions. / adaptive weights [0.45, 0.2, 0.35]

## Automated tests

```text
44 passed in 19.81s
```

## Reproducibility

- Candidate inputs are generated without target evaluation.
- Validation queries are included in the 500-query learning budget.
- Test queries are separate and never used for acquisition or model selection.
- Initial observations and candidate pools are identical across strategies for each engine and seed.
- All sampling decisions use acquired observations and learned model information only.

## Limitations

- This is CPU-compatible feasibility evidence, not a claim of universally superior active sampling.
- Exact branch recovery is intentionally stricter than predictive R².
- A 500-query budget and finite PySR search remain deliberate constraints.
