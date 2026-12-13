# LogicLens Phase 2.1 Correction Report

## Scope

This report preserves the original Phase 2.1 evidence and records a corrected
evaluation of signed-residual partitioning on the medium and complex engines.

- Engines: `service_fee`, `shipping_tiers`
- Partition: signed residual
- Observations: 500
- PySR iterations: 100
- Timeout: 60 seconds
- Seeds: 42, 43, 44
- Complete compound conditions evaluated on independent test points

## Actual results

| Engine | Runs | Mean R² | Exact branch recovery | Approx. branch recovery | Threshold precision | Threshold recall | Threshold F1 | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| service_fee | 3 | 0.996265 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |
| shipping_tiers | 3 | 0.919382 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |

The corrected evaluation found no exact or approximate branch recovery on
either engine. Threshold precision, recall and F1 were zero, and no false
positive thresholds were discovered.

## Interpretation

The matched signed-residual configuration does not generalize the successful
simple two-branch reconstruction to these medium and complex engines.
Prediction R² remains high for `service_fee`, but exact branch reconstruction
remains unresolved. This is consistent with the Phase 3 negative results and
shows why predictive accuracy is not a sufficient reconstruction criterion.

## Artifacts

- `results/phase3/phase2_1_correction/experiment_results.csv`
- `results/phase3/phase2_1_correction/experiment_results.json`
