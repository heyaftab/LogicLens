# Proposed methodology and research questions

**Scope.** Use public numeric schemas and outputs from deterministic simulated calculation engines. A prediction is a hypothesis about behavior within a declared domain. Many programs can agree on the same examples.

Question | Proposed hypothesis or estimand | Evidence that would challenge it
---|---|---
RQ1. How faithfully does a compact global expression predict new outputs? | Report random PySR error, operation count and fraction meeting the fidelity target for each engine. | High R² with large absolute errors, or low fidelity on one family, limits the claim.
RQ2. Does partitioning recover the right conditions and local formulas together? | Compare conditional and global recovery on the same inputs. Expect differences by regime and formula family. | Correct algebra with a displaced cutoff, uncovered branches or extra splits.
RQ3. Does adaptive selection lower error at the same budget, or meet a target at an earlier observed budget? | Primary hypothesis is a negative adaptive-minus-random mean normalized MAE difference at 500 observations. Earlier attainment is secondary. | Zero or positive difference, worse failure rates or recovery that disappears at 500.
RQ4. Which strategy is reliable within each family? | Compare all five signed-residual acquisition arms using success fractions, failed fits and dispersion across seeds. No winner is assumed. | Rank reversals or dependence on a single seed preclude a general winner.
RQ5. What is traded for fidelity or structure? | Describe nondominated combinations minimizing error, operations, queries and time while maximizing structural coverage. | A simpler matched arm may dominate. There is no composite score tuned after results.
RQ6. How often does a portable rule agree with its fitted model, and separately with the oracle? | Require independent replay within numerical tolerance. Report test error against the oracle and inspect boundary behavior separately. | One disagreement fails export verification. Perfect replay with poor oracle fidelity fails reconstruction.

## Proposed sequence

1. Freeze source, versions, roles and splits in the [runbook](team_contributions.md). Keep [offline data](dataset_selection.md) outside the query experiment.
2. Draw the same candidate and holdout arrays per engine and seed. Reveal labels only for selected rows. Begin with 30 shared inputs and acquire ten at a time. No engine thresholds, reference formulas or test errors may influence selection.
3. Train five bootstrapped ExtraTrees committee members with 20 trees each. Measure disagreement as prediction standard deviation. Diversity measures distance from labeled points. A tree learned from committee predictions supplies distances to splits along candidate paths. Adaptive weights start from parameters 0.45, 0.20 and 0.35 for disagreement, diversity and boundary proximity and vary by round and mean normalized uncertainty. These are proxies, not calibrated uncertainty.
4. Fit a global expression. In conditional arms, compare candidate tree depths with local linear fits, fit selected leaf equations with PySR and use validation to select between local and global models when permitted. The forced tree comparator bypasses validation pruning and global fallback when a partition exists. Preserve the actual selected type. A conditional arm may select a global expression.
5. Freeze the selected expression and paths. Evaluate on disjoint examples, serialize the selected program, replay it separately and compute reference diagnostics after selection. Match across arms within engine, seed and budget. Keep failures in the denominator.

## Demonstrated evidence versus hypotheses

The preflight demonstrated executable consistency on sampled inputs and recovery on one simple matched configuration. Its structural and predictive results do not establish any of the six population-level claims. No Phase 5 outcomes have been collected. The [protocol](phase5_protocol.md) defines the implemented secondary diagnostics and optional memory measurement.
