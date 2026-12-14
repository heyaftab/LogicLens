# Benchmark comparison

Each ID resolves to a paper in the [source table](literature_registry.md). This table compares evidence types. A blank detail means that the checked material did not establish it. There is no common numerical leaderboard across these tasks.

Papers | Test material | What is measured | Implication for the protocol
---|---|---|---
A1 | Hybrid dynamical examples and polymer viscosity | Test MAE and learned regimes against alternative models | Score local equations and routing separately.
A2 | Real hybrid-system input/output signals | Prediction on new trajectories and inferred dynamics | Numeric signal fit cannot certify guard equality.
A3 | Three simulated legacy systems with threshold, combined and range conditions | Recovered decision logic near output changes | Include boundary checks independent of interior samples.
A4 | Feynman equations with physical constraints | Data points needed for equation rediscovery | Count validation labels and censor non-recovery.
A5 | EmpiricalBench, historical measurements and generated observations | Recovery of empirical formulas | Report search grammar and fitted constants.
B1 | SRBench and two scores from MIMIC-IV-ED | Predictive performance versus size on regression and score replication | Include tree and single-equation baselines.
B2 | Physical expression discovery including Feynman tasks | Symbolic recovery, predictive fit and search efficiency | Keep compute and data budgets distinct.
B3 | Expert interpretation and targeted stress tasks | Expert assessment, extrapolation, variable selection | Complexity alone cannot establish usability.
B4 | Known equations with noise and regression tables without formulas | Test R², model size and symbolic simplification allowing additive or multiplicative constants | State the stricter application-specific equivalence rule.
B5 | Feynman and harder equation tasks | Count of recovered expressions | Use as offline controls only.
C1 | Obfuscated and ordinary expression benchmarks | Synthesis success, false positives and compression | Report incorrect recoveries and coverage separately.
C2 | Trace examples, Tomita languages and Bluetooth Low Energy models | Correct minimal states and transitions | Compare known structure, not only held-out predictions.
C3 | Generated inputs and program outputs including markup transformations | Exact output accuracy and BLEU | String overlap is inappropriate for monetary error.
C4 | Programs, formal languages and equations | Observing versus intervening on a hidden function | Match observation access across strategies.
C5 | Stochastic reactive models | Learning cost and model accuracy | No stochastic guarantees for a deterministic experiment.
D1 | Four SR benchmarks in the ACL study | Fit, equation simplicity and out-of-distribution behavior | Test only the sampled domain here.
D2 | LLM-SRBench | Search sample budget and equation discovery performance | Do not equate generations with purchased observations.
D3 | Four designed scientific problems including physics and biology | Generalization inside and outside the observed range | Keep held-out rows distinct from extrapolation.
D4 | Expanded SRBench comparison | Accuracy, expression complexity and energy | Record runtime. Do not infer energy from time.
D5 | Feynman subset and additional SRBench tasks in the preprint | Performance as points are selected by uncertainty, diversity or Pareto ranking | Compare single criteria and combined strategies.

Before faculty submission each owner should check the exact dataset versions, splits, loss definitions, tolerances and negative results in the full papers. In particular, do not import a reported success percentage when its denominator or equivalence convention differs.
