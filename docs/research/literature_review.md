# Literature summary and critical review

Prepared for 15 December 2026. The [registry](literature_registry.md) links each ID to its primary source and states how much was verified. The right column is a proposed research interpretation. All four individual reviews remain open.

## Summary table

Owner | Assigned scope | Central lesson | Decision for LogicLens
---|---|---|---
Aftab | A1–A5, architecture | Both regime-specific expressions and active equation discovery have precedents. | Test whether splitting helps relative to a single expression.
Sadika | B1–B5, evaluation | A short equation, an accurate predictor and a correct mechanism are different outcomes. | Keep three separate score families.
Amit | C1–C5, observable behavior | Execution traces can constrain models without uniquely identifying internal implementations. | Compare original outputs, fitted predictions and deployed predictions separately.
Anik | D1–D5, efficiency | A training label, a generated hypothesis and a CPU second measure different resources. | Compare under equal label budgets and disclose runtime.

## Review table

ID | Source-supported observation | Limitation or comparison to test
---|---|---
A1 | Mitrai et al. fit regime tests and local basis equations jointly by mixed-integer optimization. They report gains over global and tree alternatives on their examples. | Sequential residual splits may miss useful joint choices. Compare against ordinary partitions.
A2 | Plambeck et al. infer modes through governing dynamics and evaluate signals on new inputs. Similar dynamics can produce different trajectories under different initial conditions. | Static tariffs have no state trajectory. A tariff tier is a regime, not a dynamic system identification result.
A3 | Rathore uses rewarded interventions, groups output-changing pairs and fits trees near transitions in three simulated legacy systems. | Good boundary detection alone leaves the numeric formula on each side unresolved.
A4 | Medina and White use disagreement among candidate equations and physical constraints to guide label requests. They report reduced data needs. | LogicLens uses a tree committee and has no physical constraints. Compare committee selection to random.
A5 | Cranmer describes evolutionary exploration, simplification and constant fitting in PySR, with EmpiricalBench for historical equations. | Operator choices, optimization and search limits constrain what can be recovered.
B1 | Brush combines learned splits and nonlinear parameter fitting. The authors report competitive prediction with simpler models on their tasks. | A close rule-plus-equation comparator. Its clinical results do not predict business-engine performance.
B2 | Ruan et al. use parallel enumeration to explore candidate forms and balance fit against complexity. | Search throughput and the number of requested labels must be accounted for separately.
B3 | SRBench++ adds expert judgments and tasks such as feature selection and extrapolation. | Node count measures size. A user study would be needed for human comprehensibility.
B4 | SRBench compares regression methods on 252 problems and distinguishes prediction on unknown targets from symbolic solutions on known targets. | Its constant-offset or scale allowance could accept a wrong bill. Require literal equality for branch algebra.
B5 | AI Feynman exploits separability, symmetry and recursive decomposition with neural approximations to rediscover physics equations. | Useful smooth controls, with no requirement to identify conditional business routing.
C1 | Attias et al. combine search with local inference. They report more recovered expressions and fewer false positives in their benchmarks. | Track spurious rules and missed rules. The discrete expression domain differs from real-valued fees.
C2 | Aichernig et al. evaluate constrained recurrent models against minimal automata including Bluetooth implementations. | Structural comparison is valuable even when behavior matches. States and thresholds are different objects.
C3 | Modelizer learns mappings from grammar-generated executions using sequence translation. It can model behavior in both directions. | Output similarity alone supplies no guarantee of transparent executable formulas.
C4 | Geng et al. find benefits from interventions over passive observation in their LLM experiments, including targeted edge cases. | Test an acquisition effect under a fixed reconstruction algorithm. Do not transfer LLM findings directly.
C5 | Muškardin et al. extend active automata learning to stochastic Mealy machines and report lower learning costs with improved accuracy. | Random responses require repeated evidence. This protocol assumes deterministic responses.
D1 | Merler et al. prompt language models to propose expressions and refine through errors. They report competitive performance and simpler expressions on their benchmarks. | A contextual alternative, outside the CPU-only implementation.
D2 | Deliberate Evolution uses adaptive search operators, structural diagnosis and memory. Its reported savings concern search proposals. | Count black-box calls separately from generated candidates.
D3 | LLM-SR evolves equation programs informed by scientific priors and fits their parameters. Its authors emphasize extrapolation. | Interpolation tests do not support extrapolation claims.
D4 | The updated SRBench analysis reports no universal winner and calls for comparable tuning and resource constraints. | Predeclare one primary contrast, log failures and show results by engine.
D5 | Haut et al. compare uncertainty, diversity and their Pareto combination in genetic programming. The preferred uncertainty and distance measures depend on task assumptions. | The weighted committee baseline is not their Pareto algorithm. The boundary term needs a controlled ablation.
