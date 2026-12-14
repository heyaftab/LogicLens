# Phase 5.0 readiness decision · 14 December 2026

**Accepted for faculty review. Research execution still requires explicit approval.** No assigned job ran. The [Project Update 1 packet](../docs/research/README.md) covers 15 December. The [compatibility report](phase5_compatibility.md) separates hosted runners, local tests and simulated failures.

## Derived evaluation update

The [post-fit evaluator](../logiclens/evaluation.py) reads only saved evidence. The [merger](../phase5.py) retains the adaptive hybrid minus random signed-residual normalized MAE comparison at **500 learning queries** as the primary endpoint. It reports per-engine and per-arm success fractions over all five assigned seeds, paired observations at 200 and 500, and replay diagnostics at the closest observed examples in adjacent reference tiers. It never adds oracle queries.

* Fidelity describes observed output error and export consistency. Symbolic agreement requires simplification to zero for matched branch expressions. Threshold F1 permits a location tolerance. Neither perfect predictions nor full threshold credit establishes exact cutoffs or global equivalence.
* Failed and unavailable evaluations cannot earn success. They remain in assigned denominators. Missing follow-ups are distinct from observed losses. Undefined R² or normalized MAE precludes a fidelity decision. Areas require two valid normalized errors. No eligible follow-ups gives null persistence. Incomplete shards and completed records without held-out evidence fail validation.
* Local checks on the changed source passed **91 lightweight tests** in 16.48 seconds (four deselected) and **two targeted PySR integration tests** in 14.28 seconds. The latter emitted a single warning about the fixed Julia thread count. Commands were `python -m pytest -q --tb=short` and `python -m pytest -q -m integration tests/test_integration.py --tb=short`. Controlled fixtures tested the JSON merge path, approximate thresholds, missing tiers, diagnostic failures, undefined scores, per-seed pairing and float32 routing. No scientific outcomes were generated.
* The [runbook](../docs/research/team_contributions.md) records the updated source digest and unchanged manifest digest. Discard no historical evidence. Use the regenerated [roster](../docs/research/assignments.csv) for the new freeze.

## GitHub verification for bfdd82b

The [smoke matrix](https://github.com/heyaftab/LogicLens/actions/runs/49254998909) passed all six jobs. The [portable workflow](https://github.com/heyaftab/LogicLens/actions/runs/49254998774) finished with failure. All three real PySR jobs, the Ubuntu producer and Windows consumer passed. The [macOS consumer](https://github.com/heyaftab/LogicLens/actions/runs/49254998774/job/151534767593) was cancelled before execution. GitHub reported that no hosted runner acquired the job after multiple attempts and flagged macOS arm64 capacity constraints. A requested single-job retry was denied by the GitHub integration (HTTP 403), and the browser was signed out.

As a separate local check, the actual Ubuntu artifact 16735716426 matched its published SHA-256 `738d2301a3807d789764efcf9e1dd279fbf5f872321bc53d1c87a3749f49e9ca`. Running `check_transfer.py consume` against that artifact on macOS using a temporary Git archive of bfdd82b passed the deterministic fixture checks for cache reuse, checkpoint recovery, failure retention and merging. The archive had no Git metadata, so commit lookup fell back to null. This does not turn the hosted cancellation into a pass. The new evaluation changes were tested locally. A successful hosted retry remains outstanding.

## Audit of the starting point

At [ca1a54d](https://github.com/heyaftab/LogicLens/commit/ca1a54d) the previous preflight reported 77 lightweight and four integration tests. The Phase 5.0 faculty preparation pass ran the 77 lightweight tests and only the two real compatibility tests in tests/test_integration.py. The archived-data test checked the 12 quick records and compared all six saved replication records. Both implementations recovered both expressions on seeds 42–44 using the same 300/100/100 allocation. This is a replay of evidence, not a new fit of the historical pilot. No prior results, datasets, reports, model implementations or tests changed.

The previous Ubuntu producer failed before running its test. [bb6d6a6](https://github.com/heyaftab/LogicLens/commit/bb6d6a6) pins that image, adds a CPU integration job for each OS and records the final team. There were no obsolete team-name matches in tracked active material. The old report remains historical. Use the updated [hashes and commands](../docs/research/team_contributions.md).

## Literature and contribution

The [registry](../docs/research/literature_registry.md) assigns five references to each member. All 20 have original-source support for the scoped summaries. Full individual reviews remain pending. Modelizer's final issue metadata is unresolved. Several references are verified as preprints only. The [comparative review](../docs/research/literature_review.md) and [benchmark table](../docs/research/benchmark_analysis.md) separate reported findings from recommendations.

Brush, symbolic decision trees and PS-Tree directly challenge a claim of new conditional modeling. BlackBoxToBlueprint already explores software transitions. Medina and White and Haut et al. establish prior active equation discovery and mixed acquisition criteria. The [defensible hypothesis](../docs/research/research_gap.md) concerns whether matched observations recover routing and formulas together and whether executable replay exposes fidelity gaps. Negative results are informative.

## Decision on the design

Retain the 400 planned jobs and the existing primary contrast. IDs were regenerated because the scientific source now includes the derived metrics. Comparing adaptive and random signed residuals at 500 queries permits a paired predictive test. The [six questions](../docs/research/methodology.md) also address global fit, structural recovery, budget attainment, strategy reliability, costs and export fidelity. The [protocol](../docs/research/phase5_protocol.md) defines the implemented secondary criteria. It does not authorize additional runs.

* Verified 400 distinct IDs and 100 assignments for each of Aftab, Sadika, Amit and Anik. The manifest is unchanged from bfdd82b. Every assignment was checked against its regenerated source-specific identifier. [Assignments](../docs/research/assignments.csv) are expected identifiers, not observations.
* Allocate roughly 14 warm minutes per person under the simple-engine proxy or 43 minutes under the slower scenario. Setup, extra leaves and timeouts may dominate. Compare laptop timings within matched blocks.
* No unique novelty or general superiority claim is justified. All four evaluation engines have prior project exposure. They are prospective evaluation cases, not blind external benchmarks. Each models a three-tier calculation driven by two thresholds on one feature. Five seeds, ten validation rows and two budgets further limit inference. Do not generalize to arbitrary business software. There are no industrial or sequential-system observations. Fixed Feynman rows remain offline reference data.
* A specific boundary-component effect requires a matched ablation. The optional 40 additional jobs are excluded. The current weighted baseline changes two factors at once.
* The merger computes success rates, first observed success, persistence, two-point area and boundary diagnostics. Peak memory remains optional and unmeasured. Do not tune on the evaluation engines.
* Each owner should verify publication details and complete their own appraisal. Recheck versions, matching source hashes, environment and resource constraints on all four actual laptops. Julia package resolution and platform arithmetic can still differ. Archive environment output with the results.

## Go/no-go checklist

1. Agree on the [dataset split](../docs/research/dataset_selection.md), metric definitions, failure policy and exact scope of the claims.
2. Confirm the frozen revision on all laptops, including two local integration checks per member. Check available storage, power and spare RAM.
3. Obtain explicit approval. Until then, only inspect the dry plan with `python phase5.py`.
4. After approval use the [member runbook](../docs/research/team_contributions.md). Retain failures, missing-pair counts, diagnostic errors, runtime metadata and original shard files. Do not revise tolerances based on the final results.
