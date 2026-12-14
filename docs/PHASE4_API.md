# Integrated Phase 4 engine

Run from the checkout root with the [virtual environment](CROSS_PLATFORM.md) activated.
The package imports the earlier phase modules directly. It requires no GPU, service or server.

## One callable, one result

```python
from logiclens import reconstruct, predict_logic, export

def authorized_calculation(rows):
    return 3 * rows[:, 0] + rows[:, 1]

result = reconstruct(
    authorized_calculation, ["units", "level"],
    {"units": "continuous", "level": "integer"},
    {"units": (0, 100), "level": (0, 3)},
    observation_budget=100, sampling="diversity", reconstruction="signed_residual",
    seed=42, mode="quick", resource_limits={"cpu_workers": 1, "chunk_size": 64},
)
print(result["metrics"], result["limitations"])
print(predict_logic(result["logic"], [[8, 1]]))
export(result, "experiments/example")
```

The callable receives an independent numeric matrix and returns one finite scalar per row.
Use an authorized, deterministic oracle. Feature names must be unique, non-reserved symbolic
identifiers. Domains have inclusive bounds. Integer and categorical features use contiguous
integer codes. Trees treat codes as ordered, so arbitrary nominal encodings can distort splits.
The domain must have enough distinct rows for all three sets. Supply a smaller configured
pool for small discrete domains. Only load trusted checkpoints, expressions and generated code.

## Architecture and verification

1. `config.py` resolves the mode, budget and resources using `workflow.py` and `runtime_config.py`.
   `domain.py` builds disjoint unlabelled inputs, enforces budgets and manages observed batches.
2. `engine.py` wraps the callable with Phase 3.1 acquisition and its ExtraTrees committee.
   Available options include random, diversity, query_by_committee, boundary_aware,
   feature_normalized_boundary, path_aware_boundary, hybrid, batch_diversity,
   uncertainty_diversity and adaptive_hybrid. Only observed training data drive selection.
3. `phase4_reconstruction.py` uses Phase 2.1 tree selection, validation pruning, local PySR,
   expression rounding and global fallback. Methods are signed_residual, absolute_residual,
   standard (target splits), local_error, pysr (one unrounded global search) and tree_sr
   (target splits with depth selection, local searches and no pruning or global competition).
   Local-error splitting uses recursive node membership and fits linear children to score splits.
4. `verification.py` queries no oracle. The caller supplies independent evaluation observations
   after fitting. The engine rejects a serialized prediction mismatch at NumPy rtol and atol
   of 1e-8. The comparison is against the selected fitted predictor after postprocessing.
   Tree routing casts features to float32 and keeps double-precision thresholds. Invalid expressions
   on fitting data can trigger linear fallback. Otherwise a nonfinite result uses the frozen
   training mean of its branch. Inspect guard counts before relying on predictions.
5. `exported_logic.py` evaluates selected paths only. The four exports are logic.json, math.txt,
   predict.py and pseudocode.txt. Import predict.py and call predict(X) with a two-dimensional
   matrix in feature order. Missing, nonfinite, fractional discrete and out-of-domain inputs raise.
6. `experiments.py` manages atomic JSON batches, result caching and strict merges.
   `__main__.py` runs jobs sequentially, with progress and ETA. CPU workers apply to committee trees.
   Set thread limits before starting Julia. An already running Julia session cannot be resized.

Normalized MAE and RMSE use the evaluation target range. A constant target leaves normalized
metrics and R² unavailable. Rule coverage is the fraction of exported branches visited.
Boundary uncertainty is the widest adjacent training gap across a path divided by its feature
range, a proxy without a probabilistic confidence interpretation. Global formulas have no split gap.
Complexity sums SymPy operation counts. Efficiency divides the fraction of evaluation errors
within 5% of target range by learning queries. Merge computes the most frequent identical
path/formula share over independent seeds. Single runs have no stability estimate.
R² below 0.90, undefined R², guard use or incomplete rule coverage triggers an unreliable flag.
This engineering screen cannot certify correctness. For unknown systems exact and approximate
equivalence remain unverified. The controlled post-fit audit separately tests branch matches.

## Modes and team assignments

Edit `configs/execution_modes.json` for base settings and `configs/integrated.json` for integrated
overrides. The latter takes precedence. Every setting below is independent of machine speed.

| Mode | Pool | Learning including 10 validation | Evaluation | Default seeds | PySR iterations / timeout per fit |
| --- | ---: | ---: | ---: | --- | --- |
| quick | 500 | 100 | 50 | 42 | 4 / 15 s |
| development | 2000 | 200 | 100 | 42–44 | 20 / 30 s |
| research | 5000 | 500 | 100 | 42–46 | 100 / 60 s |

Each starts with 30 observations and batches of 10. The default research engine list has four
engines. Research needs prior approval and the explicit `--approve-research` flag. Development
runs immediately if selected. Use `--resources configs/hardware_overrides.example.json` for
local limits. The integrated runner fixes serial symbolic searches and one Julia compute thread.
The default PySR search uses six populations, 100 cycles, max size 25, max depth 8, arithmetic,
sin, exp and sqrt. Wall time limits may cause different stopping points.

All four members should use the same source revision, requirements and scientific presets.
Each person runs only their assigned Quick command from the repository root.

```bash
python -m logiclens --engines simple_two_branch --strategies random diversity --output experiments/a.json
python -m logiclens --engines simple_two_branch --strategies query_by_committee adaptive_hybrid --output experiments/b.json
python -m logiclens --engines service_fee --strategies random diversity --output experiments/c.json
python -m logiclens --engines service_fee --strategies query_by_committee adaptive_hybrid --output experiments/d.json
```

Copy the four JSON bundles to the coordinator's experiments directory, then run

```bash
python -m logiclens --merge experiments/a.json experiments/b.json experiments/c.json experiments/d.json --output experiments/team.json
```

For both baselines and all four strategies in a single matched run, use

```bash
python -m logiclens --compare --engines simple_two_branch service_fee --seeds 42 --budget 100 --output experiments/comparison.json
```

Use `--method local_error` with a single strategy for a separate diagnostic. Set `--root`
to a fresh directory for an uncached run. Repeat the same command after interruption. Completed
jobs load from cache and partial jobs replay saved labels, refitting the committee and restarting
any incomplete PySR fit. A crash between an oracle response and disk write may repeat that batch.
Counts describe distinct observations in the experiment. Cache hits preserve original timing.
Avoid simultaneous writers for the same ID. Each directory holds observations.json and record.json
plus the exports on success. Failed records include an error and saved counts. Inspect the error
and rerun before merging. The strict merger rejects duplicates, failed jobs, differing scientific
protocols, dependency versions, source hashes or Julia versions. Merge different budgets separately.
Machine-specific timings stay attached to their original records. Review any differences before pooling.
Share only authorized data because result bundles contain observations.

## Earlier fitted-model API

Phase 4 provides a single Python API for fitting conditional symbolic models,
exporting interpretable logic, verifying export consistency and restoring
exported logic from a checkpoint.

The API is an engineering integration surface. It does not claim a new
symbolic-regression algorithm or research novelty.

## Fit and predict

```python
from phase4_reconstruction import (
    ReconstructionConfig,
    UnifiedReconstructor,
)

reconstructor = UnifiedReconstructor(
    model_factory=my_symbolic_model_factory,
    config=ReconstructionConfig(
        partition_method="signed_residual",
        max_depth=2,
        min_samples_leaf=20,
    ),
)
reconstructor.fit(
    X_train,
    y_train,
    X_validation,
    y_validation,
    feature_names,
)
predictions = reconstructor.predict(X_test)
```

The model factory must return a PySR-compatible object with `fit`, `predict`,
and `sympy` methods.

## Export and consistency

```python
logic = reconstructor.export_logic()
exported_predictions = reconstructor.predict_from_export(X_test)
verification = reconstructor.verify_export(X_test)
```

`verify_export` reports `consistent`, `max_abs_error`, and the documented
tolerance. The integrated API rejects mismatches. After checkpoint restoration only the exported predictor remains, so independent verification requires original predictions.

## Checkpoint

```python
reconstructor.save_checkpoint("results/phase4/checkpoint.json")
loaded = UnifiedReconstructor.from_checkpoint(
    "results/phase4/checkpoint.json"
)
loaded_predictions = loaded.predict(X_test)
```

Checkpoint files store configuration, feature names and exported logic. They
do not store large PySR model artifacts.

## Legacy result merging

For pre-integration JSON or CSV only, the original command uses last-write-wins semantics.

```bash
python merge_results.py \
  --input team_a.json team_b.json \
  --output merged.json \
  --format json \
  --key-fields engine strategy seed
```

The merge uses the requested key fields and keeps the later record for a
duplicate key. The command is platform-independent and uses `pathlib`.

## Quick-mode validation

Use the existing Quick Mode workflow for development:

```bash
python workflow.py --mode quick
python -m pytest tests/test_phase4.py -q
```

Do not run the full Research Mode benchmark after every code change.
