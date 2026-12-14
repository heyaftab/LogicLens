# Phase 4 unified reconstruction API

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
tolerance. A non-consistent export raises a clear error before the result is
accepted.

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

## Result merging

Distributed team members can merge JSON or CSV result files:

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
