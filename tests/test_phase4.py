import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

from business_engines import generate_inputs, get_engine
from experiment_workflow import ResultMerger
from phase4_reconstruction import (
    ExportedLogicModel,
    ReconstructionConfig,
    UnifiedReconstructor,
)


class FakeSymbolic:
    def __init__(self) -> None:
        self.model = LinearRegression()

    def fit(self, X, y, variable_names) -> None:
        self.model.fit(X, y)

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def sympy(self) -> str:
        amount_coef, customer_coef = self.model.coef_
        return (
            f"{amount_coef}*amount+{customer_coef}*customer_type"
            f"+{self.model.intercept_}"
        )


def test_unified_api_export_consistency() -> None:
    engine = get_engine("simple_two_branch")
    X = generate_inputs(engine, 200, seed=42)
    y = engine.truth_function(X)
    reconstructor = UnifiedReconstructor(
        model_factory=FakeSymbolic,
        config=ReconstructionConfig(
            partition_method="standard",
            max_depth=1,
            min_samples_leaf=20,
        ),
    )
    reconstructor.fit(
        X[:120],
        y[:120],
        X[120:160],
        y[120:160],
        engine.feature_names,
    )

    verification = reconstructor.verify_export(X[160:])

    assert verification["consistent"]
    assert verification["max_abs_error"] <= 1e-8
    np.testing.assert_allclose(
        reconstructor.predict(X[160:]),
        reconstructor.predict_from_export(X[160:]),
        rtol=1e-8,
        atol=1e-8,
    )


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    engine = get_engine("simple_two_branch")
    X = generate_inputs(engine, 200, seed=42)
    y = engine.truth_function(X)
    reconstructor = UnifiedReconstructor(
        model_factory=FakeSymbolic,
        config=ReconstructionConfig(
            partition_method="standard",
            max_depth=1,
            min_samples_leaf=20,
        ),
    )
    reconstructor.fit(
        X[:120],
        y[:120],
        X[120:160],
        y[120:160],
        engine.feature_names,
    )
    checkpoint = tmp_path / "logiclens_phase4_checkpoint.json"
    reconstructor.save_checkpoint(checkpoint)
    loaded = UnifiedReconstructor.from_checkpoint(checkpoint)

    np.testing.assert_allclose(
        reconstructor.predict_from_export(X[160:]),
        loaded.predict(X[160:]),
        rtol=1e-8,
        atol=1e-8,
    )
    checkpoint.unlink()


def test_global_fallback_export() -> None:
    engine = get_engine("simple_two_branch")
    X = generate_inputs(engine, 200, seed=42)
    y = engine.truth_function(X)
    reconstructor = UnifiedReconstructor(
        model_factory=FakeSymbolic,
        config=ReconstructionConfig(
            partition_method="standard",
            max_depth=1,
            min_samples_leaf=20,
        ),
    )
    reconstructor.fit(
        X[:120],
        y[:120],
        X[120:160],
        y[120:160],
        engine.feature_names,
    )
    reconstructor.model.use_global = True
    reconstructor.exported_logic = {
        "selected": "global",
        "global_expression": "amount+customer_type",
        "validation_error": 0.0,
        "leaves": [],
    }
    reconstructor.exported_model = ExportedLogicModel(
        engine.feature_names,
        reconstructor.exported_logic,
    )

    assert reconstructor.export_logic()["selected"] == "global"
    assert reconstructor.predict_from_export(X[160:]).shape == (40,)


def test_result_merger_deduplicates_by_key(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(
        json.dumps(
            [
                {
                    "engine": "simple",
                    "strategy": "random",
                    "seed": 42,
                    "r2": 0.8,
                }
            ]
        ),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            [
                {
                    "engine": "simple",
                    "strategy": "random",
                    "seed": 42,
                    "r2": 0.9,
                }
            ]
        ),
        encoding="utf-8",
    )

    merged = ResultMerger.merge_json_files(
        [first, second],
        ["engine", "strategy", "seed"],
    )

    assert len(merged) == 1
    assert merged[0]["r2"] == 0.9
