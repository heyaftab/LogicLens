from dataclasses import replace
from pathlib import Path

import pytest
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from business_engines import generate_inputs, get_engine
from phase2_1_models import ConditionalSymbolicModel
from phase3_1_active_learning import (
    ActiveLearningConfig,
    ActiveLearningEngine,
    BlackBoxEngine,
    learned_boundary_distance,
    normalized_distance,
    deterministic_initial_indices,
)
from phase3_1_benchmark import (
    area_under_learning_curve,
    prepare_data,
    recovery_stability,
)
from phase3_1_active_learning import (
    committee_uncertainty,
)
from phase3_1_benchmark import build_configured_pysr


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


def test_candidate_generation_does_not_evaluate_targets() -> None:
    engine = get_engine("simple_two_branch")

    def forbidden(_X):
        raise AssertionError("Target evaluation occurred.")

    engine_without_evaluation = replace(
        engine,
        truth_function=forbidden,
    )
    X = generate_inputs(engine_without_evaluation, 20, seed=42)

    assert X.shape == (20, 2)
    assert np.isfinite(X).all()


def test_large_pool_and_limited_budget() -> None:
    engine = get_engine("simple_two_branch")
    candidate_X, validation_X, test_X = prepare_data(
        engine,
        seed=42,
        candidate_count=5000,
        validation_count=10,
        test_count=100,
    )
    initial = deterministic_initial_indices(5000, 30, seed=42)
    learner = ActiveLearningEngine(
        candidate_X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(
            initial_samples=30,
            batch_size=10,
            max_budget=50,
            validation_samples=10,
            seed=42,
        ),
        "random",
        initial,
        validation_X,
    )
    learner.run_to_budget()

    assert candidate_X.shape[0] == 5000
    assert learner.query_count() == 50
    assert len(learner.labeled_indices) == 40
    assert len(set(learner.labeled_indices)) == 40
    assert test_X.shape == (100, 2)


def test_duplicate_acquisition_is_rejected() -> None:
    engine = get_engine("simple_two_branch")
    candidate_X, validation_X, _ = prepare_data(
        engine,
        seed=42,
        candidate_count=5000,
        validation_count=10,
        test_count=100,
    )
    learner = ActiveLearningEngine(
        candidate_X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(),
        "random",
        deterministic_initial_indices(5000, 30, seed=42),
        validation_X,
    )
    learner.initialize()

    try:
        learner._query(np.array([0, 0]))
    except ValueError:
        return
    raise AssertionError("Duplicate query was not rejected.")


def test_feature_normalized_boundary_distance() -> None:
    X = np.array(
        [
            [0.0],
            [10.0],
            [20.0],
        ]
    )
    tree = DecisionTreeRegressor(
        max_depth=1,
        random_state=42,
    ).fit(X, np.array([0.0, 1.0, 2.0]))
    scale = np.array([10.0])

    distance = learned_boundary_distance(tree, X, scale)
    threshold = tree.tree_.threshold[0]
    expected = np.min(
        np.abs(X - threshold) / scale,
        axis=1,
    )

    np.testing.assert_allclose(distance, expected)


def test_batch_diversity_prevents_redundancy() -> None:
    engine = get_engine("simple_two_branch")
    candidate_X, validation_X, _ = prepare_data(
        engine,
        seed=42,
        candidate_count=5000,
        validation_count=10,
        test_count=100,
    )
    learner = ActiveLearningEngine(
        candidate_X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(),
        "batch_diversity",
        deterministic_initial_indices(5000, 30, seed=42),
        validation_X,
    )
    learner.initialize()
    history = learner.acquire_round(batch_size=10)

    assert len(history["selected_indices"]) == 10
    assert len(set(history["selected_indices"])) == 10


def test_reproducible_acquisitions_and_identical_initials() -> None:
    engine = get_engine("simple_two_branch")
    candidate_X, validation_X, _ = prepare_data(
        engine,
        seed=42,
        candidate_count=5000,
        validation_count=10,
        test_count=100,
    )
    initial = deterministic_initial_indices(5000, 30, seed=42)
    first = ActiveLearningEngine(
        candidate_X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(seed=42),
        "adaptive_hybrid",
        initial,
        validation_X,
    )
    second = ActiveLearningEngine(
        candidate_X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(seed=42),
        "adaptive_hybrid",
        initial,
        validation_X,
    )
    first.initialize()
    second.initialize()
    first.acquire_round(batch_size=10)
    second.acquire_round(batch_size=10)

    np.testing.assert_array_equal(
        first.initial_indices,
        second.initial_indices,
    )
    np.testing.assert_array_equal(
        first.acquisition_history[0]["selected_indices"],
        second.acquisition_history[0]["selected_indices"],
    )


def test_no_ground_truth_leakage_or_test_leakage() -> None:
    source = open(
        "phase3_1_active_learning.py",
        encoding="utf-8",
    ).read()
    assert "truth_branch" not in source
    assert "ground_truth" not in source
    assert "amount <= 100" not in source

    engine = get_engine("simple_two_branch")
    candidate, validation, test = prepare_data(
        engine,
        seed=42,
        candidate_count=5000,
        validation_count=10,
        test_count=100,
    )

    def overlap(left, right):
        return np.any(
            np.all(
                left[:, None, :] == right[None, :, :],
                axis=2,
            )
        )

    assert not overlap(candidate, validation)
    assert not overlap(candidate, test)
    assert not overlap(validation, test)


def test_learning_curve_computation_and_recovery_stability() -> None:
    curve = [
        {"checkpoint": 50, "committee_r2": 0.8,
         "symbolic_r2": 0.9,
         "exact_branch_recovery_fraction": 0.0},
        {"checkpoint": 100, "committee_r2": 0.9,
         "symbolic_r2": 0.96,
         "exact_branch_recovery_fraction": 1.0},
        {"checkpoint": 200, "committee_r2": 0.95,
         "symbolic_r2": 0.98,
         "exact_branch_recovery_fraction": 1.0},
    ]

    auc = area_under_learning_curve(curve, "committee_r2")
    stability = recovery_stability(curve)

    assert np.isclose(auc, 135.0)
    assert stability["first_full_recovery_observations"] == 100
    assert stability["first_full_and_error_observations"] == 100
    assert stability["recovery_persists"]


def test_exported_logic_consistency() -> None:
    engine = get_engine("simple_two_branch")
    X, y = generate_inputs(engine, 200, seed=42), None
    y = engine.truth_function(X)
    model = ConditionalSymbolicModel(
        model_factory=FakeSymbolic,
        seed=42,
        partition_method="standard",
        max_depth=1,
        min_samples_leaf=20,
    )
    model.fit(
        X[:120],
        y[:120],
        engine.feature_names,
        X[120:160],
        y[120:160],
    )

    np.testing.assert_allclose(
        model.predict(X[160:]),
        model.predict_from_export(X[160:]),
        rtol=1e-8,
        atol=1e-8,
    )


def test_chunked_distance_matches_full_distance() -> None:
    X = np.array([[0.0], [10.0], [20.0]])
    labeled = np.array([[0.0], [20.0]])

    chunked = normalized_distance(X, labeled, chunk_size=1)
    full = normalized_distance(X, labeled, chunk_size=10)

    np.testing.assert_allclose(chunked, full)


@pytest.mark.integration
def test_real_pysr_integration(tmp_path: Path) -> None:
    engine = get_engine("simple_two_branch")
    X, y = generate_inputs(engine, 200, seed=42), None
    y = engine.truth_function(X)
    model = build_configured_pysr(
        tmp_path,
        seed=42,
        iterations=4,
        timeout_seconds=30,
    )
    model.fit(
        X[:120],
        y[:120],
        variable_names=engine.feature_names,
    )

    assert str(model.sympy())
    assert model.predict(X[120:]).shape == (80,)
