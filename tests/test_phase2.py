import numpy as np
from sklearn.linear_model import LinearRegression

from business_engines import ENGINES, generate_observations, get_engine
from phase2_benchmark import (
    equation_recovery_fraction,
    evaluate_model,
    make_split,
    threshold_recovery,
)
from phase2_models import DecisionTreePartitionSR, ResidualAwareHybrid


class FakeSymbolic:
    def __init__(self) -> None:
        self.model = LinearRegression()

    def fit(self, X, y, variable_names) -> None:
        self.model.fit(X, y)

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def sympy(self) -> str:
        return "amount+customer_type"


def test_simple_two_branch_ground_truth() -> None:
    engine = get_engine("simple_two_branch")
    X, y = generate_observations(engine, 100, seed=42)

    expected = np.where(
        X[:, 0] <= 100,
        1.1 * X[:, 0] + 5 + 2 * X[:, 1],
        0.9 * X[:, 0] + 30 + 2 * X[:, 1],
    )

    np.testing.assert_allclose(y, expected)


def test_all_engines_generate_observations() -> None:
    assert len(ENGINES) == 10
    for engine in ENGINES:
        X, y = generate_observations(engine, 50, seed=42)
        assert X.shape == (50, len(engine.feature_names))
        assert y.shape == (50,)
        assert np.isfinite(X).all()
        assert np.isfinite(y).all()


def test_nonlinear_engine_formulas() -> None:
    manufacturing = get_engine("manufacturing_cost")
    X, y = generate_observations(manufacturing, 100, seed=42)
    quantity = X[:, 0]
    expected = (
        50
        + np.where(
            quantity > 500,
            quantity**0.8 * X[:, 1] * 0.85,
            np.where(
                quantity > 100,
                quantity**0.8 * X[:, 1] * 0.90,
                quantity**0.8 * X[:, 1],
            ),
        )
        + 20 * X[:, 2]
        + 10 * X[:, 3]
    )
    np.testing.assert_allclose(y, expected)


def test_phase2_split_is_60_20_20() -> None:
    engine = get_engine("simple_two_branch")
    split = make_split(engine, seed=42, observation_budget=200)

    assert split[0].shape[0] == 120
    assert split[1].shape[0] == 40
    assert split[2].shape[0] == 40
    assert split[3].shape[0] == 120
    assert split[4].shape[0] == 40
    assert split[5].shape[0] == 40


def test_equation_recovery_fraction() -> None:
    recovery = equation_recovery_fraction(
        ["x**2", "x+1"],
        ["x*x", "x+1", "x-1"],
    )

    assert recovery == 2 / 3


def test_threshold_recovery() -> None:
    engine = get_engine("simple_two_branch")
    result = threshold_recovery(
        [{"feature": "amount", "threshold": 99.5}],
        engine.truth_thresholds,
        engine,
    )

    assert result["threshold_recovery_fraction"] == 1.0
    assert result["thresholds_matched"] == 1


def test_decision_tree_partition_sr_architecture() -> None:
    engine = get_engine("simple_two_branch")
    X_train, X_val, _, y_train, y_val, _ = make_split(
        engine,
        seed=42,
        observation_budget=200,
    )
    model = DecisionTreePartitionSR(
        model_factory=FakeSymbolic,
        seed=42,
        max_depth=2,
    )
    model.fit(
        X_train,
        y_train,
        engine.feature_names,
        X_val,
        y_val,
    )

    assert model.discovered_rules
    assert model.discovered_expressions
    assert model.rule_complexity > 0
    assert model.predict(X_val).shape == (40,)


def test_residual_aware_hybrid_architecture() -> None:
    engine = get_engine("simple_two_branch")
    X_train, X_val, _, y_train, y_val, _ = make_split(
        engine,
        seed=42,
        observation_budget=200,
    )
    model = ResidualAwareHybrid(
        model_factory=FakeSymbolic,
        seed=42,
        max_depth=2,
    )
    model.fit(
        X_train,
        y_train,
        engine.feature_names,
        X_val,
        y_val,
    )

    assert model.residual_tree.tree_.node_count > 1
    assert model.discovered_rules
    assert model.discovered_expressions
    assert model.predict(X_val).shape == (40,)


def test_standard_decision_tree_evaluation() -> None:
    engine = get_engine("simple_two_branch")
    record = evaluate_model(
        "standard_decision_tree",
        engine,
        seed=42,
        observation_budget=200,
    )

    assert record["status"] == "completed"
    assert record["train_samples"] == 120
    assert record["validation_samples"] == 40
    assert record["test_samples"] == 40
    assert record["discovered_rules"]
