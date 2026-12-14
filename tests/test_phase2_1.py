import pytest
import numpy as np
from sklearn.linear_model import LinearRegression

from business_engines import generate_observations, get_engine
from phase2_1_benchmark import (
    approximate_equivalence,
    evaluate_standard_pysr,
    exact_equivalence,
    condition_mask,
    ground_truth_branch_masks,
    threshold_metrics,
)
from phase2_1_models import ConditionalSymbolicModel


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


class ZeroSymbolic:
    def fit(self, X, y, variable_names) -> None:
        pass

    def predict(self, X) -> np.ndarray:
        return np.zeros(X.shape[0])

    def sympy(self) -> str:
        return "0"


def test_rule_to_equation_mapping_and_export_consistency() -> None:
    engine = get_engine("simple_two_branch")
    X, y = generate_observations(engine, 200, seed=42)
    X_train, X_val = X[:120], X[120:160]
    y_train, y_val = y[:120], y[120:160]
    model = ConditionalSymbolicModel(
        model_factory=FakeSymbolic,
        seed=42,
        partition_method="standard",
        max_depth=1,
        min_samples_leaf=20,
    )
    model.fit(
        X_train,
        y_train,
        engine.feature_names,
        X_val,
        y_val,
    )

    logic = model.export_logic()
    assert logic["leaves"]
    assert logic["leaves"][0]["decision_path"]
    assert logic["leaves"][0]["expression"]
    assert logic["leaves"][0]["training_observations"] > 0
    np.testing.assert_allclose(
        model.predict(X_val),
        model.predict_from_export(X_val),
        rtol=1e-8,
        atol=1e-8,
    )


def test_configured_max_depth_is_respected() -> None:
    engine = get_engine("simple_two_branch")
    X, y = generate_observations(engine, 200, seed=42)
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

    assert model.tree is not None
    assert model.tree.get_depth() <= 1


def test_global_model_fallback_export() -> None:
    engine = get_engine("simple_two_branch")
    X, y = generate_observations(engine, 200, seed=42)
    model = ConditionalSymbolicModel(
        model_factory=ZeroSymbolic,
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

    logic = model.export_logic()
    assert model.use_global
    assert logic["selected"] == "global"
    assert logic["global_expression"] == "0"
    assert logic["leaves"] == []
    np.testing.assert_array_equal(
        model.predict(X[160:]),
        model.predict_from_export(X[160:]),
    )


def test_threshold_precision_recall_and_f1() -> None:
    engine = get_engine("simple_two_branch")
    metrics = threshold_metrics(
        [
            {"feature": "amount", "threshold": 99.5},
            {"feature": "amount", "threshold": 99.5},
            {"feature": "amount", "threshold": 40.0},
        ],
        engine.truth_thresholds,
        engine,
    )

    assert metrics["threshold_precision"] == 0.5
    assert metrics["threshold_recall"] == 1.0
    assert metrics["threshold_f1"] == 2 / 3
    assert metrics["false_positive_threshold_count"] == 1


def test_exact_and_approximate_equivalence_are_distinct() -> None:
    X = np.array([[1.0, 0.0], [2.0, 1.0]])
    y = np.array([1.1, 3.3])

    assert exact_equivalence("amount+customer_type", "amount+customer_type")
    assert not exact_equivalence(
        "1.1000001*amount+customer_type",
        "1.1*amount+customer_type",
    )
    approximate = approximate_equivalence(
        "1.1000001*amount+customer_type",
        "1.1*amount+customer_type",
        ["amount", "customer_type"],
        X,
        y,
    )
    assert approximate["approximate_equivalent"]
    assert approximate["independent_numerical_mae"] < 1e-6


def test_independent_validation_rejects_bad_expression() -> None:
    X = np.array([[1.0, 0.0], [2.0, 1.0]])
    y = np.array([1.1, 3.3])
    result = approximate_equivalence(
        "amount*10",
        "1.1*amount+customer_type",
        ["amount", "customer_type"],
        X,
        y,
    )

    assert not result["approximate_equivalent"]
    assert result["independent_numerical_mae"] > 1.0


def test_complete_compound_condition_mask() -> None:
    engine = get_engine("delivery_charge")
    X = np.array(
        [
            [1.0, 20.0, 1.0, 0.0],
            [3.0, 20.0, 1.0, 0.0],
            [1.0, 60.0, 1.0, 0.0],
            [1.0, 20.0, 0.0, 0.0],
        ]
    )

    mask = condition_mask(
        "weight <= 2 and distance <= 50 and is_member = 1",
        engine.feature_names,
        X,
    )

    np.testing.assert_array_equal(mask, [True, False, False, False])


def test_ground_truth_branch_masks_use_complete_regions() -> None:
    engine = get_engine("ecommerce_discounts")
    X = np.array(
        [
            [120.0, 1.0, 1.0, 0.0],
            [120.0, 5.0, 0.0, 0.0],
            [20.0, 1.0, 0.0, 0.0],
        ]
    )

    masks = ground_truth_branch_masks(engine, X)

    np.testing.assert_array_equal(masks[0], [True, False, False])
    np.testing.assert_array_equal(masks[1], [False, True, False])
    np.testing.assert_array_equal(masks[2], [False, False, True])


def test_reproducible_fixed_seed_split() -> None:
    engine = get_engine("simple_two_branch")
    first_X, first_y = generate_observations(engine, 200, seed=42)
    second_X, second_y = generate_observations(engine, 200, seed=42)

    np.testing.assert_array_equal(first_X, second_X)
    np.testing.assert_array_equal(first_y, second_y)


@pytest.mark.integration
def test_real_pysr_integration() -> None:
    record = evaluate_standard_pysr(
        get_engine("simple_two_branch"),
        seed=42,
        observation_budget=200,
        iterations=4,
        timeout_seconds=30,
    )

    assert record["status"] == "completed"
    assert record["discovered_expression"]
    assert record["training_seconds"] > 0
