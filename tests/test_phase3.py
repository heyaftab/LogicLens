import numpy as np

from business_engines import generate_observations, get_engine
from phase3_active_learning import (
    ActiveLearningConfig,
    ActiveLearningEngine,
    BlackBoxEngine,
    committee_uncertainty,
    deterministic_initial_indices,
    normalized_distance,
)
from phase3_benchmark import metrics, prepare_data


class FixedCommittee:
    def __init__(self, values) -> None:
        self.values = np.asarray(values, dtype=float)

    def predict(self, X) -> np.ndarray:
        return np.repeat(self.values[:, None], X.shape[0], axis=1).mean(axis=0)


def test_no_duplicate_acquisition_and_budget_violation() -> None:
    engine = get_engine("simple_two_branch")
    X, _ = generate_observations(engine, 100, seed=42)
    black_box = BlackBoxEngine(engine.truth_function, engine.feature_names)
    initial = deterministic_initial_indices(100, 30, seed=42)
    learner = ActiveLearningEngine(
        X,
        black_box,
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
        X[:10],
    )
    learner.initialize()
    learner.acquire_round(batch_size=10)

    assert len(learner.labeled_indices) == 40
    assert len(set(learner.labeled_indices)) == 40
    assert learner.query_count() == 50


def test_identical_initial_samples_and_reproducible_selection() -> None:
    engine = get_engine("simple_two_branch")
    X, _ = generate_observations(engine, 100, seed=42)
    initial = deterministic_initial_indices(100, 30, seed=42)
    first = ActiveLearningEngine(
        X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(max_budget=50),
        "random",
        initial,
        X[:10],
    )
    second = ActiveLearningEngine(
        X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(max_budget=50),
        "random",
        initial,
        X[:10],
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
        first.labeled_indices,
        second.labeled_indices,
    )
    np.testing.assert_array_equal(
        first.acquisition_history[0]["selected_indices"],
        second.acquisition_history[0]["selected_indices"],
    )


def test_uncertainty_calculation() -> None:
    committee = [
        FixedCommittee([1.0, 1.0]),
        FixedCommittee([2.0, 2.0]),
        FixedCommittee([3.0, 3.0]),
    ]
    uncertainty = committee_uncertainty(
        committee,
        np.ones((2, 1)),
    )

    np.testing.assert_allclose(uncertainty, [np.sqrt(2 / 3)] * 2)


def test_diversity_distance() -> None:
    X = np.array([[0.0], [10.0], [20.0]])
    labeled = np.array([[0.0], [20.0]])

    distance = normalized_distance(X, labeled)

    np.testing.assert_allclose(distance, [0.0, np.sqrt(1.5), 0.0])


def test_acquisition_history_and_query_accounting() -> None:
    engine = get_engine("simple_two_branch")
    X, _ = generate_observations(engine, 100, seed=42)
    initial = deterministic_initial_indices(100, 30, seed=42)
    learner = ActiveLearningEngine(
        X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(
            initial_samples=30,
            batch_size=10,
            max_budget=50,
            validation_samples=10,
        ),
        "query_by_committee",
        initial,
        X[:10],
    )
    learner.initialize()
    history = learner.acquire_round(batch_size=10)

    assert history["round"] == 1
    assert history["acquired_observations"] == 10
    assert history["labelled_observations"] == 40
    assert history["validation_queries"] == 10
    assert history["total_queries"] == 50


def test_validation_and_test_are_not_in_candidate_pool() -> None:
    engine = get_engine("simple_two_branch")
    X, _ = generate_observations(engine, 100, seed=42)
    candidate_X = X[10:]
    initial = deterministic_initial_indices(90, 30, seed=42)
    learner = ActiveLearningEngine(
        candidate_X,
        BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names,
        ActiveLearningConfig(max_budget=50),
        "random",
        initial,
        X[:10],
    )
    learner.initialize()

    assert initial.min() >= 0
    assert initial.max() < 90
    assert learner.validation_query_count == 10


def test_no_ground_truth_leakage_in_active_learning_module() -> None:
    source = open("phase3_active_learning.py", encoding="utf-8").read()

    assert "truth_branch" not in source
    assert "ground_truth" not in source
    assert "amount <= 100" not in source


def test_candidate_validation_and_test_sets_are_separate() -> None:
    engine = get_engine("simple_two_branch")
    candidate, validation, test = prepare_data(
        engine,
        seed=42,
        candidate_count=100,
        validation_count=10,
        test_count=10,
    )

    def has_overlap(left, right):
        return np.any(
            np.all(left[:, None, :] == right[None, :, :], axis=2)
        )

    assert not has_overlap(candidate, validation)
    assert not has_overlap(candidate, test)
    assert not has_overlap(validation, test)


def test_metric_computation() -> None:
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, 2.0, 4.0])

    result = metrics(actual, predicted)

    assert np.isclose(result["mae"], 1 / 3)
    assert np.isclose(result["normalized_mae"], (1 / 3) / 2)
    assert np.isclose(result["rmse"], np.sqrt(1 / 3))
    assert np.isclose(result["normalized_rmse"], np.sqrt(1 / 3) / 2)
    assert np.isclose(result["r2"], 0.5)
