import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase1_benchmark import (
    compute_metrics,
    evaluate_model,
    load_local_dataset,
    verify_expression,
)


def test_dataset_loading_records_target_and_features(tmp_path: Path) -> None:
    path = tmp_path / "dataset.csv"
    pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "target": [2.0, 4.0, 6.0],
        }
    ).to_csv(path, index=False)

    dataset = load_local_dataset(path)

    assert list(dataset.columns) == ["x", "target"]
    assert dataset["target"].tolist() == [2.0, 4.0, 6.0]


def test_metrics_are_computed_from_identical_arrays() -> None:
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, 2.0, 4.0])

    metrics = compute_metrics(actual, predicted)

    assert metrics["mae"] == 1 / 3
    assert np.isclose(metrics["rmse"], np.sqrt(1 / 3))
    assert np.isclose(metrics["r2"], 0.5)


def test_sympy_and_numerical_verification() -> None:
    X_test = np.array([[1.0], [2.0], [3.0]])

    verification = verify_expression(
        "x**2",
        "x*x",
        ["x"],
        X_test,
    )

    assert verification["symbolic_equivalent"]
    assert verification["numerical_equivalent"]
    assert verification["numerical_mae"] == 0.0


def test_experiment_reproducibility_for_fixed_seed(tmp_path: Path) -> None:
    dataset = pd.DataFrame(
        {
            "x": np.linspace(0.0, 10.0, 100),
            "target": np.linspace(0.0, 10.0, 100) * 2.0 + 1.0,
        }
    )
    dataset_path = tmp_path / "dataset.csv"
    dataset.to_csv(dataset_path, index=False)
    local_dataset = load_local_dataset(dataset_path)

    first = evaluate_model(
        "linear_regression",
        "feynman_I_12_1",
        seed=7,
        observation_budget=80,
        dataset=local_dataset,
    )
    second = evaluate_model(
        "linear_regression",
        "feynman_I_12_1",
        seed=7,
        observation_budget=80,
        dataset=local_dataset,
    )

    assert first["mae"] == second["mae"]
    assert first["rmse"] == second["rmse"]
    assert first["r2"] == second["r2"]


def test_result_json_is_serializable() -> None:
    record = {
        "dataset": "test",
        "model": "linear_regression",
        "seed": 42,
        "status": "completed",
        "mae": 0.1,
    }

    assert json.loads(json.dumps(record)) == record
