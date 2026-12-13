import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "datasets" / "feynman_I_6_2a.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42


def build_model(name: str, iterations: int):
    from pysr import PySRRegressor

    output_directory = MODELS_DIR / name
    output_directory.mkdir(parents=True, exist_ok=True)
    return PySRRegressor(
        niterations=iterations,
        binary_operators=["+", "-", "*", "/"],
        maxsize=20,
        parallelism="serial",
        random_state=RANDOM_STATE,
        deterministic=True,
        verbosity=0,
        output_directory=str(output_directory),
    )


def save_results(name: str, model, X_test, y_test, feature_names: list[str], elapsed: float):
    predictions = np.asarray(model.predict(X_test)).reshape(-1)
    actual = np.asarray(y_test).reshape(-1)
    expression = str(model.sympy())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"actual": actual, "predicted": predictions}).to_csv(
        RESULTS_DIR / f"{name}_predictions.csv", index=False
    )
    metrics = {
        "experiment": name,
        "equation": expression,
        "feature_names": feature_names,
        "test_samples": int(actual.size),
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": float(r2_score(actual, predictions)),
        "training_seconds": elapsed,
    }
    (RESULTS_DIR / f"{name}_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lower = float(min(actual.min(), predictions.min()))
    upper = float(max(actual.max(), predictions.max()))
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual, predictions, alpha=0.65, s=18)
    axis.plot([lower, upper], [lower, upper], color="black", linestyle="--")
    axis.set(xlabel="Actual", ylabel="Predicted", title=f"{name}: actual vs predicted")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / f"{name}_actual_vs_predicted.png", dpi=150)
    plt.close(figure)

    print(f"\n{name}")
    print(f"Discovered expression: {expression}")
    print("Actual versus predicted (first 10 test rows):")
    print(
        pd.DataFrame({"actual": actual, "predicted": predictions})
        .head(10)
        .to_string(index=False)
    )
    print(f"MAE: {metrics['mae']:.8g}")
    print(f"RMSE: {metrics['rmse']:.8g}")
    print(f"R²: {metrics['r2']:.8g}")
    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Saved metrics and predictions in {RESULTS_DIR}")


def run_synthetic() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.uniform(1.0, 10.0, size=(500, 2))
    y = 3 * X[:, 0] ** 2 + 5 * X[:, 1] + 10
    feature_names = ["x1", "x2"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = build_model("synthetic", iterations=40)
    started = time.perf_counter()
    model.fit(X_train, y_train, variable_names=feature_names)
    elapsed = time.perf_counter() - started
    save_results("synthetic", model, X_test, y_test, feature_names, elapsed)


def run_feynman() -> None:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"{DATASET_PATH} is missing. Run `python download_dataset.py` first."
        )

    dataset = pd.read_csv(DATASET_PATH)
    if "target" not in dataset.columns:
        raise ValueError(f"Expected a 'target' column in {DATASET_PATH}.")
    if dataset.isna().any().any():
        raise ValueError(f"Dataset contains missing values: {DATASET_PATH}")
    feature_names = [column for column in dataset.columns if column != "target"]
    if not feature_names or not all(
        pd.api.types.is_numeric_dtype(dataset[column])
        for column in [*feature_names, "target"]
    ):
        raise ValueError("The Feynman dataset must have numeric features and target.")

    sample = dataset.sample(n=min(1000, len(dataset)), random_state=RANDOM_STATE)
    X = sample[feature_names].to_numpy(dtype=float)
    y = sample["target"].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = build_model("feynman_I_6_2a", iterations=25)
    started = time.perf_counter()
    model.fit(X_train, y_train, variable_names=feature_names)
    elapsed = time.perf_counter() - started
    save_results("feynman_I_6_2a", model, X_test, y_test, feature_names, elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LogicLens symbolic regression experiments.")
    parser.add_argument(
        "--experiment",
        choices=["synthetic", "feynman", "all"],
        default="all",
        help="Experiment to run (default: both in sequence).",
    )
    experiment = parser.parse_args().experiment
    if experiment in ("synthetic", "all"):
        run_synthetic()
    if experiment in ("feynman", "all"):
        run_feynman()


if __name__ == "__main__":
    main()