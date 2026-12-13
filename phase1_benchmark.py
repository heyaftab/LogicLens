import argparse
import json
import platform
import re
import time
from urllib.request import urlopen
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results" / "phase1"
MODELS_DIR = ROOT / "models" / "phase1"
REPORTS_DIR = ROOT / "reports"
PMLB_URL = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets"

DATASET_CATALOG = [
    {
        "name": "feynman_I_6_2a",
        "equation": "exp(-theta**2/2)/sqrt(2*pi)",
        "complexity": "low",
    },
    {
        "name": "feynman_I_6_2",
        "equation": "exp(-(theta/sigma)**2/2)/(sqrt(2*pi)*sigma)",
        "complexity": "low",
    },
    {
        "name": "feynman_I_6_2b",
        "equation": "exp(-((theta-theta1)/sigma)**2/2)/(sqrt(2*pi)*sigma)",
        "complexity": "medium",
    },
    {
        "name": "feynman_I_12_1",
        "equation": "mu*Nn",
        "complexity": "low",
    },
    {
        "name": "feynman_I_12_2",
        "equation": "q1*q2*r/(4*pi*epsilon*r**3)",
        "complexity": "medium",
    },
    {
        "name": "feynman_I_12_5",
        "equation": "q2*Ef",
        "complexity": "low",
    },
    {
        "name": "feynman_I_12_11",
        "equation": "q*(Ef+B*v*sin(theta))",
        "complexity": "medium",
    },
    {
        "name": "feynman_I_13_4",
        "equation": "1/2*m*(v**2+u**2+w**2)",
        "complexity": "medium",
    },
    {
        "name": "feynman_I_15_3x",
        "equation": "(x-u*t)/sqrt(1-u**2/c**2)",
        "complexity": "high",
    },
    {
        "name": "feynman_I_18_4",
        "equation": "(m1*r1+m2*r2)/(m1+m2)",
        "complexity": "medium",
    },
    {
        "name": "feynman_I_24_6",
        "equation": "1/2*m*(omega**2+omega_0**2)*1/2*x**2",
        "complexity": "high",
    },
    {
        "name": "feynman_I_25_13",
        "equation": "q/C",
        "complexity": "low",
    },
]

MODEL_NAMES = [
    "linear_regression",
    "polynomial_regression",
    "decision_tree",
    "random_forest",
    "pysr",
]


def package_versions() -> dict[str, str]:
    import numpy
    import pandas
    import sklearn
    import sympy
    import pmlb
    import pysr

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "sympy": sympy.__version__,
        "pmlb": pmlb.__version__,
        "pysr": pysr.__version__,
    }


def official_metadata_formula(name: str) -> str:
    url = (
        "https://raw.githubusercontent.com/EpistasisLab/pmlb/master/"
        f"datasets/{name}/metadata.yaml"
    )
    with urlopen(url, timeout=30) as response:
        metadata = response.read().decode("utf-8")
    matches = re.findall(r"(?m)^    [A-Za-z_]\w*\s*= (.+)$", metadata)
    if not matches:
        raise ValueError(f"No formula found in official metadata for {name}.")
    return matches[0].strip()


def verify_catalog_ground_truth(name: str, dataset: pd.DataFrame) -> dict:
    entry = next(item for item in DATASET_CATALOG if item["name"] == name)
    official_formula = official_metadata_formula(name)
    catalog_formula = entry["equation"]
    feature_names = [column for column in dataset.columns if column != "target"]
    locals_map = {"arcsin": sp.asin}
    official_expression = sp.sympify(official_formula, locals=locals_map)
    catalog_expression = sp.sympify(catalog_formula, locals=locals_map)
    formula_matches = sp.simplify(official_expression - catalog_expression) == 0

    sample = dataset.sample(n=min(1000, len(dataset)), random_state=42)
    X = sample[feature_names].to_numpy(dtype=float)
    y = sample["target"].to_numpy(dtype=float)
    truth_fn = sp.lambdify(feature_names, official_expression, "numpy")
    truth = np.asarray(truth_fn(*X.T), dtype=float).reshape(-1)
    absolute_errors = np.abs(truth - y)
    return {
        "official_formula": official_formula,
        "catalog_formula": catalog_formula,
        "formula_matches_official": bool(formula_matches),
        "target_numerical_mae": float(np.mean(absolute_errors)),
        "target_numerical_max_abs_error": float(np.max(absolute_errors)),
        "target_matches_official_formula": bool(
            np.max(absolute_errors) <= 1e-7
        ),
    }


def julia_version() -> str:
    try:
        from juliacall import Main

        return str(Main.VERSION)
    except (ImportError, AttributeError, RuntimeError):
        return "unavailable"


def configure_pmlb() -> None:
    from pmlb import pmlb as pmlb_api

    pmlb_api.GITHUB_URL = PMLB_URL
    for entry in DATASET_CATALOG:
        if entry["name"] not in pmlb_api.dataset_names:
            pmlb_api.dataset_names.append(entry["name"])


def load_dataset(name: str, local_cache_dir: Path | None = None) -> pd.DataFrame:
    configure_pmlb()
    from pmlb import fetch_data

    cache_dir = local_cache_dir or DATASETS_DIR / ".pmlb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = fetch_data(name, local_cache_dir=str(cache_dir), dropna=False)
    if "target" not in dataset.columns:
        raise ValueError(f"PMLB dataset {name!r} has no target column.")
    if not all(pd.api.types.is_numeric_dtype(dataset[column]) for column in dataset.columns):
        raise ValueError(f"PMLB dataset {name!r} contains non-numeric columns.")
    return dataset


def load_local_dataset(path: Path) -> pd.DataFrame:
    dataset = pd.read_csv(path)
    if "target" not in dataset.columns:
        raise ValueError(f"Dataset {path} has no target column.")
    return dataset


def dataset_metadata(name: str, dataset: pd.DataFrame) -> dict:
    feature_names = [column for column in dataset.columns if column != "target"]
    entry = next(item for item in DATASET_CATALOG if item["name"] == name)
    return {
        "dataset": name,
        "provenance": f"{PMLB_URL}/{name}/{name}.tsv.gz",
        "source": "PMLB/SRBench official Feynman dataset",
        "rows": int(dataset.shape[0]),
        "columns": int(dataset.shape[1]),
        "features": feature_names,
        "feature_count": len(feature_names),
        "target": "target",
        "missing_values": int(dataset.isna().sum().sum()),
        "dtypes": {column: str(dtype) for column, dtype in dataset.dtypes.items()},
        "ground_truth_equation": entry["equation"],
        "complexity_category": entry["complexity"],
    }


def make_split(
    dataset: pd.DataFrame,
    seed: int,
    observation_budget: int,
    test_size: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    feature_names = [column for column in dataset.columns if column != "target"]
    sample_count = min(observation_budget, len(dataset))
    sample = dataset.sample(n=sample_count, random_state=seed)
    X = sample[feature_names].to_numpy(dtype=float)
    y = sample["target"].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
    )
    return X_train, X_test, y_train, y_test, feature_names


def build_model(
    name: str,
    seed: int,
    output_directory: Path,
    pysr_iterations: int = 8,
):
    if name == "linear_regression":
        return LinearRegression()
    if name == "polynomial_regression":
        return make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression(),
        )
    if name == "decision_tree":
        return DecisionTreeRegressor(max_depth=8, random_state=seed)
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            n_jobs=1,
            random_state=seed,
        )
    if name == "pysr":
        from pysr import PySRRegressor

        output_directory.mkdir(parents=True, exist_ok=True)
        return PySRRegressor(
            niterations=pysr_iterations,
            populations=6,
            ncycles_per_iteration=100,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sin", "exp", "sqrt"],
            maxsize=25,
            maxdepth=8,
            timeout_in_seconds=45,
            parallelism="serial",
            random_state=seed,
            deterministic=True,
            verbosity=0,
            output_directory=str(output_directory),
        )
    raise ValueError(f"Unknown model: {name}")


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted arrays have different shapes.")
    target_range = float(np.ptp(actual))
    normalized_mae = (
        float(mean_absolute_error(actual, predicted) / target_range)
        if target_range > 0
        else None
    )
    normalized_rmse = (
        float(np.sqrt(mean_squared_error(actual, predicted)) / target_range)
        if target_range > 0
        else None
    )
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "normalized_mae": normalized_mae,
        "normalized_rmse": normalized_rmse,
    }


def expression_complexity(expression: str) -> int | None:
    if not expression:
        return None
    try:
        parsed = sp.sympify(expression, locals={"arcsin": sp.asin})
    except (sp.SympifyError, TypeError, ValueError):
        return None
    return int(sp.count_ops(parsed))


def verify_expression(
    expression: str,
    truth_expression: str,
    feature_names: list[str],
    X_test: np.ndarray,
) -> dict:
    result = {
        "symbolic_equivalent": False,
        "numerical_equivalent": False,
        "numerical_mae": None,
        "numerical_max_abs_error": None,
        "verification_error": None,
    }
    if not expression:
        result["verification_error"] = "No discovered expression."
        return result
    try:
        discovered = sp.sympify(expression, locals={"arcsin": sp.asin})
        truth = sp.sympify(truth_expression, locals={"arcsin": sp.asin})
        result["symbolic_equivalent"] = sp.simplify(discovered - truth) == 0

        discovered_fn = sp.lambdify(feature_names, discovered, "numpy")
        truth_fn = sp.lambdify(feature_names, truth, "numpy")
        discovered_values = np.asarray(discovered_fn(*X_test.T), dtype=float).reshape(-1)
        truth_values = np.asarray(truth_fn(*X_test.T), dtype=float).reshape(-1)
        absolute_errors = np.abs(discovered_values - truth_values)
        result["numerical_mae"] = float(np.mean(absolute_errors))
        result["numerical_max_abs_error"] = float(np.max(absolute_errors))
        result["numerical_equivalent"] = bool(
            result["numerical_max_abs_error"] <= 1e-7
        )
    except (
        sp.SympifyError,
        TypeError,
        ValueError,
        NameError,
        AttributeError,
        IndexError,
        FloatingPointError,
        OverflowError,
    ) as error:
        result["verification_error"] = f"{type(error).__name__}: {error}"
    return result


def evaluate_model(
    model_name: str,
    dataset_name: str,
    seed: int,
    observation_budget: int,
    dataset: pd.DataFrame,
    pysr_iterations: int = 8,
) -> dict:
    X_train, X_test, y_train, y_test, feature_names = make_split(
        dataset, seed, observation_budget
    )
    output_directory = MODELS_DIR / dataset_name / f"seed_{seed}" / model_name
    model = build_model(
        model_name,
        seed,
        output_directory,
        pysr_iterations=pysr_iterations,
    )
    started = time.perf_counter()
    if model_name == "pysr":
        model.fit(X_train, y_train, variable_names=feature_names)
    else:
        model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - started
    predicted = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
    metrics = compute_metrics(y_test, predicted)

    expression = ""
    if model_name == "pysr":
        expression = str(model.sympy())

    catalog_entry = next(
        item for item in DATASET_CATALOG if item["name"] == dataset_name
    )
    if model_name == "pysr":
        verification = verify_expression(
            expression,
            catalog_entry["equation"],
            feature_names,
            X_test,
        )
    else:
        verification = {
            "symbolic_equivalent": None,
            "numerical_equivalent": None,
            "numerical_mae": None,
            "numerical_max_abs_error": None,
            "verification_error": "Not applicable to non-symbolic model.",
        }
    return {
        "dataset": dataset_name,
        "model": model_name,
        "seed": seed,
        "status": "completed",
        "observation_budget": observation_budget,
        "train_samples": int(y_train.size),
        "test_samples": int(y_test.size),
        "training_seconds": training_seconds,
        "pysr_iterations": pysr_iterations if model_name == "pysr" else None,
        "expression": expression,
        "expression_complexity": expression_complexity(expression),
        "ground_truth_equation": catalog_entry["equation"],
        **metrics,
        **verification,
    }


def run_experiment(
    dataset_names: list[str],
    seeds: list[int],
    observation_budget: int,
    model_names: list[str],
    pysr_iterations: int = 8,
) -> list[dict]:
    records = []
    for dataset_name in dataset_names:
        dataset = load_dataset(dataset_name)
        for seed in seeds:
            for model_name in model_names:
                try:
                    record = evaluate_model(
                        model_name,
                        dataset_name,
                        seed,
                        observation_budget,
                        dataset,
                        pysr_iterations=pysr_iterations,
                    )
                except (
                    RuntimeError,
                    ValueError,
                    OSError,
                    ImportError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    IndexError,
                    FloatingPointError,
                    OverflowError,
                ) as error:
                    record = {
                        "dataset": dataset_name,
                        "model": model_name,
                        "seed": seed,
                        "status": "failed",
                        "observation_budget": observation_budget,
                        "error": f"{type(error).__name__}: {error}",
                    }
                records.append(record)
    return records


def write_outputs(
    records: list[dict],
    dataset_names: list[str],
    config: dict,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    results.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)
    (RESULTS_DIR / "experiment_results.json").write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )

    metadata = []
    for name in dataset_names:
        dataset = load_dataset(name)
        item = dataset_metadata(name, dataset)
        item.update(verify_catalog_ground_truth(name, dataset))
        metadata.append(item)
    pd.DataFrame(metadata).to_csv(RESULTS_DIR / "dataset_catalog.csv", index=False)
    (RESULTS_DIR / "dataset_catalog.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    completed = results[results["status"] == "completed"].copy()
    if not completed.empty:
        summary = (
            completed.groupby(["dataset", "model"], as_index=False)
            .agg(
                runs=("seed", "count"),
                mae=("mae", "mean"),
                rmse=("rmse", "mean"),
                r2=("r2", "mean"),
                training_seconds=("training_seconds", "mean"),
                expression_complexity=("expression_complexity", "mean"),
                symbolic_equivalent=("symbolic_equivalent", "mean"),
                numerical_equivalent=("numerical_equivalent", "mean"),
            )
            .sort_values(["dataset", "model"])
        )
        summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
        (RESULTS_DIR / "summary.json").write_text(
            json.dumps(summary.to_dict(orient="records"), indent=2) + "\n",
            encoding="utf-8",
        )
        generate_graphs(completed)
    generate_report(records, metadata, config)


def generate_graphs(completed: pd.DataFrame) -> None:
    for metric, title in [
        ("mae", "Mean absolute error"),
        ("rmse", "Root mean squared error"),
        ("r2", "R-squared"),
        ("training_seconds", "Training time"),
    ]:
        pivot = completed.pivot_table(
            index="dataset",
            columns="model",
            values=metric,
            aggfunc="mean",
        )
        figure, axis = plt.subplots(figsize=(13, 7))
        pivot.plot(kind="bar", ax=axis)
        axis.set_title(title)
        axis.set_xlabel("Dataset")
        axis.set_ylabel(metric)
        axis.tick_params(axis="x", rotation=45)
        axis.legend(title="Model", loc="best")
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / f"{metric}_by_dataset.png", dpi=150)
        plt.close(figure)


def generate_report(
    records: list[dict],
    metadata: list[dict],
    config: dict,
) -> None:
    results = pd.DataFrame(records)
    completed = results[results["status"] == "completed"]
    failed = results[results["status"] == "failed"]
    lines = [
        "# LogicLens Phase 1 Benchmark Report",
        "",
        "## Scope",
        "",
        f"- {len(metadata)} official PMLB/SRBench Feynman datasets",
        f"- {len(config['models'])} model families: {', '.join(config['models'])}",
        f"- Identical seeded train/test splits and {config['observation_budget']}-row "
        "observation budgets",
        f"- Random seeds: {', '.join(str(seed) for seed in config['seeds'])}",
        "",
        "## Actual results",
        "",
    ]
    if completed.empty:
        lines.append("No experiments completed.")
    else:
        summary = (
            completed.groupby("model", as_index=False)
            .agg(
                completed_runs=("seed", "count"),
                mean_mae=("mae", "mean"),
                mean_rmse=("rmse", "mean"),
                mean_r2=("r2", "mean"),
                mean_training_seconds=("training_seconds", "mean"),
            )
            .sort_values("model")
        )
        lines.append("| Model | Runs | Mean MAE | Mean RMSE | Mean R² | Mean fit time (s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for row in summary.itertuples(index=False):
            lines.append(
                f"| {row.model} | {row.completed_runs} | {row.mean_mae:.6g} | "
                f"{row.mean_rmse:.6g} | {row.mean_r2:.6g} | "
                f"{row.mean_training_seconds:.3f} |"
            )
        lines.extend(
            [
                "",
                "Detailed per-dataset, per-seed metrics and SymPy/numerical equivalence "
                "checks are in `results/phase1/experiment_results.csv`.",
                "",
            ]
        )
        pysr = completed[completed["model"] == "pysr"]
        exact = (
            pysr.groupby("dataset", as_index=False)
            .agg(
                seeds=("seed", "count"),
                symbolic_equivalent=("symbolic_equivalent", "sum"),
                numerical_equivalent=("numerical_equivalent", "sum"),
            )
            .query("symbolic_equivalent == seeds")
        )
        lines.extend(["## Exact equation recovery", ""])
        if exact.empty:
            lines.append("No dataset recovered the exact equation in every seed.")
        else:
            lines.append(
                "PySR recovered the exact ground-truth equation in every seed for:"
            )
            lines.append("")
            lines.extend(f"- `{dataset}`" for dataset in exact["dataset"])
            lines.append("")

    lines.extend(["## Failed experiments", ""])
    if failed.empty:
        lines.append("None.")
    else:
        lines.append("| Dataset | Model | Seed | Error |")
        lines.append("| --- | --- | ---: | --- |")
        for row in failed.itertuples(index=False):
            lines.append(
                f"| {row.dataset} | {row.model} | {row.seed} | {row.error} |"
            )

    test_results_path = RESULTS_DIR / "test_results.txt"
    lines.extend(["", "## Automated tests", ""])
    if test_results_path.is_file():
        test_output = test_results_path.read_text(encoding="utf-8").strip()
        lines.append("```text")
        lines.append(test_output.splitlines()[-1])
        lines.append("```")
    else:
        lines.append("Test results were not saved.")

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Run `python phase1_benchmark.py --dataset all --seeds "
            f"{' '.join(str(seed) for seed in config['seeds'])} --budget "
            f"{config['observation_budget']} --models "
            f"{' '.join(config['models'])}`.",
            "- Data are fetched from the official PMLB repository; the local PMLB cache "
            "is ignored by Git.",
            "- PySR uses serial CPU execution, deterministic mode, and a fixed seed.",
            "- Model artifacts under `models/phase1/` are ignored and not committed.",
            "",
            "## Limitations",
            "",
            "- This is a CPU-compatible feasibility benchmark, not a full SRBench "
            "leaderboard.",
            "- The 1,000-row budget and short PySR search limits are intentional.",
            "- Numerical equivalence is checked against the catalog equation on the "
            "held-out test rows.",
            "",
        ]
    )
    (REPORTS_DIR / "phase1_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_reproducibility(
    seeds: list[int],
    observation_budget: int,
    model_names: list[str],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "seeds": seeds,
        "observation_budget": observation_budget,
        "test_size": 0.2,
        "models": model_names,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "package_versions": package_versions(),
        "julia_version": julia_version(),
    }
    (RESULTS_DIR / "reproducibility.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LogicLens Phase 1 reproducible benchmark."
    )
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument(
        "--budget-sweep",
        action="store_true",
        help="Run a small PySR iteration-budget sweep.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_names = (
        [entry["name"] for entry in DATASET_CATALOG]
        if args.dataset == "all"
        else [args.dataset]
    )
    model_names = (
        MODEL_NAMES if args.models == ["all"] else args.models
    )
    for model_name in model_names:
        if model_name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {model_name}")
    config = {
        "seeds": args.seeds,
        "observation_budget": args.budget,
        "models": model_names,
    }
    if args.budget_sweep:
        sweep_datasets = [
            "feynman_I_12_1",
            "feynman_I_6_2a",
            "feynman_I_15_3x",
        ]
        records = []
        for iterations in [4, 8, 12]:
            records.extend(
                run_experiment(
                    sweep_datasets,
                    args.seeds,
                    args.budget,
                    ["pysr"],
                    pysr_iterations=iterations,
                )
            )
        sweep = pd.DataFrame(records)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        sweep.to_csv(RESULTS_DIR / "pysr_budget_sweep.csv", index=False)
        (RESULTS_DIR / "pysr_budget_sweep.json").write_text(
            json.dumps(records, indent=2) + "\n",
            encoding="utf-8",
        )
        return

    records = run_experiment(
        dataset_names,
        args.seeds,
        args.budget,
        model_names,
    )
    write_outputs(records, dataset_names, config)
    write_reproducibility(args.seeds, args.budget, model_names)


if __name__ == "__main__":
    main()
