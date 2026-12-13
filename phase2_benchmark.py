import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from business_engines import ENGINES, generate_observations, get_engine
from phase1_benchmark import (
    compute_metrics,
    julia_version,
    package_versions,
)
from phase2_models import (
    DecisionTreePartitionSR,
    ResidualAwareHybrid,
    build_pysr,
    expression_complexity,
    extract_forest_rules,
    extract_tree_rules,
    fit_symbolic,
    predict_symbolic,
    symbolic_expression,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "phase2"
MODELS_DIR = ROOT / "models" / "phase2"
REPORTS_DIR = ROOT / "reports"

MODEL_NAMES = [
    "standard_decision_tree",
    "random_forest",
    "standard_pysr",
    "decision_tree_partition_sr",
    "residual_aware_hybrid",
]


def make_split(
    engine,
    seed: int,
    observation_budget: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = generate_observations(engine, observation_budget, seed)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=seed,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=seed,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model(
    model_name: str,
    seed: int,
    output_directory: Path,
    model_factory=None,
):
    if model_name == "standard_decision_tree":
        return DecisionTreeRegressor(
            max_depth=4,
            min_samples_leaf=20,
            random_state=seed,
        )
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=1,
            random_state=seed,
        )
    if model_name == "standard_pysr":
        return build_pysr(output_directory, seed)
    if model_name == "decision_tree_partition_sr":
        return DecisionTreePartitionSR(
            model_factory=model_factory,
            seed=seed,
            max_depth=2,
        )
    if model_name == "residual_aware_hybrid":
        return ResidualAwareHybrid(
            model_factory=model_factory,
            seed=seed,
            max_depth=2,
        )
    raise ValueError(f"Unknown model: {model_name}")


def equation_recovery_fraction(
    discovered_expressions: list[str],
    truth_branch_expressions: list[str],
) -> float:
    if not truth_branch_expressions:
        return 0.0
    matched_truth = set()
    truth_expressions = []
    for expression in truth_branch_expressions:
        try:
            truth_expressions.append(
                sp.sympify(expression, locals={"arcsin": sp.asin})
            )
        except (sp.SympifyError, TypeError, ValueError):
            truth_expressions.append(None)

    for discovered in discovered_expressions:
        try:
            discovered_expression = sp.sympify(
                discovered,
                locals={"arcsin": sp.asin},
            )
        except (sp.SympifyError, TypeError, ValueError):
            continue
        for index, truth_expression in enumerate(truth_expressions):
            if truth_expression is None or index in matched_truth:
                continue
            if sp.simplify(discovered_expression - truth_expression) == 0:
                matched_truth.add(index)
                break
    return float(len(matched_truth) / len(truth_branch_expressions))


def threshold_recovery(
    discovered_rules: list[dict],
    truth_thresholds: list[dict],
    engine,
) -> dict:
    matched = 0
    matched_truth = set()
    for truth_index, truth in enumerate(truth_thresholds):
        feature = truth["feature"]
        value = float(truth["value"])
        low, high, _ = engine.domains[feature]
        tolerance = max(0.01 * (high - low), 0.01 * abs(value), 1e-6)
        for rule in discovered_rules:
            if rule["feature"] != feature:
                continue
            if abs(float(rule["threshold"]) - value) <= tolerance:
                matched += 1
                matched_truth.add(truth_index)
                break
    return {
        "threshold_recovery_fraction": float(
            matched / len(truth_thresholds)
        )
        if truth_thresholds
        else 0.0,
        "thresholds_matched": len(matched_truth),
        "truth_threshold_count": len(truth_thresholds),
        "discovered_threshold_count": len(discovered_rules),
    }


def evaluate_model(
    model_name: str,
    engine,
    seed: int,
    observation_budget: int,
) -> dict:
    X_train, X_val, X_test, y_train, y_val, y_test = make_split(
        engine,
        seed,
        observation_budget,
    )
    feature_names = engine.feature_names
    output_directory = (
        MODELS_DIR / engine.name / f"seed_{seed}" / model_name
    )
    counter = itertools.count()

    def model_factory():
        return build_pysr(
            output_directory / f"symbolic_{next(counter)}",
            seed,
        )

    model = build_model(
        model_name,
        seed,
        output_directory,
        model_factory=model_factory,
    )
    started = time.perf_counter()
    if model_name in ("standard_decision_tree", "random_forest"):
        model.fit(X_train, y_train)
    elif model_name == "standard_pysr":
        fit_symbolic(model, X_train, y_train, feature_names)
    else:
        model.fit(
            X_train,
            y_train,
            feature_names,
            X_val,
            y_val,
        )
    training_seconds = time.perf_counter() - started
    predictions = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
    metrics = compute_metrics(y_test, predictions)

    discovered_expressions = []
    discovered_rules = []
    rule_complexity = 0
    expression_complexity_value = 0
    if model_name == "standard_pysr":
        expression = symbolic_expression(model)
        discovered_expressions = [expression]
        expression_complexity_value = expression_complexity(expression)
        rule_complexity = expression_complexity_value
    elif model_name == "standard_decision_tree":
        discovered_rules = extract_tree_rules(model, feature_names)
        rule_complexity = int(model.tree_.node_count)
    elif model_name == "random_forest":
        discovered_rules = extract_forest_rules(model, feature_names)
        rule_complexity = sum(
            int(estimator.tree_.node_count)
            for estimator in model.estimators_
        )
    else:
        discovered_expressions = model.discovered_expressions
        discovered_rules = model.discovered_rules
        rule_complexity = model.rule_complexity
        expression_complexity_value = sum(
            expression_complexity(expression)
            for expression in discovered_expressions
        )

    recovery = equation_recovery_fraction(
        discovered_expressions,
        engine.truth_branch_expressions,
    )
    threshold = threshold_recovery(
        discovered_rules,
        engine.truth_thresholds,
        engine,
    )
    return {
        "engine": engine.name,
        "category": engine.category,
        "model": model_name,
        "seed": seed,
        "status": "completed",
        "observation_budget": observation_budget,
        "train_samples": int(y_train.size),
        "validation_samples": int(y_val.size),
        "test_samples": int(y_test.size),
        "training_seconds": training_seconds,
        "discovered_expressions": discovered_expressions,
        "discovered_rules": discovered_rules,
        "expression_complexity": expression_complexity_value,
        "rule_complexity": rule_complexity,
        "equation_recovery_fraction": recovery,
        "ground_truth_equation": engine.truth_expression,
        "ground_truth_branch_expressions": engine.truth_branch_expressions,
        "ground_truth_thresholds": engine.truth_thresholds,
        "ground_truth_rules": engine.truth_rules,
        **threshold,
        **metrics,
    }


def run_experiment(
    engine_names: list[str],
    seeds: list[int],
    observation_budget: int,
    model_names: list[str],
) -> list[dict]:
    records = []
    for engine_name in engine_names:
        engine = get_engine(engine_name)
        for seed in seeds:
            for model_name in model_names:
                try:
                    record = evaluate_model(
                        model_name,
                        engine,
                        seed,
                        observation_budget,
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
                        "engine": engine_name,
                        "model": model_name,
                        "seed": seed,
                        "status": "failed",
                        "observation_budget": observation_budget,
                        "error": f"{type(error).__name__}: {error}",
                    }
                records.append(record)
    return records


def engine_catalog() -> list[dict]:
    catalog = []
    for engine in ENGINES:
        catalog.append(
            {
                "engine": engine.name,
                "category": engine.category,
                "features": engine.feature_names,
                "domains": engine.domains,
                "ground_truth_equation": engine.truth_expression,
                "ground_truth_branch_expressions": (
                    engine.truth_branch_expressions
                ),
                "ground_truth_branch_conditions": (
                    engine.truth_branch_conditions
                ),
                "ground_truth_thresholds": engine.truth_thresholds,
                "ground_truth_rules": engine.truth_rules,
                "synthetic": True,
            }
        )
    return catalog


def write_outputs(
    records: list[dict],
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

    catalog = engine_catalog()
    pd.DataFrame(catalog).to_csv(
        RESULTS_DIR / "engine_catalog.csv",
        index=False,
    )
    (RESULTS_DIR / "engine_catalog.json").write_text(
        json.dumps(catalog, indent=2) + "\n",
        encoding="utf-8",
    )

    completed = results[results["status"] == "completed"].copy()
    if not completed.empty:
        summary = (
            completed.groupby(["engine", "model"], as_index=False)
            .agg(
                runs=("seed", "count"),
                mae=("mae", "mean"),
                normalized_mae=("normalized_mae", "mean"),
                rmse=("rmse", "mean"),
                normalized_rmse=("normalized_rmse", "mean"),
                r2=("r2", "mean"),
                training_seconds=("training_seconds", "mean"),
                equation_recovery_fraction=(
                    "equation_recovery_fraction",
                    "mean",
                ),
                threshold_recovery_fraction=(
                    "threshold_recovery_fraction",
                    "mean",
                ),
                rule_complexity=("rule_complexity", "mean"),
            )
            .sort_values(["engine", "model"])
        )
        summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
        (RESULTS_DIR / "summary.json").write_text(
            json.dumps(summary.to_dict(orient="records"), indent=2) + "\n",
            encoding="utf-8",
        )
        generate_graphs(completed)
    generate_report(records, config)


def generate_graphs(completed: pd.DataFrame) -> None:
    for metric, title in [
        ("mae", "Mean absolute error"),
        ("rmse", "Root mean squared error"),
        ("r2", "R-squared"),
        ("training_seconds", "Training time"),
        ("equation_recovery_fraction", "Equation recovery"),
        ("threshold_recovery_fraction", "Threshold recovery"),
    ]:
        pivot = completed.pivot_table(
            index="engine",
            columns="model",
            values=metric,
            aggfunc="mean",
        )
        figure, axis = plt.subplots(figsize=(13, 7))
        pivot.plot(kind="bar", ax=axis)
        axis.set_title(title)
        axis.set_xlabel("Engine")
        axis.set_ylabel(metric)
        axis.tick_params(axis="x", rotation=45)
        axis.legend(title="Model", loc="best")
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / f"{metric}_by_engine.png", dpi=150)
        plt.close(figure)


def generate_report(records: list[dict], config: dict) -> None:
    results = pd.DataFrame(records)
    completed = results[results["status"] == "completed"]
    failed = results[results["status"] == "failed"]
    lines = [
        "# LogicLens Phase 2 Research Report",
        "",
        "## Scope",
        "",
        "- Controlled synthetic business calculation engines",
        f"- {completed['engine'].nunique() if not completed.empty else 0} engines",
        f"- {len(config['models'])} model families",
        f"- {config['observation_budget']} observations per engine",
        f"- Random seeds: {', '.join(str(seed) for seed in config['seeds'])}",
        "- 60% train, 20% validation, 20% test partitions",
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
                runs=("seed", "count"),
                mean_mae=("mae", "mean"),
                mean_normalized_mae=("normalized_mae", "mean"),
                mean_rmse=("rmse", "mean"),
                mean_normalized_rmse=("normalized_rmse", "mean"),
                mean_r2=("r2", "mean"),
                mean_training_seconds=("training_seconds", "mean"),
                mean_equation_recovery=("equation_recovery_fraction", "mean"),
                mean_threshold_recovery=("threshold_recovery_fraction", "mean"),
                mean_rule_complexity=("rule_complexity", "mean"),
            )
            .sort_values("model")
        )
        lines.append(
            "| Model | Runs | MAE | Norm. MAE | RMSE | Norm. RMSE | R² | "
            "Eq. recovery | Threshold recovery | Rule complexity | Fit time (s) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | "
                     "---: | ---: | ---: | ---: |")
        for row in summary.itertuples(index=False):
            lines.append(
                f"| {row.model} | {row.runs} | {row.mean_mae:.6g} | "
                f"{row.mean_normalized_mae:.6g} | {row.mean_rmse:.6g} | "
                f"{row.mean_normalized_rmse:.6g} | {row.mean_r2:.6g} | "
                f"{row.mean_equation_recovery:.4f} | "
                f"{row.mean_threshold_recovery:.4f} | "
                f"{row.mean_rule_complexity:.2f} | "
                f"{row.mean_training_seconds:.3f} |"
            )
        lines.extend(
            [
                "",
                "Detailed discovered equations, rules, metrics, and failures are "
                "saved in `results/phase2/experiment_results.csv`.",
                "",
            ]
        )

    lines.extend(["## Failed experiments", ""])
    if failed.empty:
        lines.append("None.")
    else:
        lines.append("| Engine | Model | Seed | Error |")
        lines.append("| --- | --- | ---: | --- |")
        for row in failed.itertuples(index=False):
            lines.append(
                f"| {row.engine} | {row.model} | {row.seed} | {row.error} |"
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
            f"- Run `python phase2_benchmark.py --engine all --seeds "
            f"{' '.join(str(seed) for seed in config['seeds'])} --budget "
            f"{config['observation_budget']} --models "
            f"{' '.join(config['models'])}`.",
            "- Ground-truth formulas and conditions are held in "
            "`business_engines.py`; model training receives only observations.",
            "- The hybrid uses absolute global-PySR residuals to train a residual "
            "decision tree, then fits separate PySR models in its leaves.",
            "- Validation rows select between the global and partitioned prediction "
            "paths without being used for final test evaluation.",
            "- PySR runs serially on CPU with deterministic settings.",
            "",
            "## Limitations",
            "",
            "- This is controlled synthetic experimental data, not a real "
            "production business dataset.",
            "- Equation recovery is exact symbolic branch matching and may be "
            "conservative for approximate constants.",
            "- Threshold recovery uses a feature-scale tolerance.",
            "- The CPU-friendly search is intentionally short.",
            "",
        ]
    )
    (REPORTS_DIR / "phase2_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_reproducibility(config: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        **config,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "package_versions": package_versions(),
        "julia_version": julia_version(),
    }
    (RESULTS_DIR / "reproducibility.json").write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LogicLens Phase 2 business-logic benchmark."
    )
    parser.add_argument("--engine", default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--models", nargs="+", default=["all"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine_names = (
        [engine.name for engine in ENGINES]
        if args.engine == "all"
        else [args.engine]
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
        "train_fraction": 0.60,
        "validation_fraction": 0.20,
        "test_fraction": 0.20,
        "synthetic": True,
    }
    records = run_experiment(
        engine_names,
        args.seeds,
        args.budget,
        model_names,
    )
    write_outputs(records, config)
    write_reproducibility(config)


if __name__ == "__main__":
    main()
