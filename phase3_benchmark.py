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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from business_engines import generate_observations, get_engine
from phase1_benchmark import julia_version, package_versions
from phase2_1_benchmark import (
    evaluate_branch_recovery,
    threshold_metrics,
)
from phase2_1_models import (
    ConditionalSymbolicModel,
    build_configured_pysr,
)
from phase2_models import expression_complexity
from phase3_active_learning import (
    ActiveLearningConfig,
    ActiveLearningEngine,
    BlackBoxEngine,
    STRATEGIES,
    committee_uncertainty,
    deterministic_initial_indices,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "phase3"
MODELS_DIR = ROOT / "models" / "phase3"
REPORTS_DIR = ROOT / "reports"

CHECKPOINTS = [50, 100, 200, 500]


def committee_predictions(
    learner: ActiveLearningEngine,
    X: np.ndarray,
) -> np.ndarray:
    predictions = np.column_stack(
        [model.predict(X) for model in learner.committee]
    )
    return np.mean(predictions, axis=1)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    target_range = float(np.ptp(actual))
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    return {
        "mae": mae,
        "normalized_mae": mae / target_range if target_range > 0 else None,
        "rmse": rmse,
        "normalized_rmse": (
            rmse / target_range if target_range > 0 else None
        ),
        "r2": float(r2_score(actual, predicted)),
    }


def fit_reconstruction(
    engine,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    seed: int,
    iterations: int,
    timeout_seconds: int,
    output_directory: Path,
):
    counter = itertools.count()

    def model_factory():
        return build_configured_pysr(
            output_directory / f"symbolic_{next(counter)}",
            seed,
            iterations,
            timeout_seconds,
        )

    model = ConditionalSymbolicModel(
        model_factory=model_factory,
        seed=seed,
        partition_method="signed_residual",
        max_depth=2,
        min_samples_leaf=20,
    )
    started = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        engine.feature_names,
        X_val,
        y_val,
    )
    fit_seconds = time.perf_counter() - started
    exported = model.export_logic()
    predictions = model.predict(test_X)
    exported_predictions = model.predict_from_export(test_X)
    if not np.allclose(predictions, exported_predictions, rtol=1e-8, atol=1e-8):
        raise ValueError("Exported logic does not reproduce model predictions.")
    branch = evaluate_branch_recovery(
        exported,
        engine,
        test_X,
        test_y,
    )
    threshold = threshold_metrics(
        model.discovered_rules,
        engine.truth_thresholds,
        engine,
    )
    return model, exported, fit_seconds, branch, threshold


def prepare_data(
    engine,
    seed: int,
    candidate_count: int = 490,
    validation_count: int = 10,
    test_count: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidate_X, _ = generate_observations(
        engine,
        candidate_count,
        seed,
    )
    validation_X, _ = generate_observations(
        engine,
        validation_count,
        seed + 10_000,
    )
    test_X, _ = generate_observations(
        engine,
        test_count,
        seed + 20_000,
    )
    return candidate_X, validation_X, test_X


def run_strategy(
    engine,
    strategy: str,
    seed: int,
    iterations: int,
    timeout_seconds: int,
) -> dict:
    candidate_X, validation_X, test_X = prepare_data(engine, seed)
    black_box = BlackBoxEngine(
        engine.truth_function,
        engine.feature_names,
    )
    test_black_box = BlackBoxEngine(
        engine.truth_function,
        engine.feature_names,
    )
    test_y = test_black_box.query(test_X)
    initial_indices = deterministic_initial_indices(
        candidate_X.shape[0],
        30,
        seed,
    )
    config = ActiveLearningConfig(
        initial_samples=30,
        batch_size=10,
        max_budget=500,
        validation_samples=10,
        committee_size=5,
        seed=seed,
    )
    learner = ActiveLearningEngine(
        candidate_X,
        black_box,
        engine.feature_names,
        config,
        strategy,
        initial_indices,
        validation_X,
    )
    output_directory = (
        MODELS_DIR
        / engine.name
        / strategy
        / f"seed_{seed}"
    )
    learning_curve = []
    reconstruction_curve_seconds = 0.0
    started = time.perf_counter()

    def callback(round_record: dict) -> None:
        nonlocal reconstruction_curve_seconds
        total_queries = round_record["total_queries"]
        if total_queries not in CHECKPOINTS:
            return
        predictions = committee_predictions(learner, test_X)
        curve_metrics = metrics(test_y, predictions)
        curve_record = {
                "checkpoint": total_queries,
                "acquired_observations": (
                    int(learner.labeled_X.shape[0])
                    - config.initial_samples
                ),
                "labelled_observations": int(
                    learner.labeled_X.shape[0]
                ),
                "mean_uncertainty": float(
                    np.mean(
                        committee_uncertainty(
                            learner.committee,
                            candidate_X,
                        )
                    )
                ),
                **curve_metrics,
            }
        if engine.name == "simple_two_branch":
            snapshot_indices = (
                initial_indices.tolist()
                + [
                    index
                    for record in learner.acquisition_history
                    for index in record["selected_indices"]
                ]
            )
            label_lookup = {
                int(index): label
                for index, label in zip(
                    learner.labeled_indices,
                    learner.labeled_y,
                )
            }
            snapshot_X = candidate_X[snapshot_indices]
            snapshot_y = np.asarray(
                [label_lookup[index] for index in snapshot_indices],
                dtype=float,
            )
            fit_started = time.perf_counter()
            _, _, fit_seconds, branch, threshold = fit_reconstruction(
                engine,
                snapshot_X,
                snapshot_y,
                validation_X,
                learner.validation_y,
                test_X,
                test_y,
                seed,
                iterations,
                timeout_seconds,
                output_directory
                / "learning_curve"
                / f"checkpoint_{total_queries}",
            )
            reconstruction_curve_seconds += time.perf_counter() - fit_started
            curve_record.update(
                {
                    "exact_branch_recovery_fraction": branch[
                        "exact_branch_recovery_fraction"
                    ],
                    "approximate_branch_recovery_fraction": branch[
                        "approximate_branch_recovery_fraction"
                    ],
                    "threshold_precision": threshold[
                        "threshold_precision"
                    ],
                    "threshold_recall": threshold["threshold_recall"],
                    "threshold_f1": threshold["threshold_f1"],
                    "false_positive_threshold_count": threshold[
                        "false_positive_threshold_count"
                    ],
                    "reconstruction_seconds": fit_seconds,
                }
            )
        learning_curve.append(curve_record)

    learner.run_to_budget(callback=callback)
    active_learning_seconds = (
        time.perf_counter() - started - reconstruction_curve_seconds
    )

    X_train, y_train = learner.training_data()
    X_val, y_val = learner.validation_data()
    reconstruction, exported, reconstruction_seconds, branch, threshold = (
        fit_reconstruction(
            engine,
            X_train,
            y_train,
            X_val,
            y_val,
            test_X,
            test_y,
            seed,
            iterations,
            timeout_seconds,
            output_directory,
        )
    )
    predictions = reconstruction.predict(test_X)
    exported_predictions = reconstruction.predict_from_export(test_X)
    if not np.allclose(predictions, exported_predictions, rtol=1e-8, atol=1e-8):
        raise ValueError("Exported logic does not reproduce model predictions.")
    test_metrics = metrics(test_y, predictions)
    target_r2 = next(
        (
            item["checkpoint"]
            for item in learning_curve
            if item["r2"] >= 0.95
        ),
        None,
    )
    target_exact = next(
        (
            item["checkpoint"]
            for item in learning_curve
            if item.get("exact_branch_recovery_fraction", 0.0) >= 1.0
        ),
        None,
    )
    return {
        "engine": engine.name,
        "strategy": strategy,
        "seed": seed,
        "status": "completed",
        "initial_samples": 30,
        "batch_size": 10,
        "observation_budget": 500,
        "validation_queries": 10,
        "acquired_observations": int(X_train.shape[0] - 30),
        "total_queries": int(learner.query_count()),
        "test_queries": int(test_black_box.query_count),
        "active_learning_seconds": active_learning_seconds,
        "reconstruction_seconds": reconstruction_seconds,
        "total_seconds": (
            active_learning_seconds
            + reconstruction_curve_seconds
            + reconstruction_seconds
        ),
        "learning_curve": learning_curve,
        "acquisition_history": learner.acquisition_history,
        "initial_indices": initial_indices.tolist(),
        "selected_indices": [
            index
            for record in learner.acquisition_history
            for index in record["selected_indices"]
        ],
        "exported_logic": exported,
        "discovered_expressions": reconstruction.discovered_expressions,
        "discovered_rules": reconstruction.discovered_rules,
        "expression_complexity": sum(
            expression_complexity(expression)
            for expression in reconstruction.discovered_expressions
        ),
        "rule_complexity": reconstruction.rule_complexity,
        "target_r2_observations": target_r2,
        "target_exact_observations": target_exact,
        **branch,
        **threshold,
        **test_metrics,
    }


def run_experiment(
    engine_names: list[str],
    strategies: list[str],
    seeds: list[int],
) -> list[dict]:
    records = []
    for engine_name, strategy, seed in itertools.product(
        engine_names,
        strategies,
        seeds,
    ):
        engine = get_engine(engine_name)
        iterations = 100 if engine_name == "simple_two_branch" else 50
        timeout = 60
        try:
            record = run_strategy(
                engine,
                strategy,
                seed,
                iterations,
                timeout,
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
                "strategy": strategy,
                "seed": seed,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        records.append(record)
    return records


def write_outputs(records: list[dict], config: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    existing_path = RESULTS_DIR / "experiment_results.json"
    existing_records = []
    if existing_path.is_file():
        existing_records = json.loads(existing_path.read_text(encoding="utf-8"))
    merged = {
        (
            record.get("engine"),
            record.get("strategy"),
            record.get("seed"),
        ): record
        for record in existing_records
    }
    for record in records:
        merged[
            (
                record.get("engine"),
                record.get("strategy"),
                record.get("seed"),
            )
        ] = record
    records = list(merged.values())
    results = pd.DataFrame(records)
    results.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)
    (RESULTS_DIR / "experiment_results.json").write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )
    completed = results[results["status"] == "completed"].copy()
    if not completed.empty:
        summary = (
            completed.groupby(["engine", "strategy"], as_index=False)
            .agg(
                runs=("seed", "count"),
                mean_mae=("mae", "mean"),
                mean_normalized_mae=("normalized_mae", "mean"),
                mean_rmse=("rmse", "mean"),
                mean_normalized_rmse=("normalized_rmse", "mean"),
                mean_r2=("r2", "mean"),
                exact_branch_recovery=(
                    "exact_branch_recovery_fraction",
                    "mean",
                ),
                threshold_precision=("threshold_precision", "mean"),
                threshold_recall=("threshold_recall", "mean"),
                threshold_f1=("threshold_f1", "mean"),
                total_seconds=("total_seconds", "mean"),
            )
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
        ("r2", "R-squared"),
        ("exact_branch_recovery_fraction", "Exact branch recovery"),
        ("threshold_f1", "Threshold F1"),
        ("total_seconds", "Total time"),
    ]:
        pivot = completed.pivot_table(
            index="engine",
            columns="strategy",
            values=metric,
            aggfunc="mean",
        )
        figure, axis = plt.subplots(figsize=(13, 7))
        pivot.plot(kind="bar", ax=axis)
        axis.set_title(title)
        axis.set_xlabel("Engine")
        axis.set_ylabel(metric)
        axis.tick_params(axis="x", rotation=45)
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / f"{metric}_by_engine.png", dpi=150)
        plt.close(figure)


def generate_report(records: list[dict], config: dict) -> None:
    results = pd.DataFrame(records)
    completed = results[results["status"] == "completed"]
    failed = results[results["status"] == "failed"]
    lines = [
        "# LogicLens Phase 3 Research Report",
        "",
        "## Scope",
        "",
        "- Separate Phase 3 results; previous evidence is preserved.",
        f"- {len(records)} experiment records",
        f"- Engines: {', '.join(config['engines'])}",
        f"- Strategies: {', '.join(config['strategies'])}",
        f"- Seeds: {config['seeds']}",
        "- Initial samples: 30; acquisition batch: 10; validation queries: 10",
        "- Observation checkpoints: 50, 100, 200, 500",
        "",
        "## Actual results",
        "",
    ]
    if completed.empty:
        lines.append("No experiments completed.")
    else:
        summary = completed.groupby("strategy", as_index=False).agg(
            runs=("seed", "count"),
            mean_r2=("r2", "mean"),
            exact=("exact_branch_recovery_fraction", "mean"),
            threshold_f1=("threshold_f1", "mean"),
            mean_time=("total_seconds", "mean"),
        )
        lines.append(
            "| Strategy | Runs | Mean R² | Exact branch recovery | "
            "Threshold F1 | Mean total time (s) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for row in summary.itertuples(index=False):
            lines.append(
                f"| {row.strategy} | {row.runs} | {row.mean_r2:.6g} | "
                f"{row.exact:.4f} | {row.threshold_f1:.4f} | "
                f"{row.mean_time:.3f} |"
            )

        simple = completed[completed["engine"] == "simple_two_branch"]
        if not simple.empty:
            lines.extend(
                [
                    "",
                    "## Simple two-branch sample efficiency",
                    "",
                    "| Strategy | Seed 42 | Seed 43 | Seed 44 | Reached all seeds |",
                    "| --- | ---: | ---: | ---: | --- |",
                ]
            )
            for strategy in config["strategies"]:
                rows = simple[simple["strategy"] == strategy]
                by_seed = {
                    int(row.seed): row.target_exact_observations
                    for row in rows.itertuples(index=False)
                }
                values = [
                    (
                        "not reached"
                        if pd.isna(by_seed.get(seed))
                        else f"{int(by_seed[seed])}"
                    )
                    for seed in config["seeds"]
                ]
                reached = all(
                    not pd.isna(by_seed.get(seed))
                    for seed in config["seeds"]
                )
                lines.append(
                    f"| {strategy} | {values[0]} | {values[1]} | "
                    f"{values[2]} | {'yes' if reached else 'no'} |"
                )

        medium = completed[
            completed["engine"].isin(["service_fee", "shipping_tiers"])
        ]
        if not medium.empty:
            lines.extend(
                [
                    "",
                    "## Medium and complex engine results",
                    "",
                    "| Engine | Strategy | Mean R² | Exact branch recovery | "
                    "Threshold F1 |",
                    "| --- | --- | ---: | ---: | ---: |",
                ]
            )
            medium_summary = medium.groupby(
                ["engine", "strategy"],
                as_index=False,
            ).agg(
                r2=("r2", "mean"),
                exact=("exact_branch_recovery_fraction", "mean"),
                threshold_f1=("threshold_f1", "mean"),
            )
            for row in medium_summary.itertuples(index=False):
                lines.append(
                    f"| {row.engine} | {row.strategy} | {row.r2:.6g} | "
                    f"{row.exact:.4f} | {row.threshold_f1:.4f} |"
                )

    lines.extend(["", "## Failed experiments", ""])
    if failed.empty:
        lines.append("None.")
    else:
        for row in failed.itertuples(index=False):
            lines.append(
                f"- {row.engine} / {row.strategy} / seed {row.seed}: "
                f"{row.error}"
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
            "- Candidate, validation and test observations are generated from "
            "different deterministic seeds.",
            "- Validation queries are included in the observation budget.",
            "- Test observations are never used for acquisition or selection.",
            "- Initial samples are identical across strategies for each engine/seed.",
            "- Ground-truth formulas and thresholds are evaluation-only.",
            "",
            "## Limitations",
            "",
            "- The active-learning committee uses lightweight bootstrapped "
            "ExtraTrees models; PySR is used only for final reconstruction.",
            "- Exact branch recovery remains the primary reconstruction target.",
            "- Results are CPU-compatible feasibility evidence, not a claim of "
            "universally superior active sampling.",
            "",
        ]
    )
    (REPORTS_DIR / "phase3_report.md").write_text(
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
        description="Run LogicLens Phase 3 active-learning benchmark."
    )
    parser.add_argument(
        "--engine",
        choices=["simple_two_branch", "service_fee", "shipping_tiers", "all"],
        default="all",
    )
    parser.add_argument(
        "--strategy",
        choices=[*STRATEGIES, "all"],
        default="all",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engines = (
        ["simple_two_branch", "service_fee", "shipping_tiers"]
        if args.engine == "all"
        else [args.engine]
    )
    strategies = STRATEGIES if args.strategy == "all" else [args.strategy]
    records = run_experiment(engines, strategies, args.seeds)
    config = {
        "engines": engines,
        "strategies": strategies,
        "seeds": args.seeds,
        "initial_samples": 30,
        "batch_size": 10,
        "validation_samples": 10,
        "observation_budget": 500,
        "checkpoints": CHECKPOINTS,
        "synthetic": True,
    }
    write_outputs(records, config)
    write_reproducibility(config)


if __name__ == "__main__":
    main()
