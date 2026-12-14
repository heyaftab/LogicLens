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

from business_engines import generate_inputs, get_engine
from phase1_benchmark import julia_version, package_versions
from phase2_1_benchmark import (
    evaluate_branch_recovery,
    threshold_metrics,
)
from phase2_1_models import (
    ConditionalSymbolicModel,
    build_configured_pysr,
)
from phase2_models import expression_complexity, predict_symbolic
from phase3_1_active_learning import (
    ActiveLearningConfig,
    ActiveLearningEngine,
    BlackBoxEngine,
    STRATEGIES,
    BASELINE_STRATEGIES,
    committee_uncertainty,
    deterministic_initial_indices,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "phase3_1_reruns"
MODELS_DIR = ROOT / "models" / "phase3_1"
REPORTS_DIR = ROOT / "reports" / "reruns"

CHECKPOINTS = [50, 100, 200, 500]
SEEDS = [42, 43, 44, 45, 46]
SELECTED_PROPOSED = "adaptive_hybrid"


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


def _row_overlap(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if right.size == 0:
        return np.zeros(left.shape[0], dtype=bool)
    return np.any(
        np.all(
            left[:, None, :] == right[None, :, :],
            axis=2,
        ),
        axis=1,
    )


def generate_distinct_pool(
    engine,
    candidate_count: int,
    seed: int,
    validation_X: np.ndarray,
    test_X: np.ndarray,
) -> np.ndarray:
    candidate_X = generate_inputs(
        engine,
        candidate_count + 100,
        seed,
    )
    overlap = _row_overlap(candidate_X, validation_X)
    overlap |= _row_overlap(candidate_X, test_X)
    candidate_X = candidate_X[~overlap]
    if candidate_X.shape[0] < candidate_count:
        extra = generate_inputs(
            engine,
            candidate_count + 100,
            seed + 1000,
        )
        extra_overlap = _row_overlap(extra, validation_X)
        extra_overlap |= _row_overlap(extra, test_X)
        candidate_X = np.vstack(
            [candidate_X, extra[~extra_overlap]]
        )
    return candidate_X[:candidate_count]


def prepare_data(
    engine,
    seed: int,
    candidate_count: int = 5000,
    validation_count: int = 10,
    test_count: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    validation_X = generate_inputs(
        engine,
        validation_count,
        seed + 10_000,
    )
    test_X = generate_inputs(
        engine,
        test_count,
        seed + 20_000,
    )
    candidate_X = generate_distinct_pool(
        engine,
        candidate_count,
        seed,
        validation_X,
        test_X,
    )
    return candidate_X, validation_X, test_X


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
    partition_method: str = "signed_residual",
    pysr_parallelism: str = "serial",
    pysr_procs: int = 1,
):
    counter = itertools.count()

    def model_factory():
        return build_configured_pysr(
            output_directory / f"symbolic_{next(counter)}",
            seed,
            iterations,
            timeout_seconds,
            parallelism=pysr_parallelism,
            procs=pysr_procs,
        )

    model = ConditionalSymbolicModel(
        model_factory=model_factory,
        seed=seed,
        partition_method=partition_method,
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
    test_metrics = metrics(test_y, predictions)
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
    global_predictions = predict_symbolic(
        model.global_model,
        X_train,
    )
    residual = y_train - global_predictions
    residual_distribution = {
        "mean": float(np.mean(residual)),
        "std": float(np.std(residual)),
        "q05": float(np.quantile(residual, 0.05)),
        "q50": float(np.quantile(residual, 0.50)),
        "q95": float(np.quantile(residual, 0.95)),
        "absolute_mean": float(np.mean(np.abs(residual))),
    }
    return {
        "model": model,
        "exported": exported,
        "fit_seconds": fit_seconds,
        "test_metrics": test_metrics,
        "branch": branch,
        "threshold": threshold,
        "residual_distribution": residual_distribution,
    }


def area_under_learning_curve(
    learning_curve: list[dict],
    metric: str,
) -> float | None:
    if len(learning_curve) < 2 or any(row.get(metric) is None for row in learning_curve):
        return None
    return float(np.trapezoid(
        [row[metric] for row in learning_curve],
        [row["checkpoint"] for row in learning_curve],
    ))


def recovery_stability(learning_curve: list[dict]) -> dict:
    exact = [row.get("exact_branch_recovery_fraction") for row in learning_curve]
    hits = [i for i, value in enumerate(exact) if value is not None and value >= 1]
    first = hits[0] if hits else None
    later = exact[first:] if hits else []
    observed = [value for value in exact if value is not None]
    return {
        "target_reached": bool(hits) if observed else None,
        "first_full_recovery_observations": learning_curve[first]["checkpoint"] if hits else None,
        "first_full_and_error_observations": next((
            learning_curve[i]["checkpoint"] for i in hits
            if (learning_curve[i].get("symbolic_r2") or 0) >= .95
        ), None),
        "recovery_persists": all(v >= 1 for v in later) if hits and None not in later else None,
        "exact_recovery_values": exact,
        "exact_recovery_stability": float(np.std(observed)) if hits and len(observed) > 1 else None,
    }


def run_strategy(
    engine,
    strategy: str,
    seed: int,
    iterations: int,
    timeout_seconds: int,
    checkpoint_reconstruction: bool,
    partition_method: str = "signed_residual",
    adaptive_weights: tuple[float, float, float] | None = None,
    candidate_count: int = 5000,
    max_budget: int = 500,
    validation_count: int = 10,
    test_count: int = 100,
    initial_samples: int = 30,
    batch_size: int = 10,
    committee_size: int = 5,
    tree_count: int = 20,
    checkpoints: list[int] | None = None,
    pysr_parallelism: str = "serial",
    pysr_procs: int = 1,
    julia_threads: int = 2,
) -> dict:
    checkpoints = checkpoints or CHECKPOINTS
    candidate_X, validation_X, test_X = prepare_data(
        engine,
        seed,
        candidate_count=candidate_count,
        validation_count=validation_count,
        test_count=test_count,
    )
    learning_black_box = BlackBoxEngine(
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
        initial_samples,
        seed,
    )
    config = ActiveLearningConfig(
        initial_samples=initial_samples,
        batch_size=batch_size,
        max_budget=max_budget,
        validation_samples=validation_count,
        committee_size=committee_size,
        tree_count=tree_count,
        seed=seed,
        chunk_size=512,
    )
    if adaptive_weights is not None:
        config.adaptive_uncertainty = adaptive_weights[0]
        config.adaptive_diversity = adaptive_weights[1]
        config.adaptive_boundary = adaptive_weights[2]
    learner = ActiveLearningEngine(
        candidate_X,
        learning_black_box,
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
    reconstruction_seconds = 0.0
    started = time.perf_counter()

    def callback(round_record: dict) -> None:
        nonlocal reconstruction_seconds
        total_queries = round_record["total_queries"]
        if total_queries not in checkpoints:
            return
        committee_metric = metrics(
            test_y,
            committee_predictions(learner, test_X),
        )
        curve_record = {
            "checkpoint": total_queries,
            "acquired_observations": int(
                learner.labeled_X.shape[0] - 30
            ),
            "labelled_observations": int(
                learner.labeled_X.shape[0]
            ),
            "committee_mae": committee_metric["mae"],
            "committee_normalized_mae": (
                committee_metric["normalized_mae"]
            ),
            "committee_rmse": committee_metric["rmse"],
            "committee_normalized_rmse": (
                committee_metric["normalized_rmse"]
            ),
            "committee_r2": committee_metric["r2"],
            "mean_uncertainty": float(
                np.mean(
                    committee_uncertainty(
                        learner.committee,
                        candidate_X,
                    )
                )
            ),
        }
        if checkpoint_reconstruction:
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
            result = fit_reconstruction(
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
                partition_method=partition_method,
                pysr_parallelism=pysr_parallelism,
                pysr_procs=pysr_procs,
            )
            reconstruction_seconds += time.perf_counter() - fit_started
            curve_record.update(
                {
                    "symbolic_mae": result["test_metrics"]["mae"],
                    "symbolic_normalized_mae": (
                        result["test_metrics"]["normalized_mae"]
                    ),
                    "symbolic_rmse": result["test_metrics"]["rmse"],
                    "symbolic_normalized_rmse": (
                        result["test_metrics"]["normalized_rmse"]
                    ),
                    "symbolic_r2": result["test_metrics"]["r2"],
                    "exact_branch_recovery_fraction": (
                        result["branch"]["exact_branch_recovery_fraction"]
                    ),
                    "approximate_branch_recovery_fraction": (
                        result["branch"][
                            "approximate_branch_recovery_fraction"
                        ]
                    ),
                    "threshold_precision": (
                        result["threshold"]["threshold_precision"]
                    ),
                    "threshold_recall": (
                        result["threshold"]["threshold_recall"]
                    ),
                    "threshold_f1": (
                        result["threshold"]["threshold_f1"]
                    ),
                    "false_positive_threshold_count": (
                        result["threshold"][
                            "false_positive_threshold_count"
                        ]
                    ),
                    "reconstruction_seconds": result["fit_seconds"],
                    "residual_mean": (
                        result["residual_distribution"]["mean"]
                    ),
                    "residual_std": (
                        result["residual_distribution"]["std"]
                    ),
                    "residual_absolute_mean": (
                        result["residual_distribution"]["absolute_mean"]
                    ),
                }
            )
        learning_curve.append(curve_record)

    learner.run_to_budget(callback=callback)
    active_learning_seconds = (
        time.perf_counter() - started - reconstruction_seconds
    )
    X_train, y_train = learner.training_data()
    X_val, y_val = learner.validation_data()
    result = fit_reconstruction(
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
        partition_method=partition_method,
        pysr_parallelism=pysr_parallelism,
        pysr_procs=pysr_procs,
    )
    final_seconds = result["fit_seconds"]
    stability = recovery_stability(learning_curve)
    return {
        "engine": engine.name,
        "strategy": strategy,
        "partition_method": partition_method,
        "adaptive_weights": (
            adaptive_weights
            if adaptive_weights is not None
            else (
                config.adaptive_uncertainty,
                config.adaptive_diversity,
                config.adaptive_boundary,
            )
        ),
        "seed": seed,
        "status": "completed",
        "initial_samples": initial_samples,
        "batch_size": batch_size,
        "observation_budget": max_budget,
        "validation_queries": validation_count,
        "candidate_pool_size": int(candidate_X.shape[0]),
        "acquired_observations": int(
            X_train.shape[0] - initial_samples
        ),
        "total_queries": int(learner.query_count()),
        "test_queries": int(test_black_box.query_count),
        "active_learning_seconds": active_learning_seconds,
        "reconstruction_seconds": final_seconds,
        "component_profile": {
            "active_learning_seconds": active_learning_seconds,
            "committee_fit_seconds": learner.profile[
                "committee_fit_seconds"
            ],
            "sampling_seconds": learner.profile["sampling_seconds"],
            "oracle_query_seconds": learner.profile[
                "oracle_query_seconds"
            ],
            "reconstruction_seconds": final_seconds,
        },
        "total_seconds": (
            active_learning_seconds
            + reconstruction_seconds
            + final_seconds
        ),
        "learning_curve": learning_curve,
        "acquisition_history": learner.acquisition_history,
        "initial_indices": initial_indices.tolist(),
        "selected_indices": [
            index
            for record in learner.acquisition_history
            for index in record["selected_indices"]
        ],
        "exported_logic": result["exported"],
        "discovered_expressions": (
            result["model"].discovered_expressions
        ),
        "discovered_rules": result["model"].discovered_rules,
        "expression_complexity": sum(
            expression_complexity(expression)
            for expression in result["model"].discovered_expressions
        ),
        "rule_complexity": result["model"].rule_complexity,
        "auc_committee_r2": area_under_learning_curve(
            learning_curve,
            "committee_r2",
        ),
        "auc_symbolic_r2": area_under_learning_curve(
            learning_curve,
            "symbolic_r2",
        ),
        "auc_exact_branch_recovery": area_under_learning_curve(
            learning_curve,
            "exact_branch_recovery_fraction",
        ),
        **stability,
        **result["branch"],
        **result["threshold"],
        **result["test_metrics"],
    }


def run_experiment(
    engine_names: list[str],
    strategies: list[str],
    seeds: list[int],
    checkpoint_strategies: list[str],
    partition_method: str = "signed_residual",
    adaptive_weights: tuple[float, float, float] | None = None,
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
        weights = adaptive_weights
        if strategy == SELECTED_PROPOSED and partition_method == "signed_residual" and weights is None:
            weights = (.45, .2, .35)
        try:
            record = run_strategy(
                engine,
                strategy,
                seed,
                iterations,
                timeout,
                checkpoint_reconstruction=(
                    strategy in checkpoint_strategies
                ),
                partition_method=partition_method,
                adaptive_weights=weights,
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
                "partition_method": partition_method,
                "adaptive_weights": (
                    weights
                    if weights is not None
                    else (
                        0.55,
                        0.25,
                        0.20,
                    )
                ),
                "seed": seed,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        records.append(record)
    return records


def flatten_learning_curves(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        for curve in record.get("learning_curve", []):
            rows.append(
                {
                    "engine": record.get("engine"),
                    "strategy": record.get("strategy"),
                    "partition_method": record.get("partition_method"),
                    "seed": record.get("seed"),
                    **curve,
                }
            )
    return pd.DataFrame(rows)


def flatten_acquisition_history(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        for history in record.get("acquisition_history", []):
            rows.append(
                {
                    "engine": record.get("engine"),
                    "strategy": record.get("strategy"),
                    "partition_method": record.get("partition_method"),
                    "seed": record.get("seed"),
                    **history,
                }
            )
    return pd.DataFrame(rows)


def cohort(row):
    if row.get("partition_method") == "absolute_residual":
        return "diagnostic"
    if row["strategy"] == "adaptive_hybrid" and list(row.get("adaptive_weights") or []) != [.45, .2, .35]:
        return "development"
    return "benchmark"


def benchmark_rows(records):
    unique = {}
    for row in records:
        if cohort(row) != "benchmark":
            continue
        key = (row["engine"], row["strategy"], row["seed"], row.get("partition_method"),
               row.get("observation_budget"), row.get("candidate_pool_size"))
        if key in unique and row != unique[key]:
            raise ValueError(f"Conflicting benchmark records for {key}")
        unique[key] = row
    return list(unique.values())


def paired_comparisons(records: list[dict]) -> pd.DataFrame:
    completed = [
        record
        for record in benchmark_rows(records)
        if record.get("status") == "completed"
    ]
    def match(record):
        return tuple(record.get(k) for k in (
            "engine", "seed", "partition_method", "candidate_pool_size", "observation_budget",
            "validation_queries", "initial_samples", "batch_size", "test_queries"
        ))

    random = {
        match(record): record
        for record in completed
        if record["strategy"] == "random"
    }
    rows = []
    for record in completed:
        if record["strategy"] == "random":
            continue
        baseline = random.get(match(record))
        if baseline is None:
            continue
        for metric in [
            "r2",
            "exact_branch_recovery_fraction",
            "threshold_f1",
            "normalized_mae",
        ]:
            if record.get(metric) is None or baseline.get(metric) is None:
                continue
            difference = float(record[metric]) - float(baseline[metric])
            rows.append(
                {
                    "engine": record["engine"],
                    "strategy": record["strategy"],
                    "seed": record["seed"],
                    "metric": metric,
                    "difference_vs_random": difference,
                }
            )
    return pd.DataFrame(rows)


def write_outputs(records: list[dict], config: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    existing_path = RESULTS_DIR / "experiment_results.json"
    existing_records = []
    if existing_path.is_file():
        existing_records = json.loads(
            existing_path.read_text(encoding="utf-8")
        )
    def record_key(record):
        weights = record.get("adaptive_weights")
        if isinstance(weights, list):
            weights = tuple(weights)
        return (
            record.get("engine"),
            record.get("strategy"),
            record.get("partition_method"),
            record.get("seed"),
            weights,
        )

    merged = {
        record_key(record): record
        for record in existing_records
    }
    for record in records:
        merged[record_key(record)] = record
    records = list(merged.values())
    results = pd.DataFrame([
        {**r, **recovery_stability(r.get("learning_curve", []))}
        for r in records
    ])
    results["cohort"] = [cohort(r) for r in records]
    results.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)
    (RESULTS_DIR / "experiment_results.json").write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )
    learning_curves = flatten_learning_curves(records)
    learning_curves.to_csv(
        RESULTS_DIR / "learning_curves.csv",
        index=False,
    )
    acquisition_history = flatten_acquisition_history(records)
    acquisition_history.to_csv(
        RESULTS_DIR / "acquisition_history.csv",
        index=False,
    )
    comparisons = paired_comparisons(records)
    comparisons.to_csv(
        RESULTS_DIR / "paired_comparisons.csv",
        index=False,
    )
    (RESULTS_DIR / "paired_comparisons.json").write_text(
        json.dumps(
            comparisons.to_dict(orient="records"),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    completed = results[(results["status"] == "completed") & (results["cohort"] == "benchmark")].copy()
    if not completed.empty:
        summary = (
            completed.groupby(
                ["engine", "strategy", "partition_method"],
                as_index=False,
            )
            .agg(
                runs=("seed", "count"),
                mean_mae=("mae", "mean"),
                std_mae=("mae", "std"),
                mean_normalized_mae=("normalized_mae", "mean"),
                std_normalized_mae=("normalized_mae", "std"),
                mean_rmse=("rmse", "mean"),
                std_rmse=("rmse", "std"),
                mean_normalized_rmse=("normalized_rmse", "mean"),
                std_normalized_rmse=("normalized_rmse", "std"),
                mean_r2=("r2", "mean"),
                std_r2=("r2", "std"),
                exact_branch_recovery=(
                    "exact_branch_recovery_fraction",
                    "mean",
                ),
                std_exact_branch_recovery=(
                    "exact_branch_recovery_fraction",
                    "std",
                ),
                approximate_branch_recovery=(
                    "approximate_branch_recovery_fraction",
                    "mean",
                ),
                threshold_precision=("threshold_precision", "mean"),
                threshold_recall=("threshold_recall", "mean"),
                threshold_f1=("threshold_f1", "mean"),
                target_seed_percentage=(
                    "target_reached", "mean",
                ),
                mean_total_seconds=("total_seconds", "mean"),
                std_total_seconds=("total_seconds", "std"),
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
    results = pd.DataFrame([
        {**r, **recovery_stability(r.get("learning_curve", []))}
        for r in records
    ])
    results["cohort"] = [cohort(r) for r in records]
    completed = results[(results["status"] == "completed") & (results["cohort"] == "benchmark")].copy()
    completed["adaptive_weights"] = completed.get("adaptive_weights", pd.Series(index=completed.index, dtype=object)).apply(
        lambda value: (
            "original"
            if value is None
            or (
                isinstance(value, float)
                and pd.isna(value)
            )
            else str(list(value))
        )
    )
    failed = results[results["status"] == "failed"].copy()
    lines = [
        "# LogicLens Phase 3.1 Research Report",
        "",
        "## Scope",
        "",
        "- Separate Phase 3.1 evidence; previous phases are preserved.",
        f"- {len(records)} experiment records",
        f"- Engines: {', '.join(config['engines'])}",
        f"- Strategies: {', '.join(config['strategies'])}",
        f"- Seeds: {config['seeds']}",
        "- Candidate pool: 5,000 unlabeled inputs",
        "- Initial observations: 30; batch: 10; validation queries: 10",
        "- Maximum learning queries: 500",
        "- Checkpoints: 50, 100, 200, 500",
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
            std_r2=("r2", "std"),
            exact=("exact_branch_recovery_fraction", "mean"),
            std_exact=("exact_branch_recovery_fraction", "std"),
            threshold_f1=("threshold_f1", "mean"),
            mean_time=("total_seconds", "mean"),
            target_percentage=(
                "target_reached", "mean",
            ),
        )
        lines.append(
            "| Strategy | Runs | Mean R² ± SD | Exact recovery ± SD | "
            "Threshold F1 | Target seeds | Mean time (s) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in summary.itertuples(index=False):
            lines.append(
                f"| {row.strategy} | {row.runs} | "
                f"{row.mean_r2:.6g} ± {row.std_r2:.4g} | "
                f"{row.exact:.4f} ± {row.std_exact:.4f} | "
                f"{row.threshold_f1:.4f} | "
                f"{row.target_percentage:.0%} | "
                f"{row.mean_time:.3f} |"
            )

        simple = completed[completed["engine"] == "simple_two_branch"]
        if not simple.empty:
            lines.extend(
                [
                    "",
                    "## Simple-engine sample efficiency",
                    "",
                    "| Strategy | Mean first full recovery | "
                    "Mean first full + error target | "
                    "Recovery persists |",
                    "| --- | ---: | ---: | --- |",
                ]
            )
            simple_summary = simple.groupby("strategy", as_index=False).agg(
                first=("first_full_recovery_observations", "mean"),
                combined=("first_full_and_error_observations", "mean"),
                persists=("recovery_persists", "mean"),
            )
            for row in simple_summary.itertuples(index=False):
                lines.append(
                    f"| {row.strategy} | {row.first:.1f} | "
                    f"{row.combined:.1f} | "
                    f"{'unavailable' if pd.isna(row.persists) else ('yes' if row.persists >= 0.5 else 'no')} |"
                )

            lines.extend(
                [
                    "",
                    "### Learning-curve area",
                    "",
                    "| Strategy | Committee R² AUC | Symbolic R² AUC | "
                    "Exact recovery AUC |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            auc_summary = simple.groupby("strategy", as_index=False).agg(
                committee_auc=("auc_committee_r2", "mean"),
                symbolic_auc=("auc_symbolic_r2", "mean"),
                exact_auc=("auc_exact_branch_recovery", "mean"),
            )
            for row in auc_summary.itertuples(index=False):
                lines.append(
                    f"| {row.strategy} | {row.committee_auc:.1f} | "
                    f"{row.symbolic_auc:.1f} | {row.exact_auc:.1f} |"
                )

            hyperparameter = results[
                (results["engine"] == "simple_two_branch") & (results["status"] == "completed")
                & (results["strategy"] == "adaptive_hybrid")
            ].copy()
            hyperparameter["adaptive_weights"] = hyperparameter["adaptive_weights"].astype(str)
            if not hyperparameter.empty:
                lines.extend(
                    [
                        "",
                        "## Development hyperparameter selection",
                        "",
                        "| Adaptive weights (uncertainty/diversity/boundary) | "
                        "Mean exact recovery | Target seeds | Mean R² | "
                        "Mean time (s) |",
                        "| --- | ---: | ---: | ---: | ---: |",
                    ]
                )
                hyperparameter_summary = hyperparameter.groupby(
                    "adaptive_weights",
                    as_index=False,
                ).agg(
                    exact=("exact_branch_recovery_fraction", "mean"),
                    targets=("first_full_recovery_observations", "count"),
                    r2=("r2", "mean"),
                    time=("total_seconds", "mean"),
                )
                for row in hyperparameter_summary.itertuples(index=False):
                    lines.append(
                        f"| {row.adaptive_weights} | {row.exact:.4f} | "
                        f"{row.targets} | {row.r2:.6g} | "
                        f"{row.time:.3f} |"
                    )
                lines.extend(
                    [
                        "",
                        "The frozen Phase 3.1 development choice was 0.45/0.20/0.35.",
                        "",
                    ]
                )

        selected = completed[
            (completed["strategy"] == "adaptive_hybrid")
            & (completed["adaptive_weights"] == "[0.45, 0.2, 0.35]")
        ]
        if not selected.empty:
            lines.extend(
                [
                    "",
                    "## Selected adaptive configuration on separate engines",
                    "",
                    "| Engine | Runs | Mean R² | Exact branch recovery | "
                    "Threshold F1 |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            selected_summary = selected.groupby(
                "engine",
                as_index=False,
            ).agg(
                runs=("seed", "count"),
                r2=("r2", "mean"),
                exact=("exact_branch_recovery_fraction", "mean"),
                threshold_f1=("threshold_f1", "mean"),
            )
            for row in selected_summary.itertuples(index=False):
                lines.append(
                    f"| {row.engine} | {row.runs} | {row.r2:.6g} | "
                    f"{row.exact:.4f} | {row.threshold_f1:.4f} |"
                )

            residual_diagnostic = results[
                results["engine"].isin(["service_fee", "shipping_tiers"])
                & (results["strategy"] == "adaptive_hybrid") & (results["status"] == "completed")
                & results["adaptive_weights"].apply(lambda w: isinstance(w, (tuple, list)) and list(w) == [.55, .25, .20])
            ]
            if not residual_diagnostic.empty:
                lines.extend(
                    [
                        "",
                        "## Signed versus absolute residual diagnostic",
                        "",
                        "| Engine | Partition | Runs | Mean R² | "
                        "Exact branch recovery |",
                        "| --- | --- | ---: | ---: | ---: |",
                    ]
                )
                residual_summary = residual_diagnostic.groupby(
                    ["engine", "partition_method"],
                    as_index=False,
                ).agg(
                    runs=("seed", "count"),
                    r2=("r2", "mean"),
                    exact=("exact_branch_recovery_fraction", "mean"),
                )
                for row in residual_summary.itertuples(index=False):
                    lines.append(
                        f"| {row.engine} | {row.partition_method} | "
                        f"{row.runs} | {row.r2:.6g} | {row.exact:.4f} |"
                    )

        branch_coverage = completed[
            completed["engine"].isin(
                ["service_fee", "shipping_tiers", "inventory_reorder"]
            )
        ]
        if "branch_coverage_fraction" in branch_coverage:
            lines.extend(
                [
                    "",
                    "## Branch coverage and residual diagnostics",
                    "",
                    "| Engine | Mean branch coverage | Mean residual std | "
                    "Mean absolute residual |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            curve_rows = []
            for record in benchmark_rows(records):
                if record.get("status") != "completed":
                    continue
                for curve in record.get("learning_curve", []):
                    if "residual_std" in curve:
                        curve_rows.append(
                            {
                                "engine": record["engine"],
                                "residual_std": curve["residual_std"],
                                "residual_absolute_mean": curve[
                                    "residual_absolute_mean"
                                ],
                            }
                        )
            curve = pd.DataFrame(curve_rows)
            coverage_summary = branch_coverage.groupby(
                "engine",
                as_index=False,
            ).agg(
                coverage=("branch_coverage_fraction", "mean"),
            )
            if not curve.empty:
                curve_summary = curve.groupby(
                    "engine",
                    as_index=False,
                ).agg(
                    residual_std=("residual_std", "mean"),
                    residual_absolute_mean=(
                        "residual_absolute_mean",
                        "mean",
                    ),
                )
                coverage_summary = coverage_summary.merge(
                    curve_summary,
                    on="engine",
                    how="left",
                )
            for row in coverage_summary.itertuples(index=False):
                lines.append(
                    f"| {row.engine} | {row.coverage:.4f} | "
                    f"{getattr(row, 'residual_std', float('nan')):.4f} | "
                    f"{getattr(row, 'residual_absolute_mean', float('nan')):.4f} |"
                )

        paired = paired_comparisons(records)
        if not paired.empty:
            lines.extend(
                [
                    "",
                    "## Paired comparison versus random",
                    "",
                    "| Engine | Strategy | Metric | Mean difference | "
                    "SD difference |",
                    "| --- | --- | --- | ---: | ---: |",
                ]
            )
            paired_summary = paired.groupby(
                ["engine", "strategy", "metric"],
                as_index=False,
            ).agg(
                mean=("difference_vs_random", "mean"),
                std=("difference_vs_random", "std"),
            )
            for row in paired_summary.itertuples(index=False):
                lines.append(
                    f"| {row.engine} | {row.strategy} | {row.metric} | "
                    f"{row.mean:.6g} | {row.std:.4g} |"
                )

    lines.extend(["", "## Failed experiments", ""])
    if failed.empty:
        lines.append("None.")
    else:
        for row in failed.itertuples(index=False):
            value = row.adaptive_weights
            weights = (
                "not recorded"
                if value is None
                or (
                    isinstance(value, float)
                    and pd.isna(value)
                )
                else str(list(value))
            )
            lines.append(
                f"- {row.engine} / {row.strategy} / seed {row.seed}: "
                f"{row.error} / adaptive weights {weights}"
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
            "- Candidate inputs are generated without target evaluation.",
            "- Validation queries are included in the 500-query learning budget.",
            "- Test queries are separate and never used for acquisition or "
            "model selection.",
            "- Initial observations and candidate pools are identical across "
            "strategies for each engine and seed.",
            "- All sampling decisions use acquired observations and learned "
            "model information only.",
            "",
            "## Limitations",
            "",
            "- This is CPU-compatible feasibility evidence, not a claim of "
            "universally superior active sampling.",
            "- Exact branch recovery is intentionally stricter than predictive "
            "R².",
            "- A 500-query budget and finite PySR search remain deliberate "
            "constraints.",
            "",
        ]
    )
    (REPORTS_DIR / "phase3_1_report.md").write_text(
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
        description="Run LogicLens Phase 3.1 active-learning optimization."
    )
    parser.add_argument(
        "--mode",
        choices=["simple", "medium", "hyperparameter_sweep", "all"],
        default="all",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = []
    if args.mode in ("simple", "all"):
        records.extend(
            run_experiment(
                ["simple_two_branch"],
                STRATEGIES,
                args.seeds,
                checkpoint_strategies=[
                    *BASELINE_STRATEGIES,
                    SELECTED_PROPOSED,
                ],
            )
        )
    if args.mode in ("medium", "all"):
        medium_strategies = [
            *BASELINE_STRATEGIES,
            SELECTED_PROPOSED,
        ]
        records.extend(
            run_experiment(
                ["service_fee", "shipping_tiers", "inventory_reorder"],
                medium_strategies,
                args.seeds,
                checkpoint_strategies=[
                    SELECTED_PROPOSED,
                ],
            )
        )
        records.extend(
            run_experiment(
                ["service_fee", "shipping_tiers"],
                [SELECTED_PROPOSED],
                args.seeds,
                checkpoint_strategies=[],
                partition_method="absolute_residual",
            )
        )
    if args.mode in ("hyperparameter_sweep", "all"):
        weight_sets = [
            (0.55, 0.25, 0.20),
            (0.70, 0.20, 0.10),
            (0.45, 0.20, 0.35),
        ]
        for weights in weight_sets:
            records.extend(
                run_experiment(
                    ["simple_two_branch"],
                    [SELECTED_PROPOSED],
                    args.seeds,
                    checkpoint_strategies=[SELECTED_PROPOSED],
                    adaptive_weights=weights,
                )
            )
    config = {
        "engines": (
            ["simple_two_branch"]
            if args.mode == "simple"
            else ["simple_two_branch", "service_fee", "shipping_tiers", "inventory_reorder"]
        ),
        "seeds": args.seeds,
        "candidate_pool_size": 5000,
        "initial_samples": 30,
        "batch_size": 10,
        "validation_samples": 10,
        "observation_budget": 500,
        "checkpoints": CHECKPOINTS,
        "strategies": STRATEGIES,
        "selected_proposed": SELECTED_PROPOSED,
        "selected_adaptive_weights": [0.45, 0.20, 0.35],
        "adaptive_weight_sets": [
            [0.55, 0.25, 0.20],
            [0.70, 0.20, 0.10],
            [0.45, 0.20, 0.35],
        ],
        "synthetic": True,
    }
    write_outputs(records, config)
    write_reproducibility(config)


if __name__ == "__main__":
    main()
