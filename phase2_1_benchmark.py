import argparse
import itertools
import json
import platform
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from sklearn.model_selection import train_test_split

from business_engines import generate_observations, get_engine
from phase1_benchmark import (
    compute_metrics,
    julia_version,
    package_versions,
)
from phase2_models import (
    expression_complexity,
    fit_symbolic,
    predict_symbolic,
    symbolic_expression,
)
from phase2_1_models import (
    ConditionalSymbolicModel,
    build_configured_pysr,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "phase2_1"
MODELS_DIR = ROOT / "models" / "phase2_1"
REPORTS_DIR = ROOT / "reports"

PARTITION_METHODS = [
    "standard",
    "absolute_residual",
    "signed_residual",
    "local_error",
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


def exact_equivalence(discovered: str, truth: str) -> bool:
    try:
        discovered_expr = sp.sympify(discovered)
        truth_expr = sp.sympify(truth)
        return sp.simplify(discovered_expr - truth_expr) == 0
    except (sp.SympifyError, TypeError, ValueError):
        return False


def approximate_equivalence(
    discovered: str,
    truth: str,
    feature_names: list[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    relative_tolerance: float = 1e-3,
    absolute_tolerance: float = 1e-6,
) -> dict:
    try:
        discovered_expr = sp.sympify(discovered)
        truth_expr = sp.sympify(truth)
        discovered_fn = sp.lambdify(feature_names, discovered_expr, "numpy")
        truth_fn = sp.lambdify(feature_names, truth_expr, "numpy")
        discovered_values = np.asarray(
            discovered_fn(*X_test.T),
            dtype=float,
        ).reshape(-1)
        truth_values = np.asarray(
            truth_fn(*X_test.T),
            dtype=float,
        ).reshape(-1)
        error = np.abs(discovered_values - truth_values)
        scale = np.maximum(np.abs(truth_values), 1.0)
        relative_error = error / scale
        equivalent = bool(
            np.max(error) <= absolute_tolerance
            or np.max(relative_error) <= relative_tolerance
        )
        return {
            "approximate_equivalent": equivalent,
            "independent_numerical_mae": float(np.mean(error)),
            "independent_numerical_max_abs_error": float(np.max(error)),
            "independent_numerical_max_relative_error": float(
                np.max(relative_error)
            ),
            "relative_tolerance": relative_tolerance,
            "absolute_tolerance": absolute_tolerance,
        }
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
        return {
            "approximate_equivalent": False,
            "independent_numerical_mae": None,
            "independent_numerical_max_abs_error": None,
            "independent_numerical_max_relative_error": None,
            "relative_tolerance": relative_tolerance,
            "absolute_tolerance": absolute_tolerance,
            "verification_error": f"{type(error).__name__}: {error}",
        }


def threshold_metrics(
    discovered_rules: list[dict],
    truth_thresholds: list[dict],
    engine,
) -> dict:
    truth_by_feature = {}
    for truth in truth_thresholds:
        truth_by_feature.setdefault(truth["feature"], []).append(
            float(truth["value"])
        )
    matched_truth = set()
    false_positive = 0
    unique_rules = {}
    for rule in discovered_rules:
        key = (
            rule["feature"],
            round(float(rule["threshold"]), 6),
        )
        unique_rules[key] = rule
    for rule in unique_rules.values():
        feature = rule["feature"]
        threshold = float(rule["threshold"])
        candidates = truth_by_feature.get(feature, [])
        low, high, _ = engine.domains[feature]
        tolerance = max(0.01 * (high - low), 0.01 * abs(threshold), 1e-6)
        match = None
        for truth_index, truth_value in enumerate(candidates):
            key = (feature, truth_index)
            if key not in matched_truth and abs(threshold - truth_value) <= tolerance:
                match = key
                break
        if match is None:
            false_positive += 1
        else:
            matched_truth.add(match)
    tp = len(matched_truth)
    fp = false_positive
    fn = len(truth_thresholds) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "threshold_precision": precision,
        "threshold_recall": recall,
        "threshold_f1": f1,
        "false_positive_threshold_count": fp,
        "thresholds_matched": tp,
        "truth_threshold_count": len(truth_thresholds),
        "discovered_threshold_count": len(discovered_rules),
    }


def expression_for_leaf(
    exported_logic: dict,
    leaf_id: int,
) -> str:
    for leaf in exported_logic["leaves"]:
        if leaf["leaf_id"] == leaf_id:
            return leaf["expression"]
    return ""


def condition_mask(
    condition: str,
    feature_names: list[str],
    X: np.ndarray,
) -> np.ndarray:
    if condition.strip().lower() == "otherwise":
        return np.ones(X.shape[0], dtype=bool)
    mask = np.ones(X.shape[0], dtype=bool)
    clauses = re.split(r"\s+and\s+", condition.strip(), flags=re.I)
    for clause in clauses:
        match = re.match(
            r"([A-Za-z_]\w*)\s*(<=|>=|=|>|<)\s*(-?\d+(?:\.\d+)?)",
            clause,
        )
        if match is None:
            raise ValueError(f"Unsupported condition clause: {clause}")
        feature, operator, value_text = match.groups()
        values = X[:, feature_names.index(feature)]
        value = float(value_text)
        if operator == "<=":
            mask &= values <= value
        elif operator == ">=":
            mask &= values >= value
        elif operator == "=":
            mask &= values == value
        elif operator == ">":
            mask &= values > value
        else:
            mask &= values < value
    return mask


def ground_truth_branch_masks(
    engine,
    X: np.ndarray,
) -> list[np.ndarray]:
    masks = []
    previous = np.zeros(X.shape[0], dtype=bool)
    for condition in engine.truth_branch_conditions:
        if condition.strip().lower() == "otherwise":
            mask = ~previous
        else:
            mask = condition_mask(
                condition,
                engine.feature_names,
                X,
            ) & ~previous
        masks.append(mask)
        previous |= mask
    return masks


def evaluate_branch_recovery(
    exported_logic: dict,
    engine,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    exact_matched = set()
    approximate_matched = set()
    independent = 0
    branch_count = len(engine.truth_branch_expressions)
    feature_names = engine.feature_names
    truth_masks = ground_truth_branch_masks(engine, X_test)
    for leaf in exported_logic["leaves"]:
        expression = leaf["expression"]
        mask = np.ones(X_test.shape[0], dtype=bool)
        for rule in leaf["decision_path"]:
            values = X_test[:, feature_names.index(rule["feature"])]
            if rule["operator"] == "<=":
                mask &= values <= rule["threshold"]
            else:
                mask &= values > rule["threshold"]
        if mask.sum() == 0:
            continue
        branch_values = y_test[mask]
        branch_X = X_test[mask]
        for truth_index, truth in enumerate(
            engine.truth_branch_expressions
        ):
            truth_mask = truth_masks[truth_index]
            overlap = np.logical_and(mask, truth_mask).sum()
            union = np.logical_or(mask, truth_mask).sum()
            iou = overlap / union if union else 1.0
            if iou < 0.95:
                continue
            if exact_equivalence(expression, truth):
                exact_matched.add(truth_index)
                break
            result = approximate_equivalence(
                expression,
                truth,
                feature_names,
                branch_X,
                branch_values,
            )
            if result["approximate_equivalent"]:
                approximate_matched.add(truth_index)
                break
        independent += int(mask.sum())
    return {
        "exact_branch_recovery_fraction": len(exact_matched) / branch_count,
        "approximate_branch_recovery_fraction": (
            len(approximate_matched) / branch_count
        ),
        "independent_validation_observations": independent,
        "branch_count": branch_count,
        "branch_coverage_fraction": (
            sum(mask.any() for mask in truth_masks) / branch_count
        ),
    }


def _model_factory(
    output_directory: Path,
    seed: int,
    iterations: int,
    timeout_seconds: int,
    counter,
):
    return build_configured_pysr(
        output_directory / f"symbolic_{next(counter)}",
        seed,
        iterations,
        timeout_seconds,
    )


def evaluate_standard_pysr(
    engine,
    seed: int,
    observation_budget: int,
    iterations: int,
    timeout_seconds: int,
) -> dict:
    X_train, X_val, X_test, y_train, y_val, y_test = make_split(
        engine,
        seed,
        observation_budget,
    )
    output_directory = (
        MODELS_DIR / "budget_sweep" / engine.name / f"seed_{seed}"
    )
    model = build_configured_pysr(
        output_directory,
        seed,
        iterations,
        timeout_seconds,
    )
    started = time.perf_counter()
    fit_symbolic(model, X_train, y_train, engine.feature_names)
    training_seconds = time.perf_counter() - started
    expression = symbolic_expression(model)
    predictions = predict_symbolic(model, X_test)
    metrics = compute_metrics(y_test, predictions)
    truth = engine.truth_branch_expressions[0]
    exact = exact_equivalence(expression, truth)
    approximate = approximate_equivalence(
        expression,
        truth,
        engine.feature_names,
        X_test,
        y_test,
    )
    return {
        "engine": engine.name,
        "model": "standard_pysr",
        "seed": seed,
        "status": "completed",
        "observation_budget": observation_budget,
        "pysr_iterations": iterations,
        "timeout_seconds": timeout_seconds,
        "train_samples": int(y_train.size),
        "validation_samples": int(y_val.size),
        "test_samples": int(y_test.size),
        "training_seconds": training_seconds,
        "discovered_expression": expression,
        "expression_complexity": expression_complexity(expression),
        "exact_equivalent": exact,
        "approximate_equivalent": approximate["approximate_equivalent"],
        "independent_numerical_mae": approximate[
            "independent_numerical_mae"
        ],
        "independent_numerical_max_abs_error": approximate[
            "independent_numerical_max_abs_error"
        ],
        "relative_tolerance": approximate["relative_tolerance"],
        "absolute_tolerance": approximate["absolute_tolerance"],
        **metrics,
    }


def evaluate_partition(
    engine,
    seed: int,
    observation_budget: int,
    iterations: int,
    timeout_seconds: int,
    partition_method: str,
) -> dict:
    X_train, X_val, X_test, y_train, y_val, y_test = make_split(
        engine,
        seed,
        observation_budget,
    )
    output_directory = (
        MODELS_DIR
        / "partition_comparison"
        / engine.name
        / partition_method
        / f"seed_{seed}"
    )
    counter = itertools.count()

    def model_factory():
        return _model_factory(
            output_directory,
            seed,
            iterations,
            timeout_seconds,
            counter,
        )

    model = ConditionalSymbolicModel(
        model_factory=model_factory,
        seed=seed,
        partition_method=partition_method,
        max_depth=2,
        min_samples_leaf=max(10, observation_budget // 20),
    )
    started = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        engine.feature_names,
        X_val,
        y_val,
    )
    training_seconds = time.perf_counter() - started
    predictions = model.predict(X_test)
    exported = model.export_logic()
    exported_predictions = model.predict_from_export(X_test)
    if not np.allclose(predictions, exported_predictions, rtol=1e-8, atol=1e-8):
        raise ValueError("Exported logic does not reproduce model predictions.")
    metrics = compute_metrics(y_test, predictions)
    threshold = threshold_metrics(
        model.discovered_rules,
        engine.truth_thresholds,
        engine,
    )
    branch = evaluate_branch_recovery(
        exported,
        engine,
        X_test,
        y_test,
    )
    return {
        "engine": engine.name,
        "model": partition_method,
        "seed": seed,
        "status": "completed",
        "observation_budget": observation_budget,
        "pysr_iterations": iterations,
        "timeout_seconds": timeout_seconds,
        "train_samples": int(y_train.size),
        "validation_samples": int(y_val.size),
        "test_samples": int(y_test.size),
        "training_seconds": training_seconds,
        "selected": exported["selected"],
        "global_validation_error": model.global_validation_error,
        "validation_error": model.validation_error,
        "exported_logic": exported,
        "discovered_expressions": model.discovered_expressions,
        "discovered_rules": model.discovered_rules,
        "expression_complexity": sum(
            expression_complexity(expression)
            for expression in model.discovered_expressions
        ),
        "rule_complexity": model.rule_complexity,
        **threshold,
        **branch,
        **metrics,
    }


def run_budget_sweep() -> list[dict]:
    records = []
    engine = get_engine("simple_two_branch")
    for budget, iterations, seed in itertools.product(
        [200, 500, 1000, 2000],
        [4, 20, 50, 100],
        [42, 43, 44],
    ):
        timeout = 30 if iterations <= 20 else 60
        records.append(
            evaluate_standard_pysr(
                engine,
                seed,
                budget,
                iterations,
                timeout,
            )
        )
    return records


def run_partition_comparison() -> list[dict]:
    records = []
    engine = get_engine("simple_two_branch")
    for method, seed in itertools.product(PARTITION_METHODS, [42, 43, 44]):
        records.append(
            evaluate_partition(
                engine,
                seed,
                observation_budget=500,
                iterations=20,
                timeout_seconds=30,
                partition_method=method,
            )
        )
    return records


def run_high_search_partition() -> list[dict]:
    records = []
    engine = get_engine("simple_two_branch")
    for method, iterations, seed in itertools.product(
        ["absolute_residual", "signed_residual"],
        [50, 100],
        [42, 43, 44],
    ):
        records.append(
            evaluate_partition(
                engine,
                seed,
                observation_budget=500,
                iterations=iterations,
                timeout_seconds=60,
                partition_method=method,
            )
        )
    return records


def run_representative() -> list[dict]:
    records = []
    for engine_name in ["shipping_tiers", "service_fee"]:
        engine = get_engine(engine_name)
        for seed in [42, 43, 44]:
            records.append(
                evaluate_partition(
                    engine,
                    seed,
                    observation_budget=1000,
                    iterations=50,
                    timeout_seconds=60,
                    partition_method="absolute_residual",
                )
            )
    return records


def write_outputs(records: list[dict], config: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    for column in [
        "exact_branch_recovery_fraction",
        "approximate_branch_recovery_fraction",
        "threshold_precision",
        "threshold_recall",
        "threshold_f1",
        "exact_equivalent",
        "approximate_equivalent",
    ]:
        if column not in results:
            results[column] = 0.0
    if "exact_equivalent" in results:
        results["exact_branch_recovery_fraction"] = results[
            "exact_branch_recovery_fraction"
        ].where(
            results["exact_branch_recovery_fraction"].notna(),
            results["exact_equivalent"],
        )
        results["approximate_branch_recovery_fraction"] = results[
            "approximate_branch_recovery_fraction"
        ].where(
            results["approximate_branch_recovery_fraction"].notna(),
            results["approximate_equivalent"],
        )
    for column in [
        "exact_branch_recovery_fraction",
        "approximate_branch_recovery_fraction",
        "threshold_precision",
        "threshold_recall",
        "threshold_f1",
    ]:
        results[column] = pd.to_numeric(results[column], errors="coerce")
    results.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)
    (RESULTS_DIR / "experiment_results.json").write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )
    completed = results[results["status"] == "completed"].copy()
    if not completed.empty:
        summary = (
            completed.groupby(["engine", "model"], as_index=False)
            .agg(
                runs=("seed", "count"),
                mean_mae=("mae", "mean"),
                mean_normalized_mae=("normalized_mae", "mean"),
                mean_rmse=("rmse", "mean"),
                mean_normalized_rmse=("normalized_rmse", "mean"),
                mean_r2=("r2", "mean"),
                mean_training_seconds=("training_seconds", "mean"),
                exact_equivalent=("exact_equivalent", "mean"),
                approximate_equivalent=("approximate_equivalent", "mean"),
                exact_branch_recovery=("exact_branch_recovery_fraction", "mean"),
                approximate_branch_recovery=(
                    "approximate_branch_recovery_fraction",
                    "mean",
                ),
                threshold_precision=("threshold_precision", "mean"),
                threshold_recall=("threshold_recall", "mean"),
                threshold_f1=("threshold_f1", "mean"),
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
        ("approximate_branch_recovery_fraction", "Approximate branch recovery"),
        ("threshold_f1", "Threshold F1"),
        ("training_seconds", "Training time"),
    ]:
        if metric not in completed:
            continue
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
        figure.tight_layout()
        figure.savefig(RESULTS_DIR / f"{metric}_by_engine.png", dpi=150)
        plt.close(figure)


def generate_report(records: list[dict], config: dict) -> None:
    results = pd.DataFrame(records)
    completed = results[results["status"] == "completed"].copy()
    completed["exact_branch_recovery_fraction"] = completed.get(
        "exact_branch_recovery_fraction",
        pd.Series(index=completed.index, dtype=float),
    ).fillna(completed.get("exact_equivalent", False)).fillna(0.0)
    completed["approximate_branch_recovery_fraction"] = completed.get(
        "approximate_branch_recovery_fraction",
        pd.Series(index=completed.index, dtype=float),
    ).fillna(
        completed.get("approximate_equivalent", False)
    ).fillna(0.0)
    if "threshold_f1" not in completed:
        completed["threshold_f1"] = 0.0
    else:
        completed["threshold_f1"] = completed["threshold_f1"].fillna(0.0)
    for column in [
        "exact_branch_recovery_fraction",
        "approximate_branch_recovery_fraction",
        "threshold_f1",
    ]:
        if column not in completed:
            completed[column] = 0.0
    failed = results[results["status"] == "failed"]
    lines = [
        "# LogicLens Phase 2.1 Research Report",
        "",
        "## Scope",
        "",
        "- Separate Phase 2.1 results; previous Phase 2 evidence is preserved.",
        f"- {len(records)} completed experiment records",
        f"- {completed['engine'].nunique() if not completed.empty else 0} engines",
        f"- Budgets: {config['observation_budgets']}",
        f"- Iterations: {config['pysr_iterations']}",
        f"- Seeds: {config['seeds']}",
        "",
        "## Actual results",
        "",
    ]
    if completed.empty:
        lines.append("No experiments completed.")
    else:
        lines.append(
            "| Model | Runs | Mean R² | Exact branch recovery | "
            "Approx. branch recovery | Threshold F1 | Mean fit time |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        summary = completed.groupby("model", as_index=False).agg(
            runs=("seed", "count"),
            r2=("r2", "mean"),
            exact=("exact_branch_recovery_fraction", "mean"),
            approximate=("approximate_branch_recovery_fraction", "mean"),
            threshold_f1=("threshold_f1", "mean"),
            time=("training_seconds", "mean"),
        )
        for row in summary.itertuples(index=False):
            lines.append(
                f"| {row.model} | {row.runs} | {row.r2:.6g} | "
                f"{row.exact:.4f} | {row.approximate:.4f} | "
                f"{row.threshold_f1:.4f} | {row.time:.3f} |"
            )

        signed = completed[
            (completed["engine"] == "simple_two_branch")
            & (completed["model"] == "signed_residual")
            & (completed["pysr_iterations"] == 100)
        ]
        if not signed.empty:
            lines.extend(
                [
                    "",
                    "## Two-branch seed variability",
                    "",
                    "| Seed | R² | Exact branch recovery | Threshold precision | "
                    "Threshold recall | Threshold F1 | False positives | "
                    "Fit time (s) |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for row in signed.sort_values("seed").itertuples(index=False):
                lines.append(
                    f"| {row.seed} | {row.r2:.6g} | "
                    f"{row.exact_branch_recovery_fraction:.4f} | "
                    f"{row.threshold_precision:.4f} | "
                    f"{row.threshold_recall:.4f} | "
                    f"{row.threshold_f1:.4f} | "
                    f"{row.false_positive_threshold_count:.0f} | "
                    f"{row.training_seconds:.3f} |"
                )

        budget = completed[
            (completed["engine"] == "simple_two_branch")
            & (completed["model"] == "standard_pysr")
        ]
        if not budget.empty:
            lines.extend(
                [
                    "",
                    "## Standard PySR budget diagnosis",
                    "",
                    "| Budget | Iterations | Mean R² | Exact recovery | "
                    "Mean fit time (s) |",
                    "| ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            budget_summary = budget.groupby(
                ["observation_budget", "pysr_iterations"],
                as_index=False,
            ).agg(
                r2=("r2", "mean"),
                exact=("exact_equivalent", "mean"),
                time=("training_seconds", "mean"),
            )
            for row in budget_summary.itertuples(index=False):
                lines.append(
                    f"| {row.observation_budget} | {row.pysr_iterations} | "
                    f"{row.r2:.6g} | {row.exact:.4f} | {row.time:.3f} |"
                )

        representative = completed[
            completed["engine"].isin(["shipping_tiers", "service_fee"])
        ]
        if not representative.empty:
            lines.extend(
                [
                    "",
                    "## Representative medium and complex engines",
                    "",
                    "| Engine | Runs | Mean R² | Exact branch recovery | "
                    "Threshold recall | Mean fit time (s) |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            representative_summary = representative.groupby(
                "engine",
                as_index=False,
            ).agg(
                runs=("seed", "count"),
                r2=("r2", "mean"),
                exact=("exact_branch_recovery_fraction", "mean"),
                recall=("threshold_recall", "mean"),
                time=("training_seconds", "mean"),
            )
            for row in representative_summary.itertuples(index=False):
                lines.append(
                    f"| {row.engine} | {row.runs} | {row.r2:.6g} | "
                    f"{row.exact:.4f} | {row.recall:.4f} | "
                    f"{row.time:.3f} |"
                )

    lines.extend(["", "## Failed experiments", ""])
    if failed.empty:
        lines.append("None.")
    else:
        for row in failed.itertuples(index=False):
            lines.append(
                f"- {row.engine} / {row.model} / seed {row.seed}: {row.error}"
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
            "- Exact equivalence uses SymPy simplification.",
            "- Approximate equivalence uses independent test-row numerical "
            "validation with 1e-3 relative and 1e-6 absolute tolerance.",
            "- Threshold metrics use feature-scale tolerance and count false "
            "positive thresholds.",
            "- Exported logic is checked against original model predictions.",
            "",
            "## Limitations",
            "",
            "- CPU-compatible search limits remain intentionally finite.",
            "- Approximate equivalence is not presented as exact recovery.",
            "- The simple engine is the primary diagnosis target.",
            "",
        ]
    )
    (REPORTS_DIR / "phase2_1_report.md").write_text(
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
        description="Run LogicLens Phase 2.1 reconstruction optimization."
    )
    parser.add_argument(
        "--mode",
        choices=[
            "budget_sweep",
            "partition_comparison",
            "partition_high_search",
            "representative",
            "all",
        ],
        default="all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = []
    if args.mode in ("budget_sweep", "all"):
        records.extend(run_budget_sweep())
    if args.mode in ("partition_comparison", "all"):
        records.extend(run_partition_comparison())
    if args.mode in ("partition_high_search", "all"):
        records.extend(run_high_search_partition())
    if args.mode in ("representative", "all"):
        records.extend(run_representative())
    config = {
        "seeds": [42, 43, 44],
        "observation_budgets": [200, 500, 1000, 2000],
        "pysr_iterations": [4, 20, 50, 100],
        "partition_methods": PARTITION_METHODS,
        "synthetic": True,
    }
    write_outputs(records, config)
    write_reproducibility(config)


if __name__ == "__main__":
    main()
