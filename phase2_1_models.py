from pathlib import Path
from typing import Callable

import numpy as np
import sympy as sp
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from phase2_models import (
    build_pysr,
    expression_complexity,
    fit_symbolic,
    predict_symbolic,
    symbolic_expression,
)


def build_configured_pysr(
    output_directory: Path,
    seed: int,
    iterations: int,
    timeout_seconds: int,
    parallelism: str = "serial",
    procs: int = 1,
):
    from pysr import PySRRegressor

    output_directory.mkdir(parents=True, exist_ok=True)
    parameters = dict(
        niterations=iterations,
        populations=6,
        ncycles_per_iteration=100,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "exp", "sqrt"],
        maxsize=25,
        maxdepth=8,
        timeout_in_seconds=timeout_seconds,
        parallelism=parallelism,
        random_state=seed,
        deterministic=True,
        verbosity=0,
        output_directory=str(output_directory),
    )
    if parallelism != "serial":
        parameters["procs"] = procs
    return PySRRegressor(**parameters)


def _tree_path(tree: DecisionTreeRegressor, node_id: int) -> list[int]:
    path = []
    while node_id != 0:
        parents = np.where(tree.tree_.children_left == node_id)[0]
        if parents.size == 0:
            parents = np.where(tree.tree_.children_right == node_id)[0]
        if parents.size == 0:
            break
        parent = int(parents[0])
        path.append(parent)
        node_id = parent
    return list(reversed(path))


def extract_paths(tree: DecisionTreeRegressor, feature_names: list[str]) -> dict:
    paths = {}
    structure = tree.tree_
    for leaf_id in np.where(structure.children_left == -1)[0]:
        path = []
        node_id = int(leaf_id)
        while node_id != 0:
            parents = np.where(structure.children_left == node_id)[0]
            direction = "<="
            if parents.size == 0:
                parents = np.where(structure.children_right == node_id)[0]
                direction = ">"
            if parents.size == 0:
                break
            parent = int(parents[0])
            feature_index = int(structure.feature[parent])
            path.append(
                {
                    "feature": feature_names[feature_index],
                    "threshold": float(structure.threshold[parent]),
                    "operator": direction,
                }
            )
            node_id = parent
        paths[int(leaf_id)] = list(reversed(path))
    return paths


def _local_error_split(
    X: np.ndarray,
    y: np.ndarray,
    min_samples_leaf: int,
) -> tuple[int, float]:
    best = None
    for feature_index in range(X.shape[1]):
        order = np.argsort(X[:, feature_index])
        values = X[order, feature_index]
        targets = y[order]
        for position in range(min_samples_leaf, len(X) - min_samples_leaf + 1):
            if values[position - 1] == values[position]:
                continue
            threshold = float((values[position - 1] + values[position]) / 2)
            left = order[:position]
            right = order[position:]
            left_model = LinearRegression().fit(X[left], y[left])
            right_model = LinearRegression().fit(X[right], y[right])
            error = (
                np.sum((y[left] - left_model.predict(X[left])) ** 2)
                + np.sum((y[right] - right_model.predict(X[right])) ** 2)
            )
            if best is None or error < best[0]:
                best = (error, feature_index, threshold)
    if best is None:
        return -1, float("nan")
    return int(best[1]), float(best[2])


def _local_error_tree(
    X: np.ndarray,
    y: np.ndarray,
    max_depth: int,
    min_samples_leaf: int,
) -> DecisionTreeRegressor:
    tree = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    tree.fit(X, y)
    structure = tree.tree_
    for node_id in range(structure.node_count):
        if structure.children_left[node_id] == -1:
            continue
        # apply() returns leaves only. Recompute membership after parent edits.
        indices = tree.decision_path(X)[:, node_id].nonzero()[0]
        feature_index, threshold = _local_error_split(
            X[indices],
            y[indices],
            min_samples_leaf,
        )
        if feature_index < 0:
            structure.children_left[node_id] = structure.children_right[node_id] = -1
            structure.feature[node_id] = structure.threshold[node_id] = -2
        else:
            structure.feature[node_id] = feature_index
            structure.threshold[node_id] = threshold
    return tree


def _prune_tree_by_validation(
    tree: DecisionTreeRegressor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    improvement_tolerance: float = 0.75,
) -> DecisionTreeRegressor:
    structure = tree.tree_
    decision_paths = tree.decision_path(X_val)
    train_paths = tree.decision_path(X_train)
    for node_id in range(structure.node_count - 1, -1, -1):
        if structure.children_left[node_id] == -1:
            continue
        left = int(structure.children_left[node_id])
        right = int(structure.children_right[node_id])
        node_mask = train_paths[:, node_id].toarray().ravel().astype(bool)
        left_mask = train_paths[:, left].toarray().ravel().astype(bool)
        right_mask = train_paths[:, right].toarray().ravel().astype(bool)
        if node_mask.sum() < 20 or left_mask.sum() < 10 or right_mask.sum() < 10:
            continue
        parent_model = LinearRegression().fit(
            X_train[node_mask],
            y_train[node_mask],
        )
        left_model = LinearRegression().fit(
            X_train[left_mask],
            y_train[left_mask],
        )
        right_model = LinearRegression().fit(
            X_train[right_mask],
            y_train[right_mask],
        )
        val_node_mask = decision_paths[:, node_id].toarray().ravel().astype(bool)
        val_left_mask = decision_paths[:, left].toarray().ravel().astype(bool)
        val_right_mask = decision_paths[:, right].toarray().ravel().astype(bool)
        if (
            val_node_mask.sum() == 0
            or val_left_mask.sum() == 0
            or val_right_mask.sum() == 0
        ):
            continue
        parent_error = np.mean(
            np.abs(
                y_val[val_node_mask]
                - parent_model.predict(X_val[val_node_mask])
            )
        )
        child_error = (
            np.mean(
                np.abs(
                    y_val[val_left_mask]
                    - left_model.predict(X_val[val_left_mask])
                )
            )
            * val_left_mask.sum()
            + np.mean(
                np.abs(
                    y_val[val_right_mask]
                    - right_model.predict(X_val[val_right_mask])
                )
            )
            * val_right_mask.sum()
        ) / max(val_node_mask.sum(), 1)
        if child_error > parent_error * (1 - improvement_tolerance):
            structure.children_left[node_id] = -1
            structure.children_right[node_id] = -1
            structure.feature[node_id] = -2
            structure.threshold[node_id] = -2
    return tree


def _round_constants(expression: sp.Expr, digits: int) -> sp.Expr:
    def replace_float(value):
        return sp.Float(round(float(value), digits), 12)

    rounded = expression.replace(
        lambda value: value.is_Float,
        replace_float,
    )
    return sp.simplify(rounded)


def postprocess_expression(
    expression: str,
    feature_names: list[str],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> str:
    try:
        parsed = sp.sympify(expression)
    except (sp.SympifyError, TypeError, ValueError):
        return expression
    original_fn = sp.lambdify(feature_names, parsed, "numpy")
    original_values = np.asarray(
        original_fn(*X_val.T),
        dtype=float,
    ).reshape(-1)
    original_error = float(np.mean(np.abs(y_val - original_values)))
    candidates = []
    for digits in [6, 5, 4, 3, 2, 1]:
        rounded = _round_constants(parsed, digits)
        try:
            rounded_fn = sp.lambdify(feature_names, rounded, "numpy")
            rounded_values = np.asarray(
                rounded_fn(*X_val.T),
                dtype=float,
            ).reshape(-1)
            rounded_error = float(
                np.mean(np.abs(y_val - rounded_values))
            )
        except (
            TypeError,
            ValueError,
            NameError,
            AttributeError,
            FloatingPointError,
            OverflowError,
        ):
            continue
        if rounded_error <= original_error + 1e-6:
            candidates.append(
                (
                    expression_complexity(str(rounded)),
                    rounded_error,
                    str(rounded),
                )
            )
    if not candidates:
        return str(sp.simplify(parsed))
    candidates.sort()
    return candidates[0][2]


class ExpressionModel:
    def __init__(
        self,
        expression: str,
        feature_names: list[str],
    ) -> None:
        self.expression = expression
        self.feature_names = feature_names
        self.fallback = None
        self.parsed = sp.sympify(expression)
        self.function = sp.lambdify(
            feature_names,
            self.parsed,
            "numpy",
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            values = np.asarray(self.function(*X.T), dtype=float)
        values = np.broadcast_to(values, (len(X),))
        if self.fallback is None:
            return values
        return np.where(np.isfinite(values), values, self.fallback)

    def sympy(self) -> sp.Expr:
        return self.parsed


def safe_expression_model(
    expression: str,
    feature_names: list[str],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
) -> ExpressionModel:
    try:
        model = ExpressionModel(expression, feature_names)
        train_predictions = model.predict(X_train)
        eval_predictions = model.predict(X_eval)
        if (
            np.isfinite(train_predictions).all()
            and np.isfinite(eval_predictions).all()
        ):
            # Freeze a guard before prediction, without inspecting test inputs.
            model.fallback = float(np.mean(y_train))
            return model
    except (
        sp.SympifyError,
        TypeError,
        ValueError,
        NameError,
        AttributeError,
        IndexError,
        FloatingPointError,
        OverflowError,
    ):
        pass
    linear = LinearRegression().fit(X_train, y_train)
    terms = [
        f"({float(coef)})*{feature}"
        for feature, coef in zip(feature_names, linear.coef_)
    ]
    expression = " + ".join(terms)
    expression += f" + ({float(linear.intercept_)})"
    return ExpressionModel(expression, feature_names)


class ConditionalSymbolicModel:
    def __init__(
        self,
        model_factory: Callable,
        seed: int,
        partition_method: str,
        max_depth: int = 2,
        min_samples_leaf: int = 20,
        tree_baseline: bool = False,
    ) -> None:
        self.tree_baseline = tree_baseline
        self.model_factory = model_factory
        self.seed = seed
        self.partition_method = partition_method
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.global_model = None
        self.tree = None
        self.leaf_models = {}
        self.feature_names = []
        self.selected_depth = 0
        self.use_global = True
        self.validation_error = None
        self.global_validation_error = None
        self.X_train = None
        self.X_val = None
        self.y_val = None
        self.leaf_validation_errors = {}
        self.discovered_expressions = []
        self.discovered_rules = []
        self.rule_complexity = 0
        self.exported_logic = None

    def _partition_target(
        self,
        X: np.ndarray,
        y: np.ndarray,
        global_model,
    ) -> np.ndarray:
        predictions = predict_symbolic(global_model, X)
        residual = y - predictions
        if self.partition_method == "standard":
            return y
        if self.partition_method == "absolute_residual":
            return np.abs(residual)
        if self.partition_method == "signed_residual":
            return residual
        if self.partition_method == "local_error":
            return y
        raise ValueError(f"Unknown partition method: {self.partition_method}")

    def _fit_tree(
        self,
        X: np.ndarray,
        y: np.ndarray,
        depth: int,
        global_model,
    ) -> DecisionTreeRegressor:
        target = self._partition_target(X, y, global_model)
        if self.partition_method == "local_error":
            return _local_error_tree(
                X,
                target,
                depth,
                self.min_samples_leaf,
            )
        tree = DecisionTreeRegressor(
            max_depth=depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.seed,
        )
        tree.fit(X, target)
        return tree

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: list[str],
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "ConditionalSymbolicModel":
        self.feature_names = feature_names
        self.X_train = X_train
        self.X_val = X_val
        self.y_val = y_val
        self.global_model = self.model_factory()
        fit_symbolic(
            self.global_model,
            X_train,
            y_train,
            feature_names,
        )
        global_expression = symbolic_expression(self.global_model) if self.max_depth == 0 else postprocess_expression(
            symbolic_expression(self.global_model),
            feature_names,
            X_val,
            y_val,
        )
        self.global_model = safe_expression_model(
            global_expression,
            feature_names,
            X_train,
            y_train,
            X_val,
        )
        global_val = predict_symbolic(self.global_model, X_val)
        self.global_validation_error = float(
            np.mean(np.abs(y_val - global_val))
        )

        candidate_depths = list(range(1, self.max_depth + 1))
        best = None
        candidate_errors = {}
        candidate_trees = {}
        for depth in candidate_depths:
            tree = self._fit_tree(
                X_train,
                y_train,
                depth,
                self.global_model,
            )
            leaf_ids = np.unique(tree.apply(X_train))
            if len(leaf_ids) < 2:
                continue
            local_models = {}
            for leaf_id in leaf_ids:
                indices = np.where(tree.apply(X_train) == leaf_id)[0]
                if indices.size < self.min_samples_leaf:
                    continue
                local = LinearRegression().fit(
                    X_train[indices],
                    y_train[indices],
                )
                local_models[int(leaf_id)] = local
            val_predictions = np.empty(X_val.shape[0], dtype=float)
            for leaf_id in np.unique(tree.apply(X_val)):
                indices = np.where(tree.apply(X_val) == leaf_id)[0]
                local = local_models.get(int(leaf_id))
                if local is None:
                    val_predictions[indices] = predict_symbolic(
                        self.global_model,
                        X_val[indices],
                    )
                else:
                    val_predictions[indices] = local.predict(X_val[indices])
            validation_error = float(
                np.mean(np.abs(y_val - val_predictions))
            )
            score = (validation_error, depth)
            candidate_errors[depth] = validation_error
            candidate_trees[depth] = tree
            if best is None or score < best[0]:
                best = (score, tree)

        if best is None:
            self.use_global = True
            self.validation_error = self.global_validation_error
            self._build_export()
            return self

        selected_depth = int(best[0][1])
        for depth in range(selected_depth - 1, 0, -1):
            if (
                depth in candidate_errors
                and candidate_errors[selected_depth]
                > 0.80 * candidate_errors[depth]
            ):
                selected_depth = depth
        self.selected_depth = selected_depth
        self.tree = candidate_trees[selected_depth]
        self.tree = self.tree if self.tree_baseline else _prune_tree_by_validation(
            self.tree,
            X_train,
            y_train,
            X_val,
            y_val,
        )
        paths = extract_paths(self.tree, feature_names)
        for leaf_id in np.unique(self.tree.apply(X_train)):
            indices = np.where(self.tree.apply(X_train) == leaf_id)[0]
            if indices.size < self.min_samples_leaf:
                continue
            model = self.model_factory()
            fit_symbolic(
                model,
                X_train[indices],
                y_train[indices],
                feature_names,
            )
            val_indices = np.where(self.tree.apply(X_val) == leaf_id)[0]
            if val_indices.size:
                processed = postprocess_expression(
                    symbolic_expression(model),
                    feature_names,
                    X_val[val_indices],
                    y_val[val_indices],
                )
            else:
                processed = symbolic_expression(model)
            self.leaf_models[int(leaf_id)] = safe_expression_model(
                processed,
                feature_names,
                X_train[indices],
                y_train[indices],
                X_val[val_indices] if val_indices.size else X_train[indices],
            )

        partition_val = self._predict_partition(X_val)
        self.validation_error = float(
            np.mean(np.abs(y_val - partition_val))
        )
        for leaf_id in self.leaf_models:
            indices = np.where(self.tree.apply(X_val) == leaf_id)[0]
            if indices.size == 0:
                self.leaf_validation_errors[leaf_id] = None
                continue
            predicted = predict_symbolic(
                self.leaf_models[leaf_id],
                X_val[indices],
            )
            self.leaf_validation_errors[leaf_id] = float(
                np.mean(np.abs(y_val[indices] - predicted))
            )
        self.use_global = (
            not self.tree_baseline and self.global_validation_error <= self.validation_error
        )
        unique_rules = {}
        for path in paths.values():
            for rule in path:
                key = (
                    rule["feature"],
                    round(rule["threshold"], 12),
                    rule["operator"],
                )
                unique_rules[key] = rule
        self.discovered_rules = list(unique_rules.values())
        self.discovered_expressions = [
            symbolic_expression(model) for model in self.leaf_models.values()
        ]
        self.rule_complexity = (
            int(self.tree.tree_.node_count)
            + sum(
                expression_complexity(expression)
                for expression in self.discovered_expressions
            )
        )
        self._build_export()
        return self

    def _predict_partition(self, X: np.ndarray) -> np.ndarray:
        predictions = np.empty(X.shape[0], dtype=float)
        for leaf_id in np.unique(self.tree.apply(X)):
            indices = np.where(self.tree.apply(X) == leaf_id)[0]
            model = self.leaf_models.get(int(leaf_id))
            if model is None:
                predictions[indices] = predict_symbolic(
                    self.global_model,
                    X[indices],
                )
            else:
                predictions[indices] = predict_symbolic(model, X[indices])
        return predictions

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.use_global:
            return predict_symbolic(self.global_model, X)
        return self._predict_partition(X)

    def _build_export(self) -> None:
        if self.use_global:
            self.validation_error = self.global_validation_error
            self.discovered_rules = []
            self.discovered_expressions = [symbolic_expression(self.global_model)]
            self.rule_complexity = expression_complexity(self.discovered_expressions[0])
            self.exported_logic = {
                "selected": "global",
                "global_expression": symbolic_expression(self.global_model),
                "nonfinite_fallback": getattr(self.global_model, "fallback", None),
                "validation_error": self.global_validation_error,
                "leaves": [],
            }
            return
        paths = extract_paths(self.tree, self.feature_names)
        leaves = []
        for leaf_id in np.unique(self.tree.apply(self.X_train)):
            model = self.leaf_models.get(int(leaf_id), self.global_model)
            indices = np.where(self.tree.apply(self.X_train) == leaf_id)[0]
            leaves.append(
                {
                    "leaf_id": int(leaf_id),
                    "decision_path": paths[int(leaf_id)],
                    "expression": symbolic_expression(model),
                    "nonfinite_fallback": getattr(model, "fallback", None),
                    "training_observations": int(indices.size),
                    "validation_error": self.leaf_validation_errors.get(
                        int(leaf_id)
                    ),
                }
            )
        self.exported_logic = {
            "selected": "partitioned",
            "validation_error": self.validation_error,
            "leaves": leaves,
        }

    def export_logic(self) -> dict:
        if self.exported_logic is None:
            raise RuntimeError("Fit the model before exporting logic.")
        return self.exported_logic

    def predict_from_export(self, X: np.ndarray) -> np.ndarray:
        from exported_logic import ExportedLogicModel
        return ExportedLogicModel(self.feature_names, self.export_logic()).predict(X)
