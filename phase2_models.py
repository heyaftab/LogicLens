from pathlib import Path
from typing import Callable

import numpy as np
import sympy as sp
from sklearn.tree import DecisionTreeRegressor


def build_pysr(
    output_directory: Path,
    seed: int,
) :
    from pysr import PySRRegressor

    output_directory.mkdir(parents=True, exist_ok=True)
    return PySRRegressor(
        niterations=4,
        populations=4,
        ncycles_per_iteration=50,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "exp", "sqrt"],
        maxsize=20,
        maxdepth=8,
        timeout_in_seconds=10,
        parallelism="serial",
        random_state=seed,
        deterministic=True,
        verbosity=0,
        output_directory=str(output_directory),
    )


def fit_symbolic(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
) -> None:
    model.fit(X, y, variable_names=feature_names)


def predict_symbolic(model, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float).reshape(-1)


def symbolic_expression(model) -> str:
    return str(model.sympy())


def expression_complexity(expression: str) -> int:
    if not expression:
        return 0
    try:
        parsed = sp.sympify(expression, locals={"arcsin": sp.asin})
    except (sp.SympifyError, TypeError, ValueError):
        return 0
    return int(sp.count_ops(parsed))


def extract_tree_rules(
    tree: DecisionTreeRegressor,
    feature_names: list[str],
) -> list[dict]:
    rules = []
    structure = tree.tree_
    for node_id in range(structure.node_count):
        feature_index = int(structure.feature[node_id])
        if feature_index == -2:
            continue
        threshold = float(structure.threshold[node_id])
        rules.append(
            {
                "feature": feature_names[feature_index],
                "threshold": threshold,
                "operator": "<=",
            }
        )
    return rules


def extract_forest_rules(
    forest,
    feature_names: list[str],
) -> list[dict]:
    rules = []
    for estimator in forest.estimators_:
        rules.extend(extract_tree_rules(estimator, feature_names))
    return rules


class DecisionTreePartitionSR:
    def __init__(
        self,
        model_factory: Callable,
        seed: int,
        max_depth: int = 2,
    ) -> None:
        self.model_factory = model_factory
        self.seed = seed
        self.max_depth = max_depth
        self.tree = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=20,
            random_state=seed,
        )
        self.global_model = None
        self.leaf_models = {}
        self.feature_names = []
        self.discovered_rules = []
        self.discovered_expressions = []
        self.rule_complexity = 0
        self.use_leaf_models = True

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: list[str],
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "DecisionTreePartitionSR":
        self.feature_names = feature_names
        self.global_model = self.model_factory()
        fit_symbolic(
            self.global_model,
            X_train,
            y_train,
            feature_names,
        )
        self.tree.fit(X_train, y_train)
        self.discovered_rules = extract_tree_rules(self.tree, feature_names)
        for leaf_id in np.unique(self.tree.apply(X_train)):
            indices = np.where(self.tree.apply(X_train) == leaf_id)[0]
            if indices.size < 20:
                continue
            model = self.model_factory()
            fit_symbolic(
                model,
                X_train[indices],
                y_train[indices],
                feature_names,
            )
            self.leaf_models[int(leaf_id)] = model

        leaf_predictions = self._predict_leaf(X_val)
        global_predictions = predict_symbolic(self.global_model, X_val)
        leaf_mae = float(np.mean(np.abs(y_val - leaf_predictions)))
        global_mae = float(np.mean(np.abs(y_val - global_predictions)))
        self.use_leaf_models = leaf_mae <= global_mae

        self.discovered_expressions = [
            symbolic_expression(model) for model in self.leaf_models.values()
        ]
        self.rule_complexity = int(self.tree.tree_.node_count) + sum(
            expression_complexity(expression)
            for expression in self.discovered_expressions
        )
        return self

    def _predict_leaf(self, X: np.ndarray) -> np.ndarray:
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
        if self.use_leaf_models:
            return self._predict_leaf(X)
        return predict_symbolic(self.global_model, X)


class ResidualAwareHybrid:
    def __init__(
        self,
        model_factory: Callable,
        seed: int,
        max_depth: int = 2,
    ) -> None:
        self.model_factory = model_factory
        self.seed = seed
        self.max_depth = max_depth
        self.global_model = None
        self.residual_tree = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=20,
            random_state=seed,
        )
        self.leaf_models = {}
        self.feature_names = []
        self.discovered_rules = []
        self.discovered_expressions = []
        self.rule_complexity = 0
        self.use_hybrid = True

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: list[str],
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "ResidualAwareHybrid":
        self.feature_names = feature_names
        self.global_model = self.model_factory()
        fit_symbolic(
            self.global_model,
            X_train,
            y_train,
            feature_names,
        )
        global_train = predict_symbolic(self.global_model, X_train)
        residual = np.abs(y_train - global_train)
        self.residual_tree.fit(X_train, residual)
        self.discovered_rules = extract_tree_rules(
            self.residual_tree,
            feature_names,
        )
        for leaf_id in np.unique(self.residual_tree.apply(X_train)):
            indices = np.where(self.residual_tree.apply(X_train) == leaf_id)[0]
            if indices.size < 20:
                continue
            model = self.model_factory()
            fit_symbolic(
                model,
                X_train[indices],
                y_train[indices],
                feature_names,
            )
            self.leaf_models[int(leaf_id)] = model

        hybrid_predictions = self._predict_hybrid(X_val)
        global_predictions = predict_symbolic(self.global_model, X_val)
        hybrid_mae = float(np.mean(np.abs(y_val - hybrid_predictions)))
        global_mae = float(np.mean(np.abs(y_val - global_predictions)))
        self.use_hybrid = hybrid_mae <= global_mae

        self.discovered_expressions = [
            symbolic_expression(model) for model in self.leaf_models.values()
        ]
        self.rule_complexity = int(self.residual_tree.tree_.node_count) + sum(
            expression_complexity(expression)
            for expression in self.discovered_expressions
        )
        return self

    def _predict_hybrid(self, X: np.ndarray) -> np.ndarray:
        predictions = np.empty(X.shape[0], dtype=float)
        for leaf_id in np.unique(self.residual_tree.apply(X)):
            indices = np.where(self.residual_tree.apply(X) == leaf_id)[0]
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
        if self.use_hybrid:
            return self._predict_hybrid(X)
        return predict_symbolic(self.global_model, X)
