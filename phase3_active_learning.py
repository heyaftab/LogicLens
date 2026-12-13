from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor


STRATEGIES = [
    "random",
    "diversity",
    "query_by_committee",
    "boundary_aware",
    "hybrid",
]


@dataclass
class ActiveLearningConfig:
    initial_samples: int = 30
    batch_size: int = 10
    max_budget: int = 500
    validation_samples: int = 10
    committee_size: int = 5
    seed: int = 42


class BlackBoxEngine:
    def __init__(
        self,
        truth_function: Callable[[np.ndarray], np.ndarray],
        feature_names: list[str],
    ) -> None:
        self.truth_function = truth_function
        self.feature_names = feature_names
        self.query_count = 0

    def query(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        self.query_count += int(X.shape[0])
        return np.asarray(
            self.truth_function(X),
            dtype=float,
        ).reshape(-1)


def deterministic_initial_indices(
    candidate_count: int,
    initial_samples: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(
            candidate_count,
            size=min(initial_samples, candidate_count),
            replace=False,
        )
    )


def normalized_distance(
    X: np.ndarray,
    labeled_X: np.ndarray,
) -> np.ndarray:
    if labeled_X.size == 0:
        return np.ones(X.shape[0], dtype=float)
    scale = np.std(X, axis=0)
    scale[scale == 0] = 1.0
    normalized = (X - labeled_X.mean(axis=0)) / scale
    labeled = (labeled_X - labeled_X.mean(axis=0)) / scale
    distance = np.sqrt(
        np.sum(
            (normalized[:, None, :] - labeled[None, :, :]) ** 2,
            axis=2,
        )
    )
    return np.min(distance, axis=1)


def committee_uncertainty(
    committee: list[ExtraTreesRegressor],
    X: np.ndarray,
) -> np.ndarray:
    predictions = np.column_stack(
        [model.predict(X) for model in committee]
    )
    return np.std(predictions, axis=1)


def learned_boundary_distance(
    tree: DecisionTreeRegressor,
    feature_names: list[str],
    X: np.ndarray,
) -> np.ndarray:
    structure = tree.tree_
    thresholds = []
    for node_id in range(structure.node_count):
        feature_index = int(structure.feature[node_id])
        if feature_index == -2:
            continue
        thresholds.append(
            (
                feature_index,
                float(structure.threshold[node_id]),
            )
        )
    if not thresholds:
        return np.ones(X.shape[0], dtype=float)
    distances = []
    for feature_index, threshold in thresholds:
        distances.append(np.abs(X[:, feature_index] - threshold))
    return np.min(np.column_stack(distances), axis=1)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    low = float(np.min(scores))
    high = float(np.max(scores))
    if high <= low:
        return np.ones(scores.shape, dtype=float)
    return (scores - low) / (high - low)


class ActiveLearningEngine:
    def __init__(
        self,
        candidate_X: np.ndarray,
        black_box: BlackBoxEngine,
        feature_names: list[str],
        config: ActiveLearningConfig,
        strategy: str,
        initial_indices: np.ndarray,
        validation_X: np.ndarray,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.candidate_X = np.asarray(candidate_X, dtype=float)
        self.black_box = black_box
        self.feature_names = feature_names
        self.config = config
        self.strategy = strategy
        self.initial_indices = np.asarray(initial_indices, dtype=int)
        self.validation_X = np.asarray(validation_X, dtype=float)
        self.labeled_indices = []
        self.labeled_X = np.empty((0, candidate_X.shape[1]), dtype=float)
        self.labeled_y = np.empty(0, dtype=float)
        self.acquisition_history = []
        self.committee = []
        self.boundary_tree = None
        self.validation_y = black_box.query(self.validation_X)
        self.validation_query_count = int(self.validation_X.shape[0])

    def _query(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=int)
        if len(set(indices.tolist())) != len(indices):
            raise ValueError("Duplicate acquisition indices.")
        if any(index in self.labeled_indices for index in indices):
            raise ValueError("Attempted to acquire a labelled observation.")
        labels = self.black_box.query(self.candidate_X[indices])
        self.labeled_indices.extend(indices.tolist())
        self.labeled_X = np.vstack(
            [self.labeled_X, self.candidate_X[indices]]
        )
        self.labeled_y = np.concatenate([self.labeled_y, labels])
        return labels

    def _fit_committee(self) -> None:
        committee = []
        rng = np.random.default_rng(self.config.seed)
        for member_index in range(self.config.committee_size):
            bootstrap = rng.integers(
                0,
                self.labeled_X.shape[0],
                size=self.labeled_X.shape[0],
            )
            model = ExtraTreesRegressor(
                n_estimators=20,
                max_depth=10,
                min_samples_leaf=2,
                max_features=1.0,
                n_jobs=1,
                random_state=self.config.seed + member_index,
            )
            model.fit(
                self.labeled_X[bootstrap],
                self.labeled_y[bootstrap],
            )
            committee.append(model)
        self.committee = committee
        mean_predictions = np.mean(
            np.column_stack(
                [model.predict(self.labeled_X) for model in committee]
            ),
            axis=1,
        )
        self.boundary_tree = DecisionTreeRegressor(
            max_depth=3,
            min_samples_leaf=3,
            random_state=self.config.seed,
        )
        self.boundary_tree.fit(self.labeled_X, mean_predictions)

    def _scores(
        self,
        candidate_indices: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        X = self.candidate_X[candidate_indices]
        uncertainty = committee_uncertainty(self.committee, X)
        diversity = normalized_distance(X, self.labeled_X)
        boundary_distance = learned_boundary_distance(
            self.boundary_tree,
            self.feature_names,
            X,
        )
        boundary = 1.0 - normalize_scores(boundary_distance)
        uncertainty_normalized = normalize_scores(uncertainty)
        diversity_normalized = normalize_scores(diversity)
        if self.strategy == "random":
            scores = np.random.default_rng(
                self.config.seed + len(self.labeled_indices)
            ).random(len(candidate_indices))
        elif self.strategy == "diversity":
            scores = diversity_normalized
        elif self.strategy == "query_by_committee":
            scores = uncertainty_normalized
        elif self.strategy == "boundary_aware":
            scores = boundary
        else:
            scores = (
                0.5 * uncertainty_normalized
                + 0.3 * diversity_normalized
                + 0.2 * boundary
            )
        diagnostics = {
            "uncertainty": uncertainty,
            "diversity": diversity,
            "boundary_distance": boundary_distance,
        }
        return scores, diagnostics

    def initialize(self) -> None:
        if self.initial_indices.size != self.config.initial_samples:
            raise ValueError("Initial indices do not match configured count.")
        self._query(self.initial_indices)
        self._fit_committee()

    def acquire_round(self, batch_size: int | None = None) -> dict:
        available = np.array(
            [
                index
                for index in range(self.candidate_X.shape[0])
                if index not in self.labeled_indices
            ],
            dtype=int,
        )
        if available.size == 0:
            raise RuntimeError("No candidate observations remain.")
        scores, diagnostics = self._scores(available)
        if batch_size is None:
            batch_size = self.config.batch_size
        batch_size = min(batch_size, available.size)
        selected = available[
            np.argsort(scores)[-batch_size:]
        ]
        selected = np.sort(selected)
        self._query(selected)
        self._fit_committee()
        round_record = {
            "round": len(self.acquisition_history) + 1,
            "selected_indices": selected.tolist(),
            "acquired_observations": int(selected.size),
            "labelled_observations": int(len(self.labeled_indices)),
            "total_queries": int(
                self.black_box.query_count
            ),
            "validation_queries": self.validation_query_count,
            "mean_uncertainty": float(
                np.mean(diagnostics["uncertainty"])
            ),
            "mean_diversity": float(
                np.mean(diagnostics["diversity"])
            ),
            "mean_boundary_distance": float(
                np.mean(diagnostics["boundary_distance"])
            ),
        }
        self.acquisition_history.append(round_record)
        return round_record

    def run_to_budget(
        self,
        callback: Callable[[dict], None] | None = None,
    ) -> list[dict]:
        self.initialize()
        available_budget = (
            self.config.max_budget
            - self.validation_query_count
            - self.config.initial_samples
        )
        while available_budget > 0:
            batch_size = min(self.config.batch_size, available_budget)
            round_record = self.acquire_round(batch_size=batch_size)
            if callback is not None:
                callback(round_record)
            available_budget -= batch_size
        return self.acquisition_history

    def training_data(self) -> tuple[np.ndarray, np.ndarray]:
        return self.labeled_X.copy(), self.labeled_y.copy()

    def validation_data(self) -> tuple[np.ndarray, np.ndarray]:
        return self.validation_X.copy(), self.validation_y.copy()

    def query_count(self) -> int:
        return int(self.black_box.query_count)
