from dataclasses import dataclass
import time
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
    "feature_normalized_boundary",
    "path_aware_boundary",
    "batch_diversity",
    "uncertainty_diversity",
    "adaptive_hybrid",
]

BASELINE_STRATEGIES = [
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
    tree_count: int = 20
    seed: int = 42
    chunk_size: int = 512
    workers: int = 1
    adaptive_uncertainty: float = 0.55
    adaptive_diversity: float = 0.25
    adaptive_boundary: float = 0.20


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


def normalize_feature_scale(X: np.ndarray) -> np.ndarray:
    scale = np.std(X, axis=0)
    scale[scale == 0] = 1.0
    return scale


def normalized_distance(
    X: np.ndarray,
    labeled_X: np.ndarray,
    chunk_size: int = 512,
) -> np.ndarray:
    if labeled_X.size == 0:
        return np.ones(X.shape[0], dtype=float)
    scale = normalize_feature_scale(
        np.vstack([X, labeled_X])
    )
    normalized_X = X / scale
    normalized_labeled = labeled_X / scale
    distances = np.empty(X.shape[0], dtype=float)
    for start in range(0, X.shape[0], chunk_size):
        stop = min(start + chunk_size, X.shape[0])
        chunk = normalized_X[start:stop]
        squared = np.sum(
            (
                chunk[:, None, :]
                - normalized_labeled[None, :, :]
            ) ** 2,
            axis=2,
        )
        distances[start:stop] = np.sqrt(np.min(squared, axis=1))
    return distances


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
    X: np.ndarray,
    feature_scale: np.ndarray,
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
    distances = np.empty((X.shape[0], len(thresholds)), dtype=float)
    for index, (feature_index, threshold) in enumerate(thresholds):
        distances[:, index] = (
            np.abs(X[:, feature_index] - threshold)
            / feature_scale[feature_index]
        )
    return np.min(distances, axis=1)


def raw_boundary_distance(
    tree: DecisionTreeRegressor,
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
    distances = np.empty((X.shape[0], len(thresholds)), dtype=float)
    for index, (feature_index, threshold) in enumerate(thresholds):
        distances[:, index] = np.abs(
            X[:, feature_index] - threshold
        )
    return np.min(distances, axis=1)


def path_aware_boundary_distance(
    tree: DecisionTreeRegressor,
    X: np.ndarray,
    feature_scale: np.ndarray,
) -> np.ndarray:
    structure = tree.tree_
    decision_path = tree.decision_path(X).toarray().astype(bool)
    distances = np.full(X.shape[0], np.inf, dtype=float)
    for node_id in range(structure.node_count):
        feature_index = int(structure.feature[node_id])
        if feature_index == -2:
            continue
        mask = decision_path[:, node_id]
        if not mask.any():
            continue
        distance = (
            np.abs(
                X[mask, feature_index]
                - float(structure.threshold[node_id])
            )
            / feature_scale[feature_index]
        )
        distances[mask] = np.minimum(distances[mask], distance)
    distances[np.isinf(distances)] = 1.0
    return distances


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    low = float(np.min(scores))
    high = float(np.max(scores))
    if high <= low:
        return np.ones(scores.shape, dtype=float)
    return (scores - low) / (high - low)


def adaptive_weights(
    round_index: int,
    uncertainty_mean: float,
    base_uncertainty: float = 0.55,
    base_diversity: float = 0.25,
    base_boundary: float = 0.20,
) -> tuple[float, float, float]:
    progress = min(round_index / 20.0, 1.0)
    uncertainty = (
        base_uncertainty
        - 0.15 * progress
        + 0.10 * uncertainty_mean
    )
    boundary = base_boundary + 0.20 * progress
    diversity = base_diversity
    weights = np.array(
        [
            max(0.15, uncertainty),
            max(0.10, diversity),
            max(0.10, boundary),
        ],
        dtype=float,
    )
    weights /= np.sum(weights)
    return tuple(float(weight) for weight in weights)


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
        self.profile = {
            "committee_fit_seconds": 0.0,
            "sampling_seconds": 0.0,
            "oracle_query_seconds": 0.0,
        }
        self.validation_y = black_box.query(self.validation_X)
        self.validation_query_count = int(self.validation_X.shape[0])

    def _query(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=int)
        if len(set(indices.tolist())) != len(indices):
            raise ValueError("Duplicate acquisition indices.")
        if any(index in self.labeled_indices for index in indices):
            raise ValueError("Attempted to acquire a labelled observation.")
        started = time.perf_counter()
        labels = self.black_box.query(self.candidate_X[indices])
        self.profile["oracle_query_seconds"] += (
            time.perf_counter() - started
        )
        self.labeled_indices.extend(indices.tolist())
        self.labeled_X = np.vstack(
            [self.labeled_X, self.candidate_X[indices]]
        )
        self.labeled_y = np.concatenate([self.labeled_y, labels])
        return labels

    def _fit_committee(self) -> None:
        started = time.perf_counter()
        committee = []
        rng = np.random.default_rng(self.config.seed)
        for member_index in range(self.config.committee_size):
            bootstrap = rng.integers(
                0,
                self.labeled_X.shape[0],
                size=self.labeled_X.shape[0],
            )
            model = ExtraTreesRegressor(
                n_estimators=self.config.tree_count,
                max_depth=10,
                min_samples_leaf=2,
                max_features=1.0,
                n_jobs=self.config.workers,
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
        self.profile["committee_fit_seconds"] += (
            time.perf_counter() - started
        )

    def _base_scores(
        self,
        candidate_indices: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        X = self.candidate_X[candidate_indices]
        uncertainty = committee_uncertainty(self.committee, X)
        diversity = normalized_distance(
            X,
            self.labeled_X,
            chunk_size=self.config.chunk_size,
        )
        feature_scale = normalize_feature_scale(
            np.vstack([self.labeled_X, X])
        )
        boundary_distance = learned_boundary_distance(
            self.boundary_tree,
            X,
            feature_scale,
        )
        raw_boundary = raw_boundary_distance(
            self.boundary_tree,
            X,
        )
        path_distance = path_aware_boundary_distance(
            self.boundary_tree,
            X,
            feature_scale,
        )
        boundary = 1.0 - normalize_scores(boundary_distance)
        raw_boundary_score = 1.0 - normalize_scores(raw_boundary)
        path_boundary = 1.0 - normalize_scores(path_distance)
        uncertainty_normalized = normalize_scores(uncertainty)
        diversity_normalized = normalize_scores(diversity)
        round_index = len(self.acquisition_history)
        if self.strategy == "random":
            scores = np.random.default_rng(
                self.config.seed + len(self.labeled_indices)
            ).random(len(candidate_indices))
        elif self.strategy == "diversity":
            scores = diversity_normalized
        elif self.strategy == "query_by_committee":
            scores = uncertainty_normalized
        elif self.strategy == "boundary_aware":
            scores = raw_boundary_score
        elif self.strategy == "feature_normalized_boundary":
            scores = boundary
        elif self.strategy == "path_aware_boundary":
            scores = path_boundary
        elif self.strategy == "uncertainty_diversity":
            scores = (
                0.65 * uncertainty_normalized
                + 0.35 * diversity_normalized
            )
        elif self.strategy == "adaptive_hybrid":
            uncertainty_weight, diversity_weight, boundary_weight = (
                adaptive_weights(
                    round_index,
                    float(np.mean(uncertainty_normalized)),
                    self.config.adaptive_uncertainty,
                    self.config.adaptive_diversity,
                    self.config.adaptive_boundary,
                )
            )
            scores = (
                uncertainty_weight * uncertainty_normalized
                + diversity_weight * diversity_normalized
                + boundary_weight * path_boundary
            )
        else:
            scores = (
                0.50 * uncertainty_normalized
                + 0.30 * diversity_normalized
                + 0.20 * boundary
            )
        diagnostics = {
            "uncertainty": uncertainty,
            "diversity": diversity,
            "boundary_distance": boundary_distance,
            "raw_boundary_distance": raw_boundary,
            "path_boundary_distance": path_distance,
        }
        return scores, diagnostics

    def _select_batch(
        self,
        available: np.ndarray,
        base_scores: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        if self.strategy != "batch_diversity":
            return available[np.argsort(base_scores)[-batch_size:]]
        selected = []
        remaining = list(range(available.size))
        while len(selected) < batch_size:
            if not selected:
                chosen = int(np.argmax(base_scores))
            else:
                selected_X = self.candidate_X[
                    available[selected]
                ]
                remaining_X = self.candidate_X[
                    available[remaining]
                ]
                distance = normalized_distance(
                    remaining_X,
                    selected_X,
                    chunk_size=self.config.chunk_size,
                )
                chosen = int(
                    remaining[
                        np.argmax(
                            0.65 * base_scores[remaining]
                            + 0.35 * normalize_scores(distance)
                        )
                    ]
                )
            selected.append(chosen)
            remaining.remove(chosen)
        return available[selected]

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
        started = time.perf_counter()
        base_scores, diagnostics = self._base_scores(available)
        self.profile["sampling_seconds"] += (
            time.perf_counter() - started
        )
        if batch_size is None:
            batch_size = self.config.batch_size
        batch_size = min(batch_size, available.size)
        selected = self._select_batch(
            available,
            base_scores,
            batch_size,
        )
        selected = np.sort(selected)
        self._query(selected)
        self._fit_committee()
        round_record = {
            "round": len(self.acquisition_history) + 1,
            "selected_indices": selected.tolist(),
            "acquired_observations": int(selected.size),
            "labelled_observations": int(len(self.labeled_indices)),
            "total_queries": int(self.black_box.query_count),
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
            "mean_path_boundary_distance": float(
                np.mean(diagnostics["path_boundary_distance"])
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
