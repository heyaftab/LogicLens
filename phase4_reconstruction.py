import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import sympy as sp

from phase2_1_models import ConditionalSymbolicModel


@dataclass
class ReconstructionConfig:
    seed: int = 42
    partition_method: str = "signed_residual"
    max_depth: int = 2
    min_samples_leaf: int = 20
    iterations: int = 4
    timeout_seconds: int = 15
    parallelism: str = "serial"
    procs: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


class ExportedLogicModel:
    def __init__(
        self,
        feature_names: list[str],
        logic: dict,
    ) -> None:
        self.feature_names = feature_names
        self.logic = logic
        self._expressions = {}
        if logic["selected"] == "global":
            self._expressions["global"] = self._compile_expression(
                logic["global_expression"]
            )
        else:
            for leaf in logic["leaves"]:
                self._expressions[int(leaf["leaf_id"])] = (
                    self._compile_expression(leaf["expression"])
                )

    def _compile_expression(self, expression: str):
        parsed = sp.sympify(expression)
        return sp.lambdify(
            self.feature_names,
            parsed,
            "numpy",
        )

    def _mask_for_path(
        self,
        X: np.ndarray,
        decision_path: list[dict],
    ) -> np.ndarray:
        mask = np.ones(X.shape[0], dtype=bool)
        for rule in decision_path:
            feature_index = self.feature_names.index(rule["feature"])
            values = X[:, feature_index]
            if rule["operator"] == "<=":
                mask &= values <= rule["threshold"]
            else:
                mask &= values > rule["threshold"]
        return mask

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.logic["selected"] == "global":
            predictions = np.asarray(
                self._expressions["global"](*X.T),
                dtype=float,
            ).reshape(-1)
            return predictions

        predictions = np.full(X.shape[0], np.nan, dtype=float)
        for leaf in self.logic["leaves"]:
            mask = self._mask_for_path(
                X,
                leaf["decision_path"],
            )
            if not mask.any():
                continue
            values = np.asarray(
                self._expressions[int(leaf["leaf_id"])](*X[mask].T),
                dtype=float,
            ).reshape(-1)
            predictions[mask] = values
        if not np.isfinite(predictions).all():
            raise ValueError(
                "Exported logic did not cover every input row."
            )
        return predictions


class UnifiedReconstructor:
    def __init__(
        self,
        model_factory: Callable,
        config: ReconstructionConfig | None = None,
    ) -> None:
        self.model_factory = model_factory
        self.config = config or ReconstructionConfig()
        self.feature_names = []
        self.model = None
        self.exported_logic = None
        self.exported_model = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: list[str],
    ) -> "UnifiedReconstructor":
        self.feature_names = list(feature_names)
        self.model = ConditionalSymbolicModel(
            model_factory=self.model_factory,
            seed=self.config.seed,
            partition_method=self.config.partition_method,
            max_depth=self.config.max_depth,
            min_samples_leaf=self.config.min_samples_leaf,
        )
        self.model.fit(
            np.asarray(X_train, dtype=float),
            np.asarray(y_train, dtype=float),
            self.feature_names,
            np.asarray(X_val, dtype=float),
            np.asarray(y_val, dtype=float),
        )
        self.exported_logic = copy.deepcopy(
            self.model.export_logic()
        )
        self.exported_model = ExportedLogicModel(
            self.feature_names,
            self.exported_logic,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None and self.exported_model is None:
            raise RuntimeError("Fit or load a reconstruction first.")
        if self.model is None:
            return self.exported_model.predict(X)
        return np.asarray(
            self.model.predict(np.asarray(X, dtype=float)),
            dtype=float,
        ).reshape(-1)

    def predict_from_export(self, X: np.ndarray) -> np.ndarray:
        if self.exported_model is None:
            raise RuntimeError("Fit or load a reconstruction first.")
        return self.exported_model.predict(X)

    def export_logic(self) -> dict:
        if self.exported_logic is None:
            raise RuntimeError("Fit or load a reconstruction first.")
        return copy.deepcopy(self.exported_logic)

    def verify_export(
        self,
        X: np.ndarray,
        tolerance: float = 1e-8,
    ) -> dict:
        original = self.predict(X)
        exported = self.predict_from_export(X)
        absolute_error = np.abs(original - exported)
        return {
            "consistent": bool(
                np.allclose(
                    original,
                    exported,
                    rtol=tolerance,
                    atol=tolerance,
                )
            ),
            "max_abs_error": float(np.max(absolute_error)),
            "tolerance": tolerance,
        }

    def save_checkpoint(self, path: Path) -> None:
        if self.exported_logic is None:
            raise RuntimeError("Fit a reconstruction before checkpointing.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "feature_names": self.feature_names,
            "config": self.config.to_dict(),
            "logic": self.exported_logic,
        }
        path.write_text(
            json.dumps(checkpoint, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
    ) -> "UnifiedReconstructor":
        path = Path(path)
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        instance = cls(
            model_factory=lambda: None,
            config=ReconstructionConfig(**checkpoint["config"]),
        )
        instance.feature_names = checkpoint["feature_names"]
        instance.exported_logic = checkpoint["logic"]
        instance.exported_model = ExportedLogicModel(
            instance.feature_names,
            instance.exported_logic,
        )
        instance.model = instance.exported_model
        return instance
