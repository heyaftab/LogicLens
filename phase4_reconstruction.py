import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from exported_logic import ExportedLogicModel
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
    tree_baseline: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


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
            tree_baseline=self.config.tree_baseline,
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
        if self.model is self.exported_model:
            raise RuntimeError("Verification requires the original fitted model.")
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
