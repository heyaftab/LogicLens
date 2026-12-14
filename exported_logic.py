"""Prediction using only the selected, trusted JSON rules."""
import numpy as np
import sympy as sp


def branches(logic):
    if logic["selected"] == "global":
        return [dict(logic, expression=logic["global_expression"], decision_path=[])]
    return logic["leaves"]


def path_mask(X, names, path):
    mask = np.ones(len(X), dtype=bool)
    for rule in path:
        # sklearn converts inputs to float32 but keeps thresholds in double precision.
        values = X[:, names.index(rule["feature"])].astype(np.float32).astype(float)
        if rule["operator"] not in ("<=", ">"):
            raise ValueError("Invalid rule")
        left = values <= rule["threshold"]
        mask &= left if rule["operator"] == "<=" else ~left
    return mask


class ExportedLogicModel:
    def __init__(self, feature_names, logic):
        self.feature_names = feature_names
        self.logic = logic
        self.rules = [
            (leaf, sp.lambdify(feature_names, sp.sympify(leaf["expression"]), "numpy"))
            for leaf in branches(logic)
        ]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names) or not np.isfinite(X).all():
            raise ValueError("Invalid input matrix")
        predictions = np.full(len(X), np.nan)
        hits = np.zeros(len(X), dtype=int)
        for leaf, function in self.rules:
            mask = path_mask(X, self.feature_names, leaf["decision_path"])
            if not mask.any():
                continue
            hits[mask] += 1
            with np.errstate(all="ignore"):
                values = np.asarray(function(*X[mask].T), dtype=float)
            if leaf.get("nonfinite_fallback") is not None:
                values = np.where(np.isfinite(values), values, leaf["nonfinite_fallback"])
            predictions[mask] = values
        if not (hits == 1).all() or not np.isfinite(predictions).all():
            raise ValueError("Expected exactly one finite prediction per row")
        return predictions


def predict_logic(logic, X):
    """Run a trusted Phase 4 program within its declared domain."""
    X = np.asarray(X, dtype=float)
    names = logic["feature_names"]
    if X.ndim != 2 or X.shape[1] != len(names) or not np.isfinite(X).all():
        raise ValueError("Expected a finite matrix in feature order")
    for name, column in zip(names, X.T):
        lo, hi, kind = logic["domains"][name]
        if (column < lo).any() or (column > hi).any() or (
            kind != "continuous" and (column != np.floor(column)).any()
        ):
            raise ValueError(f"Outside declared domain for {name}")
    return ExportedLogicModel(names, logic).predict(X)
