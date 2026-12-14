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

import json
PROGRAM = json.loads('{\n  "selected": "partitioned",\n  "validation_error": 0.4307062013657223,\n  "leaves": [\n    {\n      "leaf_id": 2,\n      "decision_path": [\n        {\n          "feature": "amount",\n          "threshold": 98.96288299560547,\n          "operator": "<="\n        },\n        {\n          "feature": "amount",\n          "threshold": 51.925331115722656,\n          "operator": "<="\n        }\n      ],\n      "expression": "1.1000007*amount + customer_type + 1.1000007*exp(sin(customer_type - 0.5982471)) + 4.37365640370986",\n      "nonfinite_fallback": 37.11196631978137,\n      "training_observations": 25,\n      "validation_error": 1.2404556812839473e-06,\n      "boundary_uncertainty": 0.012486607620332393,\n      "feature_names": [\n        "amount",\n        "customer_type"\n      ]\n    },\n    {\n      "leaf_id": 3,\n      "decision_path": [\n        {\n          "feature": "amount",\n          "threshold": 98.96288299560547,\n          "operator": "<="\n        },\n        {\n          "feature": "amount",\n          "threshold": 51.925331115722656,\n          "operator": ">"\n        }\n      ],\n      "expression": "sqrt((amount + customer_type + 1.9)*(1.2*amount + 1.2*customer_type + 4.0)) + 2.7",\n      "nonfinite_fallback": 88.66311697377553,\n      "training_observations": 21,\n      "validation_error": 0.37115872132229555,\n      "boundary_uncertainty": 0.012486607620332393,\n      "feature_names": [\n        "amount",\n        "customer_type"\n      ]\n    },\n    {\n      "leaf_id": 5,\n      "decision_path": [\n        {\n          "feature": "amount",\n          "threshold": 98.96288299560547,\n          "operator": ">"\n        },\n        {\n          "feature": "amount",\n          "threshold": 148.97726440429688,\n          "operator": "<="\n        }\n      ],\n      "expression": "0.9*amount + 2*sqrt(customer_type) + 30.0",\n      "nonfinite_fallback": 138.54965176776247,\n      "training_observations": 20,\n      "validation_error": 0.0,\n      "boundary_uncertainty": 0.05425219610734459,\n      "feature_names": [\n        "amount",\n        "customer_type"\n      ]\n    },\n    {\n      "leaf_id": 6,\n      "decision_path": [\n        {\n          "feature": "amount",\n          "threshold": 98.96288299560547,\n          "operator": ">"\n        },\n        {\n          "feature": "amount",\n          "threshold": 148.97726440429688,\n          "operator": ">"\n        }\n      ],\n      "expression": "0.94*amount + 24.53",\n      "nonfinite_fallback": 188.71746000369623,\n      "training_observations": 24,\n      "validation_error": 0.8911858326392377,\n      "boundary_uncertainty": 0.05425219610734459,\n      "feature_names": [\n        "amount",\n        "customer_type"\n      ]\n    }\n  ],\n  "feature_names": [\n    "amount",\n    "customer_type"\n  ],\n  "domains": {\n    "amount": [\n      0.0,\n      200.0,\n      "continuous"\n    ],\n    "customer_type": [\n      0.0,\n      1.0,\n      "integer"\n    ]\n  }\n}')

def predict(X):
    return predict_logic(PROGRAM, X)
