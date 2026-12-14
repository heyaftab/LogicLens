import copy
import json
import runpy

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

import logiclens.engine as api
from exported_logic import ExportedLogicModel
from logiclens import export, predict_logic, reconstruct
from logiclens.domain import Observations, schema, split
from logiclens.experiments import merge, run, read
from phase2_1_models import extract_paths, _local_error_tree


class Constant:
    def fit(self, X, y, variable_names):
        self.mean = float(np.mean(y))

    def sympy(self):
        return str(self.mean)


@pytest.fixture
def cheap(monkeypatch):
    monkeypatch.setattr(api, "build_configured_pysr", lambda *args: Constant())
    return (["x"], {"x": "continuous"}, {"x": (0, 1)})


def test_independent_observations_and_no_leakage(cheap):
    seen = []
    def observe(X):
        seen.extend(map(tuple, X))
        return X[:, 0] ** 2

    first = reconstruct(observe, *cheap, observation_budget=57, sampling="query_by_committee")
    assert len(seen) == len(set(seen)) == 107
    assert first["learning_queries"] == 57 and first["validation_queries"] == 10
    assert first["evaluation_queries"] == 50
    assert first["logic"]["selected"] == "global"
    assert first["reliability"] == "unreliable"
    assert first["metrics"]["exact_equivalence"] is None
    assert first["metrics"]["rule_coverage"] == 1
    assert first["metrics"]["export_consistent"]
    assert len(first["observations"]["X"]) == 47
    seen.clear()

    def changed_test(X):
        values = observe(X)
        return values if len(seen) <= 57 else values+500

    other = reconstruct(changed_test, *cheap, observation_budget=57, sampling="query_by_committee")
    assert other["logic"] == first["logic"]
    assert other["observations"] == first["observations"]
    assert other["metrics"]["mae"] > 499


def test_label_free_candidates():
    spec = schema(["i"], {"i": "integer"}, {"i": [0, 20]})
    a, b, c = split(spec, (10, 4, 6), 3)
    assert len(np.unique(np.vstack([a,b,c]))) == 20
    with pytest.raises(ValueError):
        split(spec, (20, 4, 6), 3)
    with pytest.raises(ValueError):
        schema(["i"], {"i": "integer"}, {"i": [.5, 1]})


@pytest.mark.parametrize("kwargs", [
    {"observation_budget": 39}, {"observation_budget": 511}, {"observation_budget": 50.5},
    {"sampling": "oracle"}, {"seed": -1}, {"reconstruction": "unknown"}, {"mode": "unknown"},
])
def test_config_before_queries(cheap, kwargs):
    with pytest.raises(ValueError):
        reconstruct(lambda X: pytest.fail("unexpected oracle call"), *cheap, **kwargs)


def test_budget_and_gate(cheap):
    with pytest.raises(PermissionError):
        reconstruct(None, *cheap, mode="research")
    with pytest.raises(ValueError, match="budget"):
        Observations(None, 1, [], lambda: None)(np.ones((2, 1)))
    with pytest.raises(ValueError, match="finite"):
        reconstruct(lambda X: np.full(len(X), np.nan), *cheap)


def test_executable_and_domain(tmp_path, cheap):
    result = reconstruct(lambda X: X[:, 0]**2, *cheap, reconstruction="tree_sr")
    assert result["logic"]["selected"] == "partitioned"
    assert "global_expression" not in result["logic"]
    export(result, tmp_path/"portable bundle")
    directory = tmp_path/"portable bundle"
    program = runpy.run_path(str(directory/"predict.py"))["predict"]
    logic = read(directory/"logic.json")
    assert (directory/"math.txt").exists() and (directory/"pseudocode.txt").exists()
    grid = np.linspace(0, 1, 101)[:, None]
    np.testing.assert_allclose(program(grid), predict_logic(logic, grid))
    for bad in ([[np.nan]], [[np.inf]], [[2]], [[-1]], [[0, 0]], [0]):
        with pytest.raises(ValueError):
            program(bad)
    logic["leaves"].append(logic["leaves"][0])
    with pytest.raises(ValueError, match="exactly one"):
        predict_logic(logic, grid)


def test_boundary_float32_matches_sklearn():
    tree = DecisionTreeRegressor(max_depth=1).fit([[0], [2]], [5, 9])
    leaves = [{"decision_path": path, "expression": str(tree.tree_.value[node].item())}
              for node, path in extract_paths(tree, ["x"]).items()]
    X = np.array([[1.], [1+1e-9], [1.00001], [.99]])
    model = ExportedLogicModel(["x"], {"selected":"partitioned", "leaves": leaves})
    np.testing.assert_array_equal(tree.predict(X), model.predict(X))


def test_local_split_uses_internal_node_samples():
    X = np.arange(60.)[:, None]
    y = np.where(X[:, 0] < 17, -X[:, 0], X[:, 0]*2)
    tree = _local_error_tree(X, y, 1, 6)
    assert tree.tree_.threshold[0] == 16.5


def test_resume_failure_and_strict_merge(cheap, tmp_path, monkeypatch):
    import logiclens.experiments as exp
    from business_engines import get_engine
    from dataclasses import replace
    seen = []
    target = get_engine("simple_two_branch")
    def track(X):
        seen.extend(map(tuple, X))
        return target.truth_function(X)
    monkeypatch.setattr(exp, "get_engine", lambda name: replace(target, truth_function=track))
    args = (tmp_path, target.name, "random", "pysr", 42, "quick", 50)
    with monkeypatch.context() as m:
        def broken(*args):
            raise RuntimeError("search interrupted")
        m.setattr(api, "build_configured_pysr", broken)
        with pytest.raises(RuntimeError, match="interrupted"):
            run(*args)
    assert read(next(tmp_path.glob("*/record.json")))["status"] == "failed"
    assert len(seen) == 50
    first = run(*args)
    assert len(seen) == len(set(seen)) == 100
    assert run(*args) == first
    assert len(seen) == 100
    with pytest.raises(ValueError, match="Duplicate"):
        merge([first, first])
    second = run(*args[:4], 43, "quick", 50)
    assert merge([first, second])["formula_stability"][0]["seeds"] == 2
    with pytest.raises(ValueError, match="Incompatible"):
        merge([first, run(*args[:-1], 51)])
    tampered = copy.deepcopy(first)
    tampered["config"]["seed"] = 10
    with pytest.raises(ValueError, match="inconsistent"):
        merge([tampered])
