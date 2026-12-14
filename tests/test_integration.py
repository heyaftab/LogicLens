import runpy
import numpy as np
import pytest

from logiclens import reconstruct, export, predict_logic


@pytest.mark.integration
def test_real_pysr(tmp_path):
    result = reconstruct(lambda X: 2*X[:, 0]+1, ["x"], {"x": "continuous"}, {"x": (0, 10)},
                         reconstruction="pysr")
    assert result["metadata"]["julia"]
    assert result["metrics"]["export_consistent"]
    assert result["metrics"]["r2"] > .95
    export(result, tmp_path)
    X = [[0], [1], [10]]
    np.testing.assert_allclose(runpy.run_path(str(tmp_path/"predict.py"))["predict"](X),
                               predict_logic(result["logic"], X))


@pytest.mark.integration
def test_real_bundle_replay(tmp_path):
    from logiclens.experiments import run, merge, read
    args = (tmp_path, "simple_two_branch", "random", "pysr", 42, "quick", 50)
    row = run(*args)
    assert row["metadata"]["julia"]
    assert run(*args) == row
    evidence = read(tmp_path/row["experiment_id"]/"evidence.json")
    assert merge([evidence])["failed"] == 0
