"""Exercise cross-runner storage with a deterministic stand-in. No PySR or benchmark."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from logiclens.experiments import merge, read, run, write


class Constant:
    def fit(self, X, y, variable_names):
        self.value = float(np.mean(y))

    def sympy(self):
        return str(self.value)


def check(action, root):
    def trial(seed):
        return run(root, "simple_two_branch", "random", "pysr", seed, "quick", 50,
                   keep_failure=True)

    with patch("logiclens.experiments.prepare_backend"), patch("logiclens.engine.build_configured_pysr",
                                                               side_effect=lambda *args: Constant()):
        if action == "produce":
            complete = trial(42)
            with patch("logiclens.engine.build_configured_pysr", side_effect=RuntimeError("transfer fixture")):
                failure = trial(43)
            assert complete["status"] == "completed" and failure["status"] == "failed"
            write(root/"transfer.json", [complete, failure])
        elif action == "consume":
            complete, failure = read(root/"transfer.json")
            with patch("logiclens.experiments.reconstruct", side_effect=AssertionError("cache miss")):
                assert trial(42) == complete
            assert merge([complete, failure])["failure_rate"] == .5
            resumed = trial(43)
            assert resumed["previous_failures"][0]["error"] == failure["error"]
            assert resumed["observations"]["X"] == [
                x for batch in failure["observations"]["learning"][1:] for x in batch["X"]]
            assert merge([complete, resumed])["failed"] == 0
        else:
            raise ValueError(action)


if __name__ == "__main__":
    check(sys.argv[1], Path(sys.argv[2]))
