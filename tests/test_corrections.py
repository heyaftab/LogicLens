import json
from pathlib import Path

import numpy as np
import pytest

from business_engines import get_engine
from phase2_1_models import ConditionalSymbolicModel
from phase3_1_active_learning import (
    ActiveLearningConfig, ActiveLearningEngine, BlackBoxEngine, deterministic_initial_indices
)
from phase3_1_benchmark import prepare_data, recovery_stability, area_under_learning_curve


@pytest.mark.parametrize("name,strategy,seed,budget,weights", [
    ("simple_two_branch", "diversity", 46, 50, None),
    ("shipping_tiers", "adaptive_hybrid", 44, 200, None),
    ("shipping_tiers", "adaptive_hybrid", 44, 200, (.45, .2, .35)),
])
def test_historical_exports(name, strategy, seed, budget, weights):
    # Replay cached best PySR candidates without re-running symbolic searches.
    engine = get_engine(name)
    X, val, test = prepare_data(engine, seed)
    config = ActiveLearningConfig(seed=seed, max_budget=budget)
    if weights:
        config.adaptive_uncertainty, config.adaptive_diversity, config.adaptive_boundary = weights
    learner = ActiveLearningEngine(
        X, BlackBoxEngine(engine.truth_function, engine.feature_names),
        engine.feature_names, config, strategy, deterministic_initial_indices(len(X), 30, seed), val
    )
    learner.run_to_budget()
    expressions = iter(json.loads((Path(__file__).parent / "fixtures/phase31.json").read_text())[name])

    class Replay:
        def fit(self, X, y, variable_names):
            self.expression = next(expressions)

        def sympy(self):
            return self.expression

    model = ConditionalSymbolicModel(Replay, seed, "signed_residual", 2, 20)
    model.fit(*learner.training_data(), engine.feature_names, *learner.validation_data())
    predictions = model.predict(test)
    assert np.isfinite(predictions).all()
    np.testing.assert_allclose(model.predict_from_export(test), predictions, atol=1e-8, rtol=1e-8)


def test_unavailable_recovery():
    curve = [{"checkpoint": 50}, {"checkpoint": 100, "exact_branch_recovery_fraction": 0}]
    result = recovery_stability(curve)
    assert result["exact_recovery_values"] == [None, 0]
    assert result["recovery_persists"] is None
    assert result["exact_recovery_stability"] is None
    assert area_under_learning_curve(curve, "exact_branch_recovery_fraction") is None


def test_frozen_pairs_exclude_diagnostics_and_sweeps():
    from phase3_1_benchmark import ROOT, paired_comparisons
    records = json.loads((ROOT/"results/phase3_1/experiment_results.json").read_text())
    pairs = paired_comparisons(records + [records[0]])
    assert len(pairs) == 118*4
    assert not pairs.duplicated(["engine", "strategy", "seed", "metric"]).any()
    selected = pairs[(pairs.engine=="simple_two_branch") & (pairs.strategy=="adaptive_hybrid")
                     & (pairs.metric=="exact_branch_recovery_fraction")]
    assert selected.difference_vs_random.mean() == pytest.approx(.4)
