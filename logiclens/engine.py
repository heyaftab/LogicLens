import itertools
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from experiment_workflow import ExperimentCache, RuntimeProfiler
from phase2_1_models import build_configured_pysr
from phase3_1_active_learning import (
    ActiveLearningConfig, ActiveLearningEngine, BlackBoxEngine, deterministic_initial_indices,
)
from phase4_reconstruction import ReconstructionConfig, UnifiedReconstructor
from .config import metadata, resources, settings
from .domain import Observations, schema, split
from .verification import describe, verify


def reconstruct(oracle, feature_names, feature_types, domains, *, observation_budget=None,
                sampling="random", reconstruction="signed_residual", seed=42, mode="quick",
                resource_limits=None, approve_research=False, _journal=None, _save=lambda: None):
    """Fit a vectorized callable. The learning budget includes validation, excludes test queries."""
    started = time.perf_counter()
    names = list(feature_names)
    spec = schema(names, feature_types, domains)
    cfg = settings(mode, observation_budget, seed, sampling, reconstruction, approve_research)
    runtime = resources(resource_limits, cfg, len(names))
    opts = runtime["resource_settings"]
    metadata_record = metadata()
    profile = RuntimeProfiler()
    budget = cfg["observation_budget"]
    counts = [cfg[k] for k in ("candidate_pool_size", "validation_samples", "test_samples")]
    pool, val, test = split(spec, counts, seed)
    journal = {} if _journal is None else _journal
    learn = Observations(oracle, budget, journal.setdefault("learning", []), _save)
    evaluate = Observations(oracle, len(test), journal.setdefault("evaluation", []), _save)
    a, b, c = cfg["adaptive_weights"]
    active = ActiveLearningConfig(
        initial_samples=cfg["initial_samples"], batch_size=cfg["batch_size"], max_budget=budget,
        validation_samples=len(val), committee_size=cfg["committee_size"], tree_count=cfg["tree_count"],
        seed=seed, chunk_size=opts["chunk_size"], workers=opts["cpu_workers"],
        adaptive_uncertainty=a, adaptive_diversity=b, adaptive_boundary=c,
    )
    learner = ActiveLearningEngine(pool, BlackBoxEngine(learn, names), names, active, sampling,
                                   deterministic_initial_indices(len(pool), active.initial_samples, seed), val)
    params = ReconstructionConfig(
        seed=seed, iterations=cfg["iterations"], timeout_seconds=cfg["timeout_seconds"],
        partition_method="standard" if reconstruction in ("pysr", "tree_sr") else reconstruction,
        max_depth=0 if reconstruction == "pysr" else cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"], tree_baseline=reconstruction == "tree_sr",
    )
    with threadpool_limits(limits=1), TemporaryDirectory() as work:
        profile.profile("acquisition", learner.run_to_budget)
        X, y = learner.training_data()
        counter = itertools.count()

        def factory():
            return build_configured_pysr(Path(work)/str(next(counter)), seed, params.iterations, params.timeout_seconds)

        model = UnifiedReconstructor(factory, params)
        profile.profile("fit", lambda: model.fit(X, y, val, learner.validation_y, names))
        logic = describe(model.export_logic(), names, spec, X)
        actual = evaluate(test)
        predictions = model.predict(test)
        scores = profile.profile("verification", lambda: verify(model, logic, test, actual, budget))
    from sys import modules
    julia = str(modules["juliacall"].Main.VERSION) if "juliacall" in modules else None
    limitations = ["Observed fidelity only. Symbolic equivalence and behavior beyond sampled inputs are unverified.",
                   "Formula stability requires multiple independent fits."]
    unreliable = scores["r2"] is None or scores["r2"] < .9 or scores["rule_coverage"] < 1 or scores["nonfinite_fallback_rows"]
    if unreliable:
        limitations.append("Unreliable reconstruction. Inspect errors, guard usage and uncovered rules.")
    cfg.update(domains=spec, feature_names=names)
    return dict(status="completed", reliability="unreliable" if unreliable else "preliminary",
                config=cfg, config_hash=ExperimentCache.key(cfg), logic=logic, metrics=scores,
                evaluation=dict(X=test.tolist(), y=actual.tolist(), predictions=predictions.tolist()),
                observations=dict(X=X.tolist(), y=y.tolist(), validation_X=val.tolist(),
                                  validation_y=learner.validation_y.tolist()),
                acquisition=learner.acquisition_history, learning_queries=learn.count,
                validation_queries=len(val), evaluation_queries=evaluate.count, limitations=limitations,
                metadata={**metadata_record, **runtime, "julia": julia},
                seconds=time.perf_counter()-started, profile={**profile.to_dict(), **learner.profile})
