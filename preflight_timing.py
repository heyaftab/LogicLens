"""Time acquisition alone on a development engine, without symbolic fitting or scoring."""
from dataclasses import asdict
from time import perf_counter

from business_engines import get_engine
from logiclens.config import ROOT, metadata
from logiclens.domain import split
from logiclens.experiments import write
from phase3_1_active_learning import (
    ActiveLearningConfig, ActiveLearningEngine, BlackBoxEngine, deterministic_initial_indices,
)


def main():
    target = get_engine("service_fee")
    pool, val, _ = split(target.domains, [5000, 10, 100], 42)
    rows = []
    for budget in (200, 500):
        cfg = ActiveLearningConfig(max_budget=budget, workers=1, adaptive_uncertainty=.45,
                                   adaptive_diversity=.20, adaptive_boundary=.35)
        start = perf_counter()
        learner = ActiveLearningEngine(pool, BlackBoxEngine(target.truth_function, target.feature_names),
                                       target.feature_names, cfg, "adaptive_hybrid",
                                       deterministic_initial_indices(len(pool), 30, 42), val)
        learner.run_to_budget()
        rows.append(dict(config=asdict(cfg), seconds=perf_counter()-start, queries=learner.query_count()))
        print(rows[-1], flush=True)
    write(ROOT/"reports/preflight/acquisition.json", dict(engine=target.name, pool=len(pool),
          strategy="adaptive_hybrid", timings=rows, metadata=metadata()))


if __name__ == "__main__":
    main()
