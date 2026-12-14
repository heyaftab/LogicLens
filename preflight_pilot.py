"""Run the matched simple-engine pilot in isolated, pinned source snapshots."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "preflight"


def snapshot(ref):
    commit = subprocess.check_output(["git", "rev-parse", ref], text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        files = ["phase1_benchmark", "phase2_models", "phase2_1_models", "phase2_1_benchmark", "business_engines"]
        if ref == "0e74d0d":
            files += ["phase4_reconstruction", "exported_logic"]
        for name in files:
            Path(work, name+".py").write_bytes(subprocess.check_output(["git", "show", f"{commit}:{name}.py"]))
        subprocess.run([sys.executable, "-u", __file__, work, commit], check=True,
                       env={**os.environ, "JULIA_NUM_THREADS":"1", "PYTHON_JULIACALL_THREADS":"1",
                            "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MPLCONFIGDIR":work})


def pilot(work, commit):
    sys.path.insert(0, work)
    import numpy as np
    import phase2_1_benchmark as bench
    from importlib.metadata import version
    engine = bench.get_engine("simple_two_branch")
    integrated = commit.startswith("0e74d0d")
    for seed in (42, 43, 44):
        path = OUT / f"{commit[:7]}-{seed}.json"
        if path.exists():
            continue
        config = dict(seed=seed, partition_method="signed_residual", max_depth=2, min_samples_leaf=25)
        row = dict(commit=commit, engine=engine.name, config=dict(**config, iterations=100, timeout_seconds=60,
                   parallelism="serial", total=500, populations=6, ncycles_per_iteration=100, maxsize=25,
                   maxdepth=8, binary=["+","-","*","/"], unary=["sin","exp","sqrt"], deterministic=True),
                   python=sys.version, platform=bench.platform.platform(),
                   dependencies={p.split("==")[0]:version(p.split("==")[0]) for p in
                                 (ROOT/"requirements.txt").read_text().splitlines() if "==" in p},
                   source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(work).glob("*.py")})
        start = time.perf_counter()
        try:
            X, V, T, y, v, t = bench.make_split(engine, seed, 500)
            assert (len(X),len(V),len(T)) == (300,100,100)
            row["observations"] = dict(zip(("X","validation_X","evaluation_X","y","validation_y","evaluation_y"),
                                            [a.tolist() for a in (X,V,T,y,v,t)]))
            counter = itertools.count()
            def factory():
                return bench.build_configured_pysr(Path(work)/str(seed)/str(next(counter)), seed, 100, 60)
            if integrated:
                from phase4_reconstruction import UnifiedReconstructor, ReconstructionConfig
                model = UnifiedReconstructor(factory, ReconstructionConfig(**config, iterations=100, timeout_seconds=60))
                model.fit(X,y,V,v,engine.feature_names)
                base = model.model
            else:
                model = base = bench.ConditionalSymbolicModel(model_factory=factory, **config)
                model.fit(X,y,engine.feature_names,V,v)
            row["fit_seconds"] = time.perf_counter()-start
            pred = model.predict(T)
            restored = model.predict_from_export(T)
            logic = model.export_logic()
            row.update(logic=logic, predictions=pred.tolist(), exported_predictions=restored.tolist(),
                       max_export_error=float(abs(pred-restored).max()), metrics=bench.compute_metrics(t,pred),
                       thresholds=bench.threshold_metrics(base.discovered_rules, engine.truth_thresholds, engine),
                       recovery=bench.evaluate_branch_recovery(logic,engine,T,t), status="completed")
            from juliacall import Main
            row["julia"] = str(Main.VERSION)
            json.dumps(row, allow_nan=False)
        except Exception as exc:
            row.update(status="failed", error=repr(exc))
            print(repr(exc))
        row["seconds"] = time.perf_counter()-start
        print(path, row.get("metrics"), row["seconds"])
        path.write_text(json.dumps(row, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv)>1:
        pilot(*sys.argv[1:])
    else:
        for revision in ("0e74d0d","3ba010e"):
            snapshot(revision)
