"""Portable bundles for trusted experiments. Keep each working directory single-writer."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np

from business_engines import get_engine
from experiment_workflow import ExperimentCache
from exported_logic import branches
from .config import metadata, settings
from .engine import reconstruct
from .verification import export, verify

digest = ExperimentCache.key


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, indent=2, allow_nan=False)+"\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as temp:
        temp.write(encoded)
    Path(temp.name).replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def identity(engine, cfg, meta):
    keys = [engine, cfg, meta["source_hash"], meta["dependencies"]]
    if cfg.get("bundle_version"):
        keys += [meta["python"], meta["julia"]]
    return digest(keys)


def prepare_backend():
    # Resolve the actual runtime before selecting a cache, including a cold start.
    from dataclasses import replace
    from runtime_config import configure_process_environment, resolve_resource_settings, detect_hardware
    limits = resolve_resource_settings(hardware=detect_hardware(), overrides={})
    configure_process_environment(replace(limits, cpu_workers=1, julia_threads=1))
    import pysr
    return pysr


def run(root, engine, sampling, method, seed, mode, budget, approved=False, limits=None,
        *, keep_failure=False, resume_failed=True):
    target = get_engine(engine)
    cfg = settings(mode, budget, seed, sampling, method, approved)
    cfg.update(domains={k: list(v) for k, v in target.domains.items()}, feature_names=target.feature_names)
    prepare_backend()
    meta = metadata()
    key = identity(engine, cfg, meta)
    directory = Path(root)/key
    path = directory/"record.json"
    checkpoint = directory/"observations.json"
    journal, history = {}, []

    def save():
        write(checkpoint, dict(experiment_id=key, journal=journal, checksum=digest(journal)))

    try:
        if path.exists():
            cached = read(path)
            if cached["experiment_id"] != key:
                raise ValueError("Misplaced cache entry")
            merge([cached])
            if cached["status"] == "completed":
                export(cached, directory)
                return cached
            if not resume_failed:
                return cached
            prior = {k: v for k, v in cached.items() if k not in ("previous_failures", "checksum")}
            history = cached.get("previous_failures", []) + [prior]
        if checkpoint.exists():
            saved = read(checkpoint)
            if saved["experiment_id"] != key or digest(saved["journal"]) != saved["checksum"]:
                raise ValueError("Invalid checkpoint")
            journal = saved["journal"]
        record = reconstruct(
            target.truth_function, target.feature_names,
            {k: v[2] for k, v in target.domains.items()}, {k: v[:2] for k, v in target.domains.items()},
            observation_budget=budget, sampling=sampling, reconstruction=method, seed=seed, mode=mode,
            resource_limits=limits, approve_research=approved, _journal=journal, _save=save,
        )
        record.update(engine=engine, experiment_id=key, previous_failures=history)
        if identity(engine, record["config"], record["metadata"]) != key:
            raise ValueError("Environment or configuration changed during run")
        record["checksum"] = digest(record)
        export(record, directory)
        write(path, record)
        return record
    except Exception as exc:
        failure = dict(engine=engine, experiment_id=key, status="failed", config=cfg,
                       config_hash=digest(cfg), metadata=meta, error=f"{type(exc).__name__}: {exc}",
                       previous_failures=history, observations=journal)
        failure["checksum"] = digest(failure)
        # Preserve a suspect cache for diagnosis instead of replacing its contents.
        write(directory/"cache_failure.json" if path.exists() and not history else path, failure)
        if keep_failure:
            return failure
        raise


def replay(row):
    cfg, obs, ev = row["config"], row["observations"], row["evaluation"]
    n, v, t = (cfg[k] for k in ("observation_budget", "validation_samples", "test_samples"))
    inputs = []
    for data, prefix, count in ((obs, "", n-v), (obs, "validation_", v), (ev, "", t)):
        X, y = (np.asarray(data[prefix+k], dtype=float) for k in ("X", "y"))
        if (X.shape != (count, len(cfg["feature_names"])) or y.shape != (count,)
                or not np.isfinite(X).all() or not np.isfinite(y).all()):
            raise ValueError("Invalid observations")
        inputs.extend(map(tuple, X))
    if len(set(inputs)) != n+t:
        raise ValueError("Overlapping observations")
    if "predictions" not in ev and not cfg.get("bundle_version"):
        from exported_logic import predict_logic
        predictions = predict_logic(row["logic"], X)
    else:
        predictions = np.asarray(ev["predictions"], dtype=float)
    if predictions.shape != y.shape:
        raise ValueError("Invalid predictions")

    class SavedModel:
        def predict(self, _):
            return predictions

    scores = verify(SavedModel(), row["logic"], X, y, n)
    for name, value in scores.items():
        stored = row["metrics"][name]
        if value != stored and (value is None or stored is None or
                                not np.allclose(value, stored, atol=1e-8, rtol=1e-8)):
            raise ValueError(f"Cannot reproduce {name}")


def merge(records):
    records = list(records)
    seen, schemas, groups, counts, held = set(), {}, defaultdict(list), Counter(), {}
    reference = None
    for row in records:
        cfg, meta = row["config"], row["metadata"]
        key = identity(row["engine"], cfg, meta)
        if (row["status"] not in ("failed", "completed") or row["config_hash"] != digest(cfg)
                or key != row["experiment_id"] or (cfg.get("bundle_version") and
                row.get("checksum") != digest({k:v for k,v in row.items() if k != "checksum"}))):
            raise ValueError("Invalid or inconsistent experiment record")
        if key in seen:
            raise ValueError(f"Duplicate experiment {key}")
        seen.add(key)
        protocol = {k: v for k, v in cfg.items() if k not in (
            "domains", "feature_names", "seed", "sampling", "reconstruction")}
        signature = digest([protocol, meta["source_hash"], meta["dependencies"], meta["python"], meta["julia"]])
        if reference is not None and reference != signature:
            raise ValueError("Incompatible experiment configurations")
        reference = signature
        schema = [cfg["domains"], cfg["feature_names"]]
        if schemas.setdefault(row["engine"], schema) != schema:
            raise ValueError("Incompatible feature schema")
        group = (row["engine"], cfg["sampling"], cfg["reconstruction"])
        counts[group] += 1
        if row["status"] == "failed":
            if not row.get("error"):
                raise ValueError("Missing failure reason")
            continue
        if (row["learning_queries"] != cfg["observation_budget"] or
                row["evaluation_queries"] != cfg["test_samples"] or
                row["validation_queries"] != cfg["validation_samples"] or
                not row["metrics"]["export_consistent"]):
            raise ValueError("Invalid query counts or export verification")
        replay(row)
        split = digest([row["evaluation"][k] for k in ("X", "y")])
        if held.setdefault((row["engine"], cfg["seed"]), split) != split:
            raise ValueError("Unmatched evaluation data")
        groups[group].append(row)
    stability, summaries = [], []
    for group, total in counts.items():
        good = groups[group]
        formulas = [digest([(r["decision_path"], r["expression"]) for r in branches(x["logic"])])
                    for x in good]
        stability.append(dict(group=group, seeds=len(good), modal_formula_fraction=(
            max(Counter(formulas).values())/len(good) if len(good)>1 else None)))
        metrics = {}
        for name in ("mae", "normalized_mae", "rmse", "normalized_rmse", "r2"):
            values = [x["metrics"][name] for x in good if x["metrics"][name] is not None]
            metrics[name] = mean(values) if values else None
        summaries.append(dict(group=group, total=total, completed=len(good), failed=total-len(good),
                              failure_rate=(total-len(good))/total, successful_means=metrics))
    failed = sum(r["status"] == "failed" for r in records)
    return dict(records=records, formula_stability=stability, summaries=summaries, failed=failed,
                failure_rate=failed/len(records) if records else None)
