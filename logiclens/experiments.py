"""Atomic experiment bundles and strict scientific compatibility checks."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from business_engines import get_engine
from experiment_workflow import ExperimentCache
from exported_logic import branches
from .config import metadata, settings
from .engine import reconstruct
from .verification import export

digest = ExperimentCache.key


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def identity(engine, cfg, meta):
    return digest([engine, cfg, meta["source_hash"], meta["dependencies"]])


def run(root, engine, sampling, method, seed, mode, budget, approved=False, limits=None):
    target = get_engine(engine)
    cfg = settings(mode, budget, seed, sampling, method, approved)
    cfg.update(domains={k: list(v) for k, v in target.domains.items()}, feature_names=target.feature_names)
    meta = metadata()
    key = identity(engine, cfg, meta)
    directory = Path(root)/key
    path = directory/"record.json"
    checkpoint = directory/"observations.json"
    if path.exists():
        cached = read(path)
        if cached["status"] == "completed":
            merge([cached])
            export(cached, directory)
            return cached
    journal = read(checkpoint) if checkpoint.exists() else {}
    try:
        record = reconstruct(
            target.truth_function, target.feature_names,
            {k: v[2] for k, v in target.domains.items()}, {k: v[:2] for k, v in target.domains.items()},
            observation_budget=budget, sampling=sampling, reconstruction=method, seed=seed, mode=mode,
            resource_limits=limits, approve_research=approved,
            _journal=journal, _save=lambda: write(checkpoint, journal),
        )
        record.update(engine=engine, experiment_id=key)
        if identity(engine, record["config"], record["metadata"]) != key:
            raise ValueError("Source or configuration changed during run")
        export(record, directory)
        write(path, record)
        return record
    except Exception as exc:
        write(path, dict(engine=engine, experiment_id=key, status="failed", config=cfg,
                         config_hash=digest(cfg), metadata=meta, error=f"{type(exc).__name__}: {exc}",
                         saved_queries={k: sum(len(b["y"]) for b in v) for k, v in journal.items()}))
        raise


def merge(records):
    seen, schemas, groups = set(), {}, defaultdict(list)
    reference = None
    for row in records:
        cfg, meta = row["config"], row["metadata"]
        key = identity(row["engine"], cfg, meta)
        if row["status"] != "completed" or row["config_hash"] != digest(cfg) or key != row["experiment_id"]:
            raise ValueError("Failed or inconsistent experiment record")
        if key in seen:
            raise ValueError(f"Duplicate experiment {key}")
        seen.add(key)
        protocol = {k: v for k, v in cfg.items() if k not in (
            "domains", "feature_names", "seed", "sampling", "reconstruction")}
        signature = digest([protocol, meta["source_hash"], meta["dependencies"], meta["julia"]])
        if reference is not None and reference != signature:
            raise ValueError("Incompatible experiment configurations")
        reference = signature
        schema = [cfg["domains"], cfg["feature_names"]]
        if schemas.setdefault(row["engine"], schema) != schema:
            raise ValueError("Incompatible feature schema")
        if (row["learning_queries"] != cfg["observation_budget"] or
                row["evaluation_queries"] != cfg["test_samples"] or
                row["validation_queries"] != cfg["validation_samples"] or
                not row["metrics"]["export_consistent"]):
            raise ValueError("Invalid query counts or export verification")
        group = (row["engine"], cfg["sampling"], cfg["reconstruction"])
        formula = [(r["decision_path"], r["expression"]) for r in branches(row["logic"])]
        groups[group].append(digest(formula))
    stability = [{"group": group, "seeds": len(values),
                  "modal_formula_fraction": max(Counter(values).values())/len(values) if len(values)>1 else None}
                 for group, values in groups.items()]
    return {"records": records, "formula_stability": stability}
