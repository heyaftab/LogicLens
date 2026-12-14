"""Plan, execute one approved shard, or validate and pool complete Phase 5 shards."""
import argparse
from pathlib import Path
from statistics import mean

from business_engines import get_engine
from logiclens.config import ROOT, settings, source_hash, metadata, resources
from logiclens.evaluation import boundary_checks, finite, recovery_summary
from logiclens.experiments import digest, merge, prepare_backend, read, run, write

PLAN = read(ROOT/"configs/phase5.json")


def jobs(member):
    # Keep a matched block on the same machine. Rotate engines across hosts by seed.
    for i, engine in enumerate(PLAN["evaluation"]):
        for j, seed in enumerate(PLAN["seeds"]):
            if PLAN["members"][(i+j) % len(PLAN["members"])] == member:
                for budget in PLAN["budgets"]:
                    for sampling, method in PLAN["arms"]:
                        yield engine, seed, budget, sampling, method


def config(job):
    engine, seed, budget, sampling, method = job
    target = get_engine(engine)
    cfg = settings("research", budget, seed, sampling, method, True)
    return dict(cfg, domains={k:list(v) for k,v in target.domains.items()}, feature_names=target.feature_names)


def check_environment(meta):
    pins = dict(line.split("==") for line in (ROOT/"requirements.txt").read_text().splitlines() if "==" in line)
    if (meta["dependencies"] != pins or meta["source_hash"] != source_hash()
            or any(meta[k] != PLAN[k] for k in ("python", "julia"))):
        raise ValueError("Phase 5 source or runtime mismatch")


def execute(member, root):
    work = root/member
    resources({"cpu_workers": 1}, config(next(jobs(member))), 4)
    prepare_backend()
    check_environment(metadata())
    rows = []
    for engine, seed, budget, sampling, method in jobs(member):
        row = run(work, engine, sampling, method, seed, "research", budget, True,
                  {"cpu_workers": 1}, keep_failure=True, resume_failed=False)
        rows.append(row)
        print(len(rows), engine, seed, budget, sampling, method, row["status"], row.get("error",""), flush=True)
    write(root/f"{member}.json", dict(member=member, manifest=digest(PLAN), records=rows))
    return sum(row["status"] == "failed" for row in rows)


def collect(root):
    by_budget = {b:[] for b in PLAN["budgets"]}
    held = {}
    for member in PLAN["members"]:
        shard = read(root/f"{member}.json")
        if shard["member"] != member or shard["manifest"] != digest(PLAN):
            raise ValueError("Wrong shard or manifest")
        expected = {digest([job[0], config(job)]) for job in jobs(member)}
        for row in shard["records"]:
            check_environment(row["metadata"])
            cfg = row["config"]
            key = digest([row["engine"], cfg])
            if key not in expected:
                raise ValueError("Unexpected or duplicate job")
            expected.remove(key)
            if row["status"] == "completed":
                ev = row.get("evaluation")
                if not isinstance(ev, dict) or any(ev.get(k) is None for k in ("X", "y", "predictions")):
                    raise ValueError("Completed job lacks held-out evaluation evidence")
                split = digest([row["evaluation"][k] for k in ("X","y")] +
                               [row["observations"][k] for k in ("validation_X","validation_y")])
                if held.setdefault((row["engine"], cfg["seed"]), split) != split:
                    raise ValueError("Validation or evaluation split differs across arms or budgets")
            by_budget[cfg["observation_budget"]].append(row)
        if expected:
            raise ValueError(f"Incomplete shard {member}: {len(expected)} missing")
    return {str(b):merge(rows) for b, rows in by_budget.items()}


def paired(rows):
    values = {}
    for r in rows:
        c = r["config"]
        if r["status"] == "completed":
            key = (r["engine"], c["seed"], c["sampling"], c["reconstruction"])
            values[key] = r["metrics"].get(PLAN["primary"])
    a,b = [PLAN["arms"][i] for i in PLAN["primary_arms"]]
    result = {}
    for engine in PLAN["evaluation"]:
        differences = {}
        for seed in PLAN["seeds"]:
            x,y = [values.get((engine,seed,*arm)) for arm in (a,b)]
            if finite(x) and finite(y):
                differences[str(seed)] = x-y
        result[engine] = dict(deltas=differences, missing=len(PLAN["seeds"])-len(differences),
                              mean_delta=mean(differences.values()) if differences else None)
    means = [v["mean_delta"] for v in result.values()]
    return dict(by_engine=result, macro_delta=mean(means) if None not in means else None)


def diagnostics(rows):
    """Truth is accessible only after fitting and selection."""
    import numpy as np
    from phase2_1_benchmark import evaluate_branch_recovery, threshold_metrics
    results = {}
    for row in rows:
        if row["status"] != "completed":
            continue
        target = get_engine(row["engine"])
        logic, ev = row["logic"], row["evaluation"]
        rules = [rule for leaf in logic["leaves"] for rule in leaf["decision_path"]]
        try:
            results[row["experiment_id"]] = {
                **threshold_metrics(rules, target.truth_thresholds, target),
                **evaluate_branch_recovery(logic, target, np.asarray(ev["X"]), np.asarray(ev["y"])),
            }
        except Exception as exc:
            results[row["experiment_id"]] = {"diagnostic_error": repr(exc)}
    return results


def evaluate(pooled):
    """Enrich validated bundles without mutating checksummed records."""
    for bundle in pooled.values():
        rows = bundle["records"]
        bundle["paired"] = paired(rows)
        bundle["structure"] = diagnostics(rows)
        boundaries = bundle["boundaries"] = {}
        for row in rows:
            if row["status"] != "completed":
                continue
            try:
                checks = boundary_checks(get_engine(row["engine"]), row["logic"], row["evaluation"])
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                checks = {"diagnostic_error": f"{type(exc).__name__}: {exc}"}
            boundaries[row["experiment_id"]] = checks
    return dict(plan=PLAN, by_budget=pooled, recovery=recovery_summary(PLAN, pooled),
                primary=pooled[str(PLAN["primary_budget"])]["paired"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/phase5"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--member", choices=PLAN["members"])
    action.add_argument("--merge", action="store_true")
    parser.add_argument("--approve-research", action="store_true")
    args = parser.parse_args()
    if args.member:
        if not args.approve_research:
            parser.error("Wait for approval before executing Research Mode")
        failures = execute(args.member, args.root)
        print("Recorded failures:", failures)
        if failures:
            raise SystemExit(1)
    elif args.merge:
        write(args.root/"merged.json", evaluate(collect(args.root)))
    else:
        print("Source", source_hash(), "manifest", digest(PLAN))
        for member in PLAN["members"]:
            print(member, len(list(jobs(member))), "planned jobs")


if __name__ == "__main__":
    main()
