"""Post-fit Phase 5 evaluation. Read saved evidence only, never query the oracle."""
from math import isfinite
from numbers import Real
from statistics import mean

import numpy as np

from exported_logic import branches, path_mask, predict_logic


def boundary_checks(target, logic, evaluation):
    """Use the adjacent reference tiers, never a more distant nonempty tier."""
    from phase2_1_benchmark import ground_truth_branch_masks

    X = np.asarray(evaluation["X"], dtype=float)
    y = np.asarray(evaluation["y"], dtype=float)
    fitted = np.asarray(evaluation["predictions"], dtype=float)
    exported = predict_logic(logic, X)
    tiers = ground_truth_branch_masks(target, X)
    leaves = branches(logic)
    names = target.feature_names
    routing = [path_mask(X, names, leaf["decision_path"]) for leaf in leaves]

    def closest(mask, column, cutoff):
        indices = np.flatnonzero(mask)
        if not len(indices):
            return None
        i = int(indices[np.argmin(abs(column[indices] - cutoff))])
        leaf = next(leaf for leaf, hits in zip(leaves, routing) if hits[i])
        return dict(
            row_index=i, feature_value=float(column[i]), distance=float(abs(column[i]-cutoff)),
            leaf_id=leaf.get("leaf_id", "global"), oracle=float(y[i]),
            fitted=float(fitted[i]), exported=float(exported[i]),
            export_agrees=bool(np.isclose(fitted[i], exported[i], atol=1e-8, rtol=1e-8)),
            fitted_absolute_error=float(abs(fitted[i]-y[i])),
            exported_absolute_error=float(abs(exported[i]-y[i])),
        )

    # The frozen engines use ordered <= thresholds on a single feature.
    checks = []
    for index, truth in enumerate(target.truth_thresholds):
        column = X[:, names.index(truth["feature"])]
        cutoff = truth["value"]
        left = closest(tiers[index] & (column <= cutoff), column, cutoff)
        right = closest(tiers[index+1] & (column > cutoff), column, cutoff)
        checks.append(dict(**truth, left=left, right=right,
                           both_sides_observed=left is not None and right is not None))

    # Historical structure scoring uses doubles, while executable trees cast to float32.
    mismatch = np.zeros(len(X), dtype=bool)
    for leaf, hits in zip(leaves, routing):
        numeric = np.ones(len(X), dtype=bool)
        for rule in leaf["decision_path"]:
            left = X[:, names.index(rule["feature"])] <= rule["threshold"]
            numeric &= left if rule["operator"] == "<=" else ~left
        mismatch |= hits != numeric
    return dict(thresholds=checks, float32_routing_disagreements=np.flatnonzero(mismatch).tolist())


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def outcomes(row, structure):
    """None denotes unavailable evidence. False denotes an evaluated miss."""
    result = dict(fidelity=None, structural=None, joint=None, normalized_mae=None,
                  status=row["status"] if row else "missing")
    if not row or row["status"] != "completed":
        return result
    metrics = row["metrics"]
    error, r2 = metrics.get("normalized_mae"), metrics.get("r2")
    if finite(error):
        result["normalized_mae"] = error
    if (finite(error) and finite(r2) and finite(metrics.get("nonfinite_fallback_rows"))
            and isinstance(metrics.get("export_consistent"), bool)):
        result["fidelity"] = (metrics["export_consistent"] and metrics["nonfinite_fallback_rows"] == 0
                              and error <= .01 and r2 >= .95)
    keys = ("branch_coverage_fraction", "exact_branch_recovery_fraction", "threshold_f1")
    if structure and "diagnostic_error" not in structure and all(finite(structure.get(k)) for k in keys):
        result["structural"] = all(structure[k] == 1 for k in keys)
    if result["fidelity"] is not None and result["structural"] is not None:
        result["joint"] = result["fidelity"] and result["structural"]
    return result


def success_rates(points):
    rates = dict(assigned=len(points), failed=sum(p["status"] == "failed" for p in points),
                 missing=sum(p["status"] == "missing" for p in points))
    for name in ("fidelity", "structural", "joint"):
        hits = sum(p[name] is True for p in points)
        rates[name] = dict(successes=hits, rate=hits/len(points),
                           unavailable=sum(p[name] is None for p in points),
                           undefined_completed=sum(p["status"] == "completed" and p[name] is None
                                                   for p in points))
    return rates


def trajectory(early, late):
    a, b = early["joint"], late["joint"]
    first = 200 if a else 500 if b else None
    complete = a is not None and b is not None
    errors = [early["normalized_mae"], late["normalized_mae"]]
    area = mean(errors) if None not in errors else None
    return dict(by_budget={"200": early, "500": late}, first_success_budget=first,
                observation_status="observed" if first else "not_observed_by_500" if complete else "incomplete",
                both_joint_evaluable=complete, normalized_error_area=area)


def recovery_summary(plan, pooled):
    """Align by engine, arm and seed rather than relying on shard or row order."""
    index = {}
    for budget, bundle in pooled.items():
        for row in bundle["records"]:
            c = row["config"]
            key = (row["engine"], c["sampling"], c["reconstruction"], c["seed"], int(budget))
            index[key] = outcomes(row, bundle["structure"].get(row["experiment_id"]))

    missing = outcomes(None, None)
    summaries = []
    for engine in plan["evaluation"]:
        for sampling, method in plan["arms"]:
            group = (engine, sampling, method)
            paths = {}
            for seed in plan["seeds"]:
                points = [index.get((*group, seed, b), missing) for b in (200, 500)]
                paths[str(seed)] = trajectory(*points)
            rates = {b: success_rates([p["by_budget"][b] for p in paths.values()])
                     for b in ("200", "500")}
            followups = [p["by_budget"]["500"]["joint"] for p in paths.values()
                         if p["first_success_budget"] == 200]
            retained, lost = followups.count(True), followups.count(False)
            eligible = retained + lost
            persistence = dict(retained=retained, lost=lost, missing_followups=followups.count(None),
                               eligible=eligible, rate=retained/eligible if eligible else None)
            areas = [p["normalized_error_area"] for p in paths.values() if p["normalized_error_area"] is not None]
            summaries.append(dict(engine=engine, sampling=sampling, reconstruction=method,
                                  success_rates=rates, by_seed=paths, persistence=persistence,
                                  mean_normalized_error_area=mean(areas) if areas else None,
                                  area_pairs=len(areas)))
    return summaries
