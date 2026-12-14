"""Independent prediction checks. No access to benchmark internals."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

import exported_logic
from exported_logic import branches, path_mask, predict_logic
from phase2_models import expression_complexity


def describe(logic, names, domains, train):
    logic.update(feature_names=names, domains=domains)
    for leaf in (logic["leaves"] or [logic]):
        path = leaf.setdefault("decision_path", [])
        mask = path_mask(train, names, path)
        leaf["training_observations"] = int(mask.sum())
        widths = []
        parent = np.ones(len(train), dtype=bool)
        for rule in path:
            field = rule["feature"]
            values = train[parent, names.index(field)]
            left = values.astype(np.float32).astype(float) <= rule["threshold"]
            low, high, _ = domains[field]
            if left.any() and (~left).any():
                widths.append(float((values[~left].min()-values[left].max())/(high-low)))
            parent &= path_mask(train, names, [rule])
        leaf["boundary_uncertainty"] = max(widths, default=None)
        leaf["feature_names"] = names
    return logic


def verify(model, logic, test, actual, budget):
    predicted = model.predict(test)
    restored = predict_logic(json.loads(json.dumps(logic)), test)
    if not np.allclose(predicted, restored, rtol=1e-8, atol=1e-8):
        raise ValueError("Selected model and serialized program disagree")
    errors = predicted - actual
    mae, rmse = float(np.mean(abs(errors))), float(np.sqrt(np.mean(errors**2)))
    span = float(np.ptp(actual))
    rules = branches(logic)
    hits = [int(path_mask(test, logic["feature_names"], r["decision_path"]).sum()) for r in rules]
    fallback_rows = 0
    runtime = exported_logic.ExportedLogicModel(logic["feature_names"], logic)
    for rule, fn in runtime.rules:
        mask = path_mask(test, logic["feature_names"], rule["decision_path"])
        with np.errstate(all="ignore"):
            raw = np.broadcast_to(fn(*test[mask].T), (int(mask.sum()),))
        fallback_rows += int((~np.isfinite(raw)).sum())
    return dict(
        mae=mae, rmse=rmse, normalized_mae=mae/span if span else None,
        normalized_rmse=rmse/span if span else None,
        r2=float(r2_score(actual, predicted)) if span else None,
        export_consistent=True, max_export_error=float(abs(predicted-restored).max()),
        branch_hits=hits, rule_coverage=sum(n > 0 for n in hits)/len(hits),
        nonfinite_fallback_rows=fallback_rows,
        boundary_uncertainty=max((r["boundary_uncertainty"] for r in rules
                                  if r["boundary_uncertainty"] is not None), default=None),
        expression_complexity=sum(expression_complexity(r["expression"]) for r in rules),
        validation_mae=logic["validation_error"], formula_stability=None,
        within_5pct_range_per_query=float(np.mean(abs(errors) <= .05*span)/budget) if span else None,
        exact_equivalence=None, approximate_equivalence=None,
    )


def export(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if "evaluation" in result:
        (directory / "evidence.json").write_text(
            json.dumps(result, allow_nan=False), encoding="utf8")
    logic = result["logic"]
    encoded = json.dumps(logic, indent=2, allow_nan=False)
    (directory / "logic.json").write_text(encoded, encoding="utf8")
    source = Path(exported_logic.__file__).read_text(encoding="utf8")
    source += f"\nimport json\nPROGRAM = json.loads({encoded!r})\n\ndef predict(X):\n    return predict_logic(PROGRAM, X)\n"
    (directory / "predict.py").write_text(source, encoding="utf8")
    intro = "Reject inputs outside " + str(logic["domains"]) + ". Compare float32 inputs to float64 thresholds."
    math, pseudo = [intro], [intro]
    for i, branch in enumerate(branches(logic)):
        condition = " and ".join(f"{r['feature']} {r['operator']} {r['threshold']}"
                                 for r in branch["decision_path"]) or "true"
        expr = branch["expression"]
        guard = branch.get("nonfinite_fallback")
        suffix = f" (if nonfinite use {guard})" if guard is not None else ""
        info = (f"n={branch['training_observations']}, validation MAE={branch['validation_error']}, "
                f"boundary gap={branch['boundary_uncertainty']}")
        math.append(f"{condition}  ⇒  y = {expr}{suffix}    [{info}]")
        pseudo.append(f"{'else if' if i else 'if'} {condition} then return {expr}{suffix}    # {info}")
    for filename, lines in [("math.txt", math), ("pseudocode.txt", pseudo)]:
        (directory / filename).write_text("\n".join(lines)+"\n", encoding="utf8")
