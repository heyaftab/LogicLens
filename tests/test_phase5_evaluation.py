"""Synthetic evidence only. No fitting, acquisitions or calls to engine truth functions."""
from dataclasses import replace
import sys

import pytest

from business_engines import get_engine
from exported_logic import predict_logic
from logiclens.evaluation import boundary_checks, outcomes, recovery_summary
from logiclens.experiments import read
import phase5


PERFECT = dict(branch_coverage_fraction=1., exact_branch_recovery_fraction=1., threshold_f1=1.)


def point(seed, error=.01, **metrics):
    return dict(status="completed", experiment_id=str(seed), engine="inventory_reorder",
                config=dict(seed=seed, sampling="random", reconstruction="signed_residual"),
                metrics=dict(dict(normalized_mae=error, r2=.95, export_consistent=True,
                                  nonfinite_fallback_rows=0), **metrics))


@pytest.mark.parametrize("change", [
    {"r2": .949}, {"normalized_mae": .01001}, {"nonfinite_fallback_rows": 1},
    {"export_consistent": False},
])
def test_fidelity_is_independent_of_structure(change):
    result = outcomes(point(1, **change), PERFECT)
    assert result["structural"] is True
    assert result["fidelity"] is result["joint"] is False


@pytest.mark.parametrize("key", list(PERFECT))
def test_approximate_recovery_does_not_replace_exact_branches(key):
    scores = dict(PERFECT, approximate_branch_recovery_fraction=1.)
    scores[key] = .99
    result = outcomes(point(1), scores)
    assert result["fidelity"] is True
    assert result["structural"] is result["joint"] is False


def test_unavailable_metrics():
    for value in (None, float("nan"), float("inf")):
        result = outcomes(point(1, value), PERFECT)
        assert result["fidelity"] is result["joint"] is result["normalized_mae"] is None
        assert result["structural"] is True
    for scores in (None, {}, {"diagnostic_error":"unavailable"}):
        result = outcomes(point(1), scores)
        assert result["structural"] is result["joint"] is None
        assert result["fidelity"] is True


def test_matched_denominators_persistence_and_area():
    plan = dict(evaluation=["inventory_reorder"], arms=[["random","signed_residual"]], seeds=range(1,6))
    early = [point(1), point(2), point(3), point(4, .04), point(5, .02)]
    late = [point(5, .03), point(4, 0.), dict(point(3), status="failed"), point(2, .02), point(1, .002)]
    scores = {str(i): PERFECT for i in plan["seeds"]}
    pooled = {"200": dict(records=early, structure=scores), "500": dict(records=late, structure=scores)}
    group, = recovery_summary(plan, pooled)
    assert group["persistence"] == dict(retained=1, lost=1, missing_followups=1, eligible=2, rate=.5)
    assert group["success_rates"]["200"]["joint"]["rate"] == .6
    rates = group["success_rates"]["500"]
    assert rates["failed"] == 1 and rates["fidelity"]["rate"] == .4
    assert rates["structural"]["rate"] == .8
    paths = group["by_seed"]
    assert paths["1"]["normalized_error_area"] == pytest.approx(.006)
    assert paths["2"]["first_success_budget"] == 200
    assert paths["3"]["normalized_error_area"] is None and group["area_pairs"] == 4
    assert paths["4"]["first_success_budget"] == 500
    assert paths["5"]["observation_status"] == "not_observed_by_500"
    assert paths["5"]["first_success_budget"] is None
    early.clear()
    late[0]["metrics"]["normalized_mae"] = None
    group, = recovery_summary(plan, pooled)
    assert group["success_rates"]["200"]["missing"] == 5
    assert group["success_rates"]["500"]["joint"]["undefined_completed"] == 1
    assert group["by_seed"]["5"]["observation_status"] == "incomplete"
    assert group["by_seed"]["4"]["first_success_budget"] == 500
    assert group["by_seed"]["4"]["both_joint_evaluable"] is False
    assert group["persistence"]["rate"] is group["mean_normalized_error_area"] is None


def fixture(cutoff=100):
    target = replace(get_engine("inventory_reorder"), truth_function=lambda _: pytest.fail("oracle queried"))

    def rule(op, value):
        return dict(feature="demand", operator=op, threshold=value)
    paths = [[rule("<=", cutoff)], [rule(">", cutoff), rule("<=", 300)], [rule(">", 300)]]
    leaves = [dict(leaf_id=i, expression=expr, decision_path=path)
              for i,(expr,path) in enumerate(zip(target.truth_branch_expressions, paths))]
    logic = dict(feature_names=target.feature_names, domains=target.domains,
                 selected="partitioned", leaves=leaves)
    return target, logic


def evidence(logic, values):
    X = [[v, 2., 1., 0.] for v in values]
    pred = predict_logic(logic, X).tolist()
    return dict(X=X, predictions=pred, y=pred.copy())


def test_boundaries_use_adjacent_tiers_and_executable_routing():
    target, logic = fixture()
    ev = evidence(logic, [400., 99., 100., 100.0000001, 200., 306., 299.])
    ev["y"][2] += 3
    result = boundary_checks(target, logic, ev)
    first, second = result["thresholds"]
    assert first["left"]["row_index"] == 2 and first["left"]["distance"] == 0
    assert first["left"]["export_agrees"] and first["left"]["fitted_absolute_error"] == 3
    assert result["float32_routing_disagreements"] == [3]
    assert first["right"]["leaf_id"] == 0
    assert second["left"]["row_index"] == 6 and second["right"]["distance"] == 6
    first, second = boundary_checks(target, logic, evidence(logic, [90., 310.]))["thresholds"]
    assert first["right"] is second["left"] is None
    assert not first["both_sides_observed"] and not second["both_sides_observed"]


def test_merged_json_primary_and_structural_diagnostics(monkeypatch, tmp_path):
    # Cutoff within tolerance but not identical. No test point in the gap.
    target, logic = fixture(101.)
    plan = dict(phase5.PLAN, evaluation=[target.name], seeds=[1], arms=phase5.PLAN["arms"][:2])
    monkeypatch.setattr(phase5, "PLAN", plan)
    pooled = {}
    for budget, error in (("200", .04), ("500", .002)):
        rows = []
        for sampling, method in plan["arms"]:
            row = point(1, .01 if sampling == "random" else error)
            row["config"]["sampling"] = sampling
            row.update(logic=logic, evaluation=evidence(logic, [99., 120., 299., 320.]),
                       experiment_id=sampling+budget)
            rows.append(row)
        pooled[budget] = dict(records=rows)
    monkeypatch.setattr(phase5, "collect", lambda root: pooled)
    monkeypatch.setattr(sys, "argv", ["phase5.py", "--root", str(tmp_path), "--merge"])
    phase5.main()
    saved = read(tmp_path/"merged.json")
    assert saved["primary"] == saved["by_budget"]["500"]["paired"]
    assert saved["primary"]["macro_delta"] == pytest.approx(-.008)
    assert saved["by_budget"]["200"]["paired"]["macro_delta"] == pytest.approx(.03)
    assert saved["recovery"][1]["by_seed"]["1"]["first_success_budget"] == 500
    assert saved["by_budget"]["500"]["boundaries"]["random500"]["thresholds"][0]["value"] == 100
    assert saved["by_budget"]["500"]["structure"]["random500"]["threshold_f1"] == 1.
    assert logic["leaves"][0]["decision_path"][0]["threshold"] == 101.


def test_global_predictor_does_not_imply_recovered_structure():
    target, logic = fixture()
    logic.update(selected="global", global_expression="1", leaves=[])
    ev = evidence(logic, [99., 110., 205., 310.])
    checks = boundary_checks(target, logic, ev)
    assert checks["thresholds"][0]["left"]["leaf_id"] == "global"
    row = dict(point(1), logic=logic, evaluation=ev)
    scores = phase5.diagnostics([row])["1"]
    assert scores["threshold_f1"] == scores["exact_branch_recovery_fraction"] == 0.
    assert outcomes(row, scores)["structural"] is False


def test_diagnostic_failure_preserves_error_area_and_marks_followup_missing():
    plan = dict(evaluation=["inventory_reorder"], arms=[["random", "signed_residual"]], seeds=[1])
    pooled = {"200": dict(records=[point(1)], structure={"1": PERFECT}),
              "500": dict(records=[point(1)], structure={"1": {"diagnostic_error": "test"}})}
    group, = recovery_summary(plan, pooled)
    assert group["mean_normalized_error_area"] == .01
    assert group["persistence"]["missing_followups"] == 1
    assert group["persistence"]["rate"] is None
    assert group["success_rates"]["500"]["structural"]["undefined_completed"] == 1
    assert group["success_rates"]["500"]["fidelity"]["rate"] == 1.


def test_assignment_ids_match_scientific_source():
    import csv
    from logiclens.config import ROOT
    from logiclens.experiments import identity

    plan = phase5.PLAN
    pins = dict(line.split("==") for line in (ROOT/"requirements.txt").read_text().splitlines() if "==" in line)
    meta = dict(source_hash=phase5.source_hash(), dependencies=pins,
                python=plan["python"], julia=plan["julia"])
    with (ROOT/"docs/research/assignments.csv").open(encoding="utf8") as handle:
        roster = list(csv.DictReader(handle))
    assert len(roster) == len({r["experiment_id"] for r in roster}) == 400
    expected = {(m, *j): identity(j[0], phase5.config(j), meta)
                for m in plan["members"] for j in phase5.jobs(m)}
    for r in roster:
        assert plan["team"][r["member"]] == r["owner"]
        key = (r["member"], r["engine"], int(r["seed"]), int(r["budget"]),
               r["acquisition"], r["reconstruction"])
        assert expected.pop(key) == r["experiment_id"]
    assert not expected
