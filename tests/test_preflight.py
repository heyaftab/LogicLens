import sys
from collections import Counter
from pathlib import Path

import pytest

import phase5
from logiclens.experiments import digest, read, write, merge
from logiclens.domain import schema

ROOT = Path(__file__).resolve().parents[1]


def test_reviewed_evidence():
    old = read(ROOT/"results/phase4/quick.json")
    assert len(merge(old["records"])["records"]) == 12
    for seed in (42, 43, 44):
        a,b = [read(ROOT/f"reports/preflight/{rev}-{seed}.json") for rev in ("3ba010e","0e74d0d")]
        for key in ("observations", "predictions", "metrics", "thresholds", "config", "exported_predictions"):
            assert a[key] == b[key]
        for row in (a,b):
            assert row["status"] == "completed"
            assert row["predictions"] == row["exported_predictions"]
            assert row["recovery"]["exact_branch_recovery_fraction"] == 1
            assert [len(row["observations"][k]) for k in ("X","validation_X","evaluation_X")] == [300,100,100]


def test_approval(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["phase5.py","--member","A"])
    with pytest.raises(SystemExit, match="2"):
        phase5.main()


def test_manifest_and_merge_only_failed_shards(tmp_path, monkeypatch):
    plan = phase5.PLAN
    assert not set(plan["development"]).intersection(plan["evaluation"])
    source = phase5.source_hash()
    monkeypatch.setattr(phase5, "source_hash", lambda: source)
    deps = dict(line.split("==") for line in (ROOT/"requirements.txt").read_text().splitlines() if "==" in line)
    from logiclens.experiments import identity
    for member in plan["members"]:
        rows = []
        meta = dict(cpu_model=member, dependencies=deps, python=plan["python"],
                    julia=plan["julia"], source_hash=source)
        jobs = list(phase5.jobs(member))
        assert len(jobs) == 100
        assert set(Counter(j[:3] for j in jobs).values()) == {10}
        for job in jobs:
            cfg = phase5.config(job)
            domains = cfg["domains"]
            assert domains == schema(cfg["feature_names"], {k:v[2] for k,v in domains.items()},
                                     {k:v[:2] for k,v in domains.items()})
            row = dict(engine=job[0], config=cfg, config_hash=digest(cfg), status="failed",
                       error="synthetic test failure", metadata=meta, experiment_id=identity(job[0],cfg,meta))
            row["checksum"] = digest(row)
            rows.append(row)
        write(tmp_path/f"{member}.json", dict(member=member, manifest=digest(plan), records=rows))
    pooled = phase5.collect(tmp_path)
    for bundle in pooled.values():
        assert len(bundle["records"]) == bundle["failed"] == 200
        assert phase5.paired(bundle["records"])["macro_delta"] is None
    result = phase5.evaluate(pooled)
    assert len(result["recovery"]) == 40
    for summary in result["recovery"]:
        assert summary["success_rates"]["500"]["joint"]["rate"] == 0
        assert summary["success_rates"]["500"]["failed"] == 5
        assert summary["persistence"]["rate"] is None
        assert summary["mean_normalized_error_area"] is None
    data = read(tmp_path/"A.json")
    data["records"][-1]["status"] = "completed"
    write(tmp_path/"A.json", data)
    with pytest.raises(ValueError, match="held-out evaluation"):
        phase5.collect(tmp_path)
    data["records"].pop()
    write(tmp_path/"A.json", data)
    with pytest.raises(ValueError, match="Incomplete"):
        phase5.collect(tmp_path)


def test_paired_excludes_missing():
    rows = [dict(status="completed", engine=phase5.PLAN["evaluation"][0],
                 config=dict(seed=101,sampling=s,reconstruction=m), metrics=dict(normalized_mae=value))
            for (s,m),value in zip(phase5.PLAN["arms"], [.10,.15])]
    summary = phase5.paired(rows)
    assert summary["macro_delta"] is None
    result = summary["by_engine"][rows[0]["engine"]]
    assert result["missing"] == 4
    assert result["mean_delta"] == pytest.approx(.05)


def test_structural_diagnostics():
    rows = read(ROOT/"results/phase4/quick.json")["records"]
    results = phase5.diagnostics(rows + [{"status":"failed"}])
    assert len(results) == 12
    assert all(r["exact_branch_recovery_fraction"] == 0 for r in results.values())
