"""Post-fit benchmark diagnostics only. Reuse saved labels without new oracle queries."""
import csv
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from business_engines import get_engine
from logiclens import export, predict_logic
from logiclens.experiments import read, merge
from phase2_1_benchmark import evaluate_branch_recovery

ROOT = Path(__file__).resolve().parent / "results/phase4"


def audit(row, directory):
    logic, cfg = row["logic"], row["config"]
    test = row["evaluation"]
    X, y = np.asarray(test["X"]), np.asarray(test["y"])
    assert len(X) == len(y) == row["evaluation_queries"]
    export(row, directory)
    function = runpy.run_path(str(directory/"predict.py"))["predict"]
    predicted = function(X)
    np.testing.assert_allclose(predicted, predict_logic(logic, X), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.mean(abs(predicted-y)), row["metrics"]["mae"], rtol=1e-8, atol=1e-8)
    engine = get_engine(row["engine"])
    branch = evaluate_branch_recovery(logic, engine, X, y)
    return dict(engine=engine.name, sampling=cfg["sampling"], method=cfg["reconstruction"],
                seed=cfg["seed"], selected=logic["selected"], seconds=row["seconds"],
                **{k: row["metrics"][k] for k in ("mae", "rmse", "r2", "validation_mae", "max_export_error")},
                **branch)


def main():
    records = read(ROOT/"quick.json")["records"]
    merge(records)
    rows = []
    held_out = {}
    with TemporaryDirectory() as work:
        for record in records:
            if "evaluation" not in record:
                journal = read(ROOT/"runs"/record["experiment_id"]/"observations.json")
                record["evaluation"] = journal["evaluation"][0]
            key = (record["engine"], record["config"]["seed"])
            assert held_out.setdefault(key, record["evaluation"]) == record["evaluation"]
            rows.append(audit(record, Path(work)))
    with (ROOT/"quick_summary.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} executable exports")


if __name__ == "__main__":
    main()
