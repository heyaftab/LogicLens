"""Reanalyse the frozen Phase 3.1 archive without oracle calls or model fitting."""
import json
from collections import Counter

from phase3_1_benchmark import (
    ROOT, area_under_learning_curve, cohort, paired_comparisons, recovery_stability
)


def main():
    records = json.loads((ROOT / "results/phase3_1/experiment_results.json").read_text())
    output = ROOT / "results/phase4"
    output.mkdir(exist_ok=True)
    audit = []
    for index, row in enumerate(records):
        item = {k: row.get(k) for k in ("engine", "strategy", "seed", "status", "adaptive_weights")}
        item.update(source_index=index, cohort=cohort(row))
        curve = row.get("learning_curve", [])
        item.update(recovery_stability(curve))
        for metric in ("symbolic_r2", "exact_branch_recovery_fraction"):
            item["auc_" + metric] = area_under_learning_curve(curve, metric)
        audit.append(item)
    (output / "phase31_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    pairs = paired_comparisons(records)
    pairs.to_csv(output / "phase31_pairs.csv", index=False)
    summary = pairs.groupby(["engine", "strategy", "metric"]).difference_vs_random.agg(["count", "mean"])
    summary.to_csv(output / "phase31_summary.csv")
    print(Counter((r["cohort"], r["status"]) for r in audit), len(pairs)//4)


if __name__ == "__main__":
    main()
