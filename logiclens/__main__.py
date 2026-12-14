import argparse
import itertools
from pathlib import Path

from experiment_workflow import ProgressReporter
from phase3_1_active_learning import STRATEGIES
from runtime_config import load_hardware_overrides
from workflow import load_mode
from .config import METHODS
from .experiments import merge, read, run, write


def main():
    parser = argparse.ArgumentParser(description="LogicLens CPU reconstruction")
    parser.add_argument("--mode", choices=["quick", "development", "research"], default="quick")
    parser.add_argument("--engines", nargs="+")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--method", choices=METHODS, default="signed_residual")
    parser.add_argument("--approve-research", action="store_true")
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("results/phase4/runs"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merge", type=Path, nargs="+")
    args = parser.parse_args()
    if args.merge:
        if not args.output or args.output in args.merge:
            parser.error("Choose a separate --output file")
        rows = []
        for path in args.merge:
            data = read(path)
            rows.extend(data.get("records", [data]))
        write(args.output, merge(rows))
        return
    if args.mode == "research" and not args.approve_research:
        parser.error("Explicit research approval required")
    cfg = load_mode(args.mode)
    methods = [(s, args.method) for s in (args.strategies or cfg["strategies"])]
    if args.compare:
        if args.strategies or args.method != "signed_residual":
            parser.error("--compare fixes the six methods")
        methods = [(s, "signed_residual") for s in ("random", "diversity", "query_by_committee", "adaptive_hybrid")]
        methods += [("random", "pysr"), ("random", "tree_sr")]
    jobs = list(itertools.product(args.engines or cfg["engines"], args.seeds or cfg["seeds"], methods))
    limits = load_hardware_overrides(args.resources)
    progress = ProgressReporter(len(jobs), "LogicLens")
    rows = []
    try:
        for engine, seed, (sampling, method) in jobs:
            row = run(args.root, engine, sampling, method, seed, args.mode, args.budget,
                      args.approve_research, limits, keep_failure=True)
            rows.append(row)
            if row["status"] == "failed":
                print(engine, seed, sampling, method, row["error"], flush=True)
                progress.update()
                continue
            print(engine, seed, sampling, method, row["logic"]["selected"], row["metrics"],
                  row["learning_queries"], "learning queries,", row["evaluation_queries"], "test queries,",
                  round(row["seconds"], 3), "seconds", row["limitations"], args.root/row["experiment_id"], flush=True)
            progress.update()
    finally:
        progress.close()
    if args.output:
        write(args.output, merge(rows))
    if any(row["status"] == "failed" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
