import argparse
import csv
import json
from pathlib import Path

from experiment_workflow import ResultMerger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge distributed LogicLens experiment results."
    )
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--key-fields",
        nargs="+",
        default=["engine", "strategy", "seed"],
    )
    parser.add_argument(
        "--format",
        choices=["json", "csv"],
        default="json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.format == "json":
        records = ResultMerger.merge_json_files(
            args.input,
            args.key_fields,
        )
    else:
        records = ResultMerger.merge_csv_files(
            args.input,
            args.key_fields,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "json":
        args.output.write_text(
            json.dumps(records, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        fieldnames = list(records[0].keys()) if records else []
        with args.output.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
