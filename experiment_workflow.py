import hashlib
import json
import csv
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from tqdm import tqdm


@dataclass
class ProfileResult:
    component: str
    seconds: float


class RuntimeProfiler:
    def __init__(self) -> None:
        self.records = []

    def profile(
        self,
        component: str,
        function: Callable,
    ):
        started = time.perf_counter()
        result = function()
        seconds = time.perf_counter() - started
        self.records.append(
            ProfileResult(component=component, seconds=seconds)
        )
        return result

    def to_dict(self) -> dict:
        return {
            record.component: record.seconds
            for record in self.records
        }


class ExperimentCache:
    def __init__(self, cache_directory: Path) -> None:
        self.cache_directory = cache_directory
        self.cache_directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(config: dict) -> str:
        serialized = json.dumps(
            config,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def path(self, config: dict) -> Path:
        return self.cache_directory / f"{self.key(config)}.json"

    def get(self, config: dict) -> dict | None:
        path = self.path(config)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, config: dict, result: dict) -> None:
        path = self.path(config)
        path.write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )


class CheckpointManager:
    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.completed = {}
        if checkpoint_path.is_file():
            data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.completed = {
                item["key"]: item["result"]
                for item in data
            }

    def contains(self, key: str) -> bool:
        return key in self.completed

    def get(self, key: str) -> dict:
        return self.completed[key]

    def add(self, key: str, result: dict) -> None:
        self.completed[key] = result
        records = [
            {"key": completed_key, "result": value}
            for completed_key, value in self.completed.items()
        ]
        self.checkpoint_path.write_text(
            json.dumps(records, indent=2) + "\n",
            encoding="utf-8",
        )


class IncrementalWriter:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.records = []
        if output_path.is_file():
            self.records = json.loads(
                output_path.read_text(encoding="utf-8")
            )

    def add(self, result: dict) -> None:
        self.records.append(result)
        self.output_path.write_text(
            json.dumps(self.records, indent=2) + "\n",
            encoding="utf-8",
        )


class ResultMerger:
    @staticmethod
    def merge_records(
        records: list[dict],
        key_fields: list[str],
    ) -> list[dict]:
        merged = {}
        for record in records:
            key = tuple(
                json.dumps(record.get(field), sort_keys=True)
                for field in key_fields
            )
            merged[key] = record
        return list(merged.values())

    @staticmethod
    def merge_json_files(
        paths: list[Path],
        key_fields: list[str],
    ) -> list[dict]:
        records = []
        for path in paths:
            records.extend(
                json.loads(Path(path).read_text(encoding="utf-8"))
            )
        return ResultMerger.merge_records(records, key_fields)

    @staticmethod
    def merge_csv_files(
        paths: list[Path],
        key_fields: list[str],
    ) -> list[dict]:
        records = []
        for path in paths:
            with Path(path).open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                records.extend(csv.DictReader(handle))
        return ResultMerger.merge_records(records, key_fields)


class ProgressReporter:
    def __init__(
        self,
        total: int,
        description: str,
    ) -> None:
        self.progress = tqdm(
            total=total,
            desc=description,
            unit="experiment",
            leave=True,
        )

    def update(self, completed: int = 1) -> None:
        self.progress.update(completed)

    def close(self) -> None:
        self.progress.close()


def safe_process_pool(
    function: Callable,
    arguments: list,
    workers: int,
) -> list:
    if workers <= 1:
        return [function(*args) for args in arguments]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
    ) as executor:
        futures = [
            executor.submit(function, *args)
            for args in arguments
        ]
        return [future.result() for future in futures]


def run_subprocess(
    command: list[str],
    cwd: Path | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
