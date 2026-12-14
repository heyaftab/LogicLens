import json
import sys
from pathlib import Path

from experiment_workflow import (
    CheckpointManager,
    ExperimentCache,
    run_subprocess,
    safe_process_pool,
)
from runtime_config import (
    HardwareInfo,
    resolve_resource_settings,
)
from workflow import load_mode


def double(value: int) -> int:
    return value * 2


def test_hardware_override_changes_resource_allocation() -> None:
    hardware = HardwareInfo(
        operating_system="Test",
        os_release="1",
        architecture="test",
        logical_cpu_count=8,
        physical_cpu_count=4,
        available_ram_bytes=16 * 1024**3,
        available_ram_gb=16.0,
    )

    settings = resolve_resource_settings(
        hardware=hardware,
        overrides={
            "cpu_workers": 1,
            "julia_threads": 1,
            "memory_limit_mb": 1024,
            "chunk_size": 128,
        },
    )

    assert settings.cpu_workers == 1
    assert settings.julia_threads == 1
    assert settings.memory_limit_mb == 1024
    assert settings.chunk_size == 128


def test_execution_modes_are_separate_and_deterministic() -> None:
    quick = load_mode("quick")
    development = load_mode("development")
    research = load_mode("research")

    assert quick["seeds"] == [42]
    assert quick["candidate_pool_size"] < development["candidate_pool_size"]
    assert development["candidate_pool_size"] < research[
        "candidate_pool_size"
    ]
    assert quick["iterations"] < development["iterations"]
    assert development["iterations"] < research["iterations"]


def test_experiment_cache_and_checkpoint_resume(tmp_path: Path) -> None:
    cache = ExperimentCache(tmp_path / "cache")
    checkpoint = CheckpointManager(tmp_path / "checkpoint.json")
    config = {"experiment": "test", "seed": 42}
    result = {"status": "completed", "r2": 1.0}

    cache.set(config, result)
    checkpoint.add(cache.key(config), result)

    assert cache.get(config) == result
    assert checkpoint.contains(cache.key(config))
    assert checkpoint.get(cache.key(config)) == result

    restored = CheckpointManager(tmp_path / "checkpoint.json")
    assert restored.contains(cache.key(config))


def test_quick_mode_dry_run_config(tmp_path: Path) -> None:
    config = load_mode("quick")
    output = {
        "mode": "quick",
        "status": "dry_run",
        "scientific_config": config,
    }
    path = tmp_path / "quick.json"
    path.write_text(json.dumps(output), encoding="utf-8")

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["scientific_config"]["seeds"] == [42]
    assert loaded["scientific_config"]["candidate_pool_size"] == 200


def test_spawn_process_pool_and_subprocess() -> None:
    results = safe_process_pool(
        double,
        [(1,), (2,), (3,)],
        workers=2,
    )
    completed = run_subprocess(
        [sys.executable, "-c", "print('ok')"],
    )

    assert results == [2, 4, 6]
    assert completed.stdout.strip() == "ok"
