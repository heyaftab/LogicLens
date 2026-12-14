import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass(frozen=True)
class HardwareInfo:
    operating_system: str
    os_release: str
    architecture: str
    logical_cpu_count: int
    physical_cpu_count: int
    available_ram_bytes: int
    available_ram_gb: float


@dataclass(frozen=True)
class ResourceSettings:
    cpu_workers: int
    pysr_parallelism: str
    pysr_procs: int
    julia_threads: int
    memory_limit_mb: int
    chunk_size: int


def detect_hardware() -> HardwareInfo:
    logical = psutil.cpu_count(logical=True) or 1
    physical = psutil.cpu_count(logical=False) or logical
    available_ram = psutil.virtual_memory().available
    return HardwareInfo(
        operating_system=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine() or platform.architecture()[0],
        logical_cpu_count=int(logical),
        physical_cpu_count=int(physical),
        available_ram_bytes=int(available_ram),
        available_ram_gb=round(available_ram / (1024**3), 3),
    )


def _environment_override(name: str, converter):
    value = os.environ.get(name)
    if value is None:
        return None
    return converter(value)


def resolve_resource_settings(
    hardware: HardwareInfo | None = None,
    overrides: dict[str, Any] | None = None,
) -> ResourceSettings:
    hardware = hardware or detect_hardware()
    overrides = overrides or {}
    ram_gb = hardware.available_ram_gb

    if ram_gb < 8:
        default_cpu_workers = 1
        default_memory_limit_mb = 2048
        default_chunk_size = 128
    elif ram_gb < 16:
        default_cpu_workers = 1
        default_memory_limit_mb = 4096
        default_chunk_size = 256
    else:
        default_cpu_workers = min(2, hardware.logical_cpu_count)
        default_memory_limit_mb = 8192
        default_chunk_size = 512

    defaults = {
        "cpu_workers": default_cpu_workers,
        "pysr_parallelism": "serial",
        "pysr_procs": 1,
        "julia_threads": min(2, hardware.logical_cpu_count),
        "memory_limit_mb": default_memory_limit_mb,
        "chunk_size": default_chunk_size,
    }
    environment = {
        "cpu_workers": _environment_override(
            "LOGICLENS_CPU_WORKERS",
            int,
        ),
        "pysr_parallelism": _environment_override(
            "LOGICLENS_PYSR_PARALLELISM",
            str,
        ),
        "pysr_procs": _environment_override(
            "LOGICLENS_PYSR_PROCS",
            int,
        ),
        "julia_threads": _environment_override(
            "LOGICLENS_JULIA_THREADS",
            int,
        ),
        "memory_limit_mb": _environment_override(
            "LOGICLENS_MEMORY_LIMIT_MB",
            int,
        ),
        "chunk_size": _environment_override(
            "LOGICLENS_CHUNK_SIZE",
            int,
        ),
    }
    values = defaults.copy()
    for key, value in environment.items():
        if value is not None:
            values[key] = value
    for key, value in overrides.items():
        if key in values:
            values[key] = value

    values["cpu_workers"] = max(1, int(values["cpu_workers"]))
    values["pysr_procs"] = max(1, int(values["pysr_procs"]))
    values["julia_threads"] = max(1, int(values["julia_threads"]))
    values["memory_limit_mb"] = max(256, int(values["memory_limit_mb"]))
    values["chunk_size"] = max(32, int(values["chunk_size"]))
    if values["pysr_parallelism"] not in {
        "serial",
        "multithreading",
        "multiprocessing",
    }:
        raise ValueError(
            "pysr_parallelism must be serial, multithreading, or multiprocessing."
        )
    if values["pysr_parallelism"] == "serial":
        values["pysr_procs"] = 1

    return ResourceSettings(**values)


def load_hardware_overrides(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Hardware overrides must be a JSON object.")
    return data


def configure_process_environment(settings: ResourceSettings) -> None:
    os.environ["PYTHON_JULIACALL_THREADS"] = str(settings.julia_threads)
    os.environ["JULIA_NUM_THREADS"] = str(settings.julia_threads)
    os.environ["OMP_NUM_THREADS"] = str(settings.cpu_workers)
    os.environ["MKL_NUM_THREADS"] = str(settings.cpu_workers)
    os.environ["OPENBLAS_NUM_THREADS"] = str(settings.cpu_workers)
    os.environ["NUMEXPR_NUM_THREADS"] = str(settings.cpu_workers)


def hardware_reproducibility(
    hardware: HardwareInfo,
    settings: ResourceSettings,
) -> dict:
    return {
        "hardware": asdict(hardware),
        "resource_settings": asdict(settings),
    }
