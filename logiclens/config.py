import json
import platform
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version

from workflow import ROOT, load_mode
from phase3_1_active_learning import STRATEGIES
from runtime_config import detect_hardware, resolve_resource_settings, configure_process_environment, hardware_reproducibility

METHODS = ("signed_residual", "absolute_residual", "standard", "local_error", "pysr", "tree_sr")


def settings(mode, budget, seed, strategy, method, approved):
    if mode == "research" and not approved:
        raise PermissionError("Research mode requires explicit approval")
    overrides = json.loads((ROOT / "configs/integrated.json").read_text())
    cfg = {**load_mode(mode), **overrides[mode], **overrides["model"]}
    for key in ("seeds", "engines", "strategies", "checkpoints"):
        cfg.pop(key)
    if budget is not None:
        cfg["observation_budget"] = budget
    if method not in METHODS or strategy not in STRATEGIES or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Invalid strategy, reconstruction method or seed")
    weights = cfg["adaptive_weights"]
    if len(weights) != 3 or min(weights) < 0 or abs(sum(weights)-1) > 1e-8:
        raise ValueError("Invalid adaptive weights")
    if any(type(v) is not int or v < 1 for k, v in cfg.items() if k != "adaptive_weights"):
        raise ValueError("Mode parameters must be positive integers")
    n = cfg["observation_budget"] - cfg["validation_samples"]
    if not 2 <= cfg["initial_samples"] <= n <= cfg["candidate_pool_size"] or cfg["test_samples"] < 2:
        raise ValueError("Invalid sample counts or learning budget")
    return dict(cfg, bundle_version=2, mode=mode, seed=seed, sampling=strategy, reconstruction=method)


def resources(overrides, cfg, width):
    hw = detect_hardware()
    limits = resolve_resource_settings(hardware=hw, overrides=overrides or {})
    if set(overrides or {}) - set(vars(limits)) or limits.pysr_parallelism != "serial":
        raise ValueError("Use serial PySR and configure committee cpu_workers")
    memory = min(limits.memory_limit_mb * 2**20, hw.available_ram_bytes)
    chunk = memory // (64 * width * cfg["observation_budget"])
    if chunk < 1 or cfg["candidate_pool_size"] * width * 128 > memory:
        raise MemoryError("Numerical working set exceeds resource limits")
    from dataclasses import replace
    limits = replace(limits, julia_threads=1, cpu_workers=min(limits.cpu_workers, hw.logical_cpu_count),
                     chunk_size=min(chunk, limits.chunk_size))
    configure_process_environment(replace(limits, cpu_workers=1))
    return hardware_reproducibility(hw, limits)


def source_hash():
    files = ("phase2_models.py", "phase2_1_models.py", "phase3_1_active_learning.py",
             "phase4_reconstruction.py", "business_engines.py", "runtime_config.py",
             "experiment_workflow.py", "exported_logic.py", "workflow.py", "requirements.txt",
             "configs/integrated.json", "configs/execution_modes.json", "phase2_1_benchmark.py",
             "configs/phase5.json", "phase5.py")
    paths = [ROOT / f for f in files] + list((ROOT / "logiclens").glob("*.py"))
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in paths}
    return sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def metadata():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    cpu = platform.processor()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif sys.platform == "linux":
        try:
            cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        except (OSError, StopIteration):
            pass
    deps = {line.split("==")[0]: version(line.split("==")[0])
            for line in (ROOT / "requirements.txt").read_text().splitlines() if "==" in line}
    julia = str(sys.modules["juliacall"].Main.VERSION) if "juliacall" in sys.modules else None
    return dict(julia=julia, commit=commit, source_hash=source_hash(), python=platform.python_version(),
                dependencies=deps, cpu_model=cpu or "unknown")
