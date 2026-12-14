import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from experiment_workflow import (
    CheckpointManager,
    ExperimentCache,
    IncrementalWriter,
    ProgressReporter,
    RuntimeProfiler,
)
from runtime_config import (
    configure_process_environment,
    detect_hardware,
    hardware_reproducibility,
    load_hardware_overrides,
    resolve_resource_settings,
)


ROOT = Path(__file__).resolve().parent
MODES_PATH = ROOT / "configs" / "execution_modes.json"
RESULTS_DIR = ROOT / "results" / "workflow"


def load_mode(mode: str) -> dict:
    modes = json.loads(MODES_PATH.read_text(encoding="utf-8"))
    if mode not in modes:
        raise ValueError(f"Unknown execution mode: {mode}")
    return modes[mode]


def run_quick(
    config: dict,
    resource_settings,
    resume: bool,
    use_cache: bool,
    hardware_overrides: Path | None,
) -> dict:
    from business_engines import get_engine
    from phase3_1_benchmark import run_strategy

    output_directory = RESULTS_DIR / "quick"
    output_directory.mkdir(parents=True, exist_ok=True)
    cache = ExperimentCache(output_directory / "cache")
    checkpoint = CheckpointManager(
        output_directory / "checkpoint.json"
    )
    writer = IncrementalWriter(
        output_directory / "experiment_results.json"
    )
    profiler = RuntimeProfiler()
    records = []
    progress = ProgressReporter(
        total=len(config["strategies"]),
        description="Quick mode",
    )
    try:
        for strategy in config["strategies"]:
            scientific_config = {
                "mode": "quick",
                "engine": config["engines"][0],
                "strategy": strategy,
                "seed": config["seeds"][0],
                "candidate_pool_size": config["candidate_pool_size"],
                "initial_samples": config["initial_samples"],
                "batch_size": config["batch_size"],
                "validation_samples": config["validation_samples"],
                "test_samples": config["test_samples"],
                "observation_budget": config["observation_budget"],
                "iterations": config["iterations"],
                "timeout_seconds": config["timeout_seconds"],
                "committee_size": config["committee_size"],
                "tree_count": config["tree_count"],
                "checkpoints": config["checkpoints"],
            }
            cache_config = {
                **scientific_config,
                "resources": resource_settings.__dict__,
            }
            cache_key = cache.key(cache_config)
            if resume and checkpoint.contains(cache_key):
                record = checkpoint.get(cache_key)
            elif use_cache and cache.get(cache_config) is not None:
                record = cache.get(cache_config)
            else:
                record = profiler.profile(
                    f"{strategy}_run",
                    lambda: run_strategy(
                        get_engine(config["engines"][0]),
                        strategy,
                        config["seeds"][0],
                        config["iterations"],
                        config["timeout_seconds"],
                        checkpoint_reconstruction=True,
                        candidate_count=config["candidate_pool_size"],
                        max_budget=config["observation_budget"],
                        validation_count=config["validation_samples"],
                        test_count=config["test_samples"],
                        initial_samples=config["initial_samples"],
                        batch_size=config["batch_size"],
                        committee_size=config["committee_size"],
                        tree_count=config["tree_count"],
                        checkpoints=config["checkpoints"],
                        pysr_parallelism=resource_settings.pysr_parallelism,
                        pysr_procs=resource_settings.pysr_procs,
                        julia_threads=resource_settings.julia_threads,
                    ),
                )
                cache.set(cache_config, record)
                checkpoint.add(cache_key, record)
                writer.add(record)
            records.append(record)
            progress.update()
    finally:
        progress.close()

    result = {
        "mode": "quick",
        "scientific_config": config,
        "hardware_overrides": (
            str(hardware_overrides)
            if hardware_overrides is not None
            else None
        ),
        "records": records,
        "profiling": profiler.to_dict(),
    }
    (output_directory / "profile.json").write_text(
        json.dumps(profiler.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def run_configured_mode(
    mode: str,
    config: dict,
    resource_settings,
    resume: bool,
    use_cache: bool,
) -> dict:
    from business_engines import get_engine
    from phase3_1_benchmark import run_strategy

    output_directory = RESULTS_DIR / mode
    output_directory.mkdir(parents=True, exist_ok=True)
    cache = ExperimentCache(output_directory / "cache")
    checkpoint = CheckpointManager(
        output_directory / "checkpoint.json"
    )
    writer = IncrementalWriter(
        output_directory / "experiment_results.json"
    )
    profiler = RuntimeProfiler()
    records = []
    total = (
        len(config["engines"])
        * len(config["strategies"])
        * len(config["seeds"])
    )
    progress = ProgressReporter(total=total, description=mode)
    try:
        for engine_name in config["engines"]:
            for strategy in config["strategies"]:
                for seed in config["seeds"]:
                    scientific_config = {
                        "mode": mode,
                        "engine": engine_name,
                        "strategy": strategy,
                        "seed": seed,
                        "candidate_pool_size": config[
                            "candidate_pool_size"
                        ],
                        "initial_samples": config["initial_samples"],
                        "batch_size": config["batch_size"],
                        "validation_samples": config[
                            "validation_samples"
                        ],
                        "test_samples": config["test_samples"],
                        "observation_budget": config[
                            "observation_budget"
                        ],
                        "iterations": config["iterations"],
                        "timeout_seconds": config["timeout_seconds"],
                        "committee_size": config["committee_size"],
                        "tree_count": config["tree_count"],
                        "checkpoints": config["checkpoints"],
                    }
                    cache_config = {
                        **scientific_config,
                        "resources": resource_settings.__dict__,
                    }
                    cache_key = cache.key(cache_config)
                    if resume and checkpoint.contains(cache_key):
                        record = checkpoint.get(cache_key)
                    elif use_cache and cache.get(cache_config) is not None:
                        record = cache.get(cache_config)
                    else:
                        record = profiler.profile(
                            f"{engine_name}_{strategy}_run",
                            lambda: run_strategy(
                                get_engine(engine_name),
                                strategy,
                                seed,
                                config["iterations"],
                                config["timeout_seconds"],
                                checkpoint_reconstruction=True,
                                candidate_count=config[
                                    "candidate_pool_size"
                                ],
                                max_budget=config["observation_budget"],
                                validation_count=config[
                                    "validation_samples"
                                ],
                                test_count=config["test_samples"],
                                initial_samples=config["initial_samples"],
                                batch_size=config["batch_size"],
                                committee_size=config["committee_size"],
                                tree_count=config["tree_count"],
                                checkpoints=config["checkpoints"],
                                pysr_parallelism=(
                                    resource_settings.pysr_parallelism
                                ),
                                pysr_procs=resource_settings.pysr_procs,
                                julia_threads=(
                                    resource_settings.julia_threads
                                ),
                            ),
                        )
                        cache.set(cache_config, record)
                        checkpoint.add(cache_key, record)
                        writer.add(record)
                    records.append(record)
                    progress.update()
    finally:
        progress.close()

    result = {
        "mode": mode,
        "scientific_config": config,
        "records": records,
        "profiling": profiler.to_dict(),
    }
    (output_directory / "profile.json").write_text(
        json.dumps(profiler.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def dry_run(mode: str, config: dict) -> dict:
    return {
        "mode": mode,
        "status": "dry_run",
        "scientific_config": config,
        "message": (
            "No full research experiment was executed. "
            "Use --execute-development or --approve-research explicitly."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LogicLens cross-platform workflows."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "development", "research"],
        default="quick",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--hardware-overrides", type=Path)
    parser.add_argument("--execute-development", action="store_true")
    parser.add_argument("--approve-research", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_mode(args.mode)
    hardware = detect_hardware()
    overrides = load_hardware_overrides(args.hardware_overrides)
    resource_settings = resolve_resource_settings(
        hardware=hardware,
        overrides=overrides,
    )
    configure_process_environment(resource_settings)

    if args.dry_run:
        result = dry_run(args.mode, config)
    elif args.mode == "quick":
        result = run_quick(
            config,
            resource_settings,
            resume=args.resume,
            use_cache=not args.no_cache,
            hardware_overrides=args.hardware_overrides,
        )
    elif args.mode == "development" and args.execute_development:
        result = run_configured_mode(
            args.mode,
            config,
            resource_settings,
            resume=args.resume,
            use_cache=not args.no_cache,
        )
    elif args.mode == "research" and args.approve_research:
        result = run_configured_mode(
            args.mode,
            config,
            resource_settings,
            resume=args.resume,
            use_cache=not args.no_cache,
        )
    else:
        result = dry_run(args.mode, config)

    result["reproducibility"] = hardware_reproducibility(
        hardware,
        resource_settings,
    )
    result["reproducibility"]["python"] = sys.version
    result["reproducibility"]["platform"] = platform.platform()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
