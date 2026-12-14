import argparse
import importlib
import json
import platform
import sys
from pathlib import Path

from runtime_config import (
    configure_process_environment,
    detect_hardware,
    hardware_reproducibility,
    resolve_resource_settings,
)


SUPPORTED_PYTHON = [(3, 12), (3, 13)]
REQUIRED_MODULES = [
    "numpy",
    "pandas",
    "sklearn",
    "sympy",
    "matplotlib",
    "pysr",
    "pmlb",
    "psutil",
    "tqdm",
]


def module_version(module_name: str) -> str:
    module = importlib.import_module(module_name)
    return str(getattr(module, "__version__", "unknown"))


def julia_version() -> str:
    try:
        from juliacall import Main

        return str(Main.VERSION)
    except (ImportError, AttributeError, RuntimeError):
        return "unavailable"


def verify(strict: bool = False) -> dict:
    hardware = detect_hardware()
    settings = resolve_resource_settings(hardware=hardware)
    configure_process_environment(settings)
    python_version = sys.version_info[:2]
    modules = {}
    errors = []
    for module_name in REQUIRED_MODULES:
        try:
            modules[module_name] = module_version(module_name)
        except Exception as error:
            modules[module_name] = "unavailable"
            errors.append(
                f"{module_name}: {type(error).__name__}: {error}"
            )
    julia = julia_version()
    if julia == "unavailable":
        errors.append("Julia runtime unavailable through juliacall.")
    if python_version not in SUPPORTED_PYTHON:
        errors.append(
            "Unsupported Python version; use Python 3.12 or 3.13."
        )
    result = {
        "ok": not errors,
        "python": platform.python_version(),
        "python_supported": python_version in SUPPORTED_PYTHON,
        "platform": platform.platform(),
        "julia": julia,
        "modules": modules,
        "errors": errors,
        "reproducibility": hardware_reproducibility(
            hardware,
            settings,
        ),
    }
    if strict and errors:
        raise RuntimeError("; ".join(errors))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify LogicLens cross-platform environment."
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify(strict=args.strict)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
