# LogicLens cross-platform setup

LogicLens supports CPU-only Python environments on macOS (Apple Silicon),
Windows 10/11 (Intel or AMD), and Linux. Python 3.11, 3.12, and 3.13 are
supported. The project does not require CUDA or a specific CPU vendor.

## Shared setup

Clone the repository and create a virtual environment from the repository root.
Do not modify source files for a particular operating system.

### macOS

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## PySR and Julia

PySR uses `juliacall` and can install a compatible Julia runtime automatically.
The first import may take several minutes and requires internet access.

If automatic Julia installation fails:

1. Install a supported Julia runtime.
2. Ensure `julia` is available on `PATH`.
3. Re-run `python verify_environment.py --strict`.

The project sets `JULIA_NUM_THREADS` from detected hardware resources before
PySR import. The default PySR configuration is serial to avoid oversubscribing
Julia and CPU cores.

## Environment verification

```bash
python verify_environment.py --json
python verify_environment.py --strict
```

The first command reports package versions and hardware resource settings. The
strict command fails if a required dependency or Julia runtime is unavailable.

## Execution modes

Quick mode is the default and is intended for implementation and debugging:

```bash
python workflow.py --mode quick
```

Development mode is a dry run unless explicitly requested:

```bash
python workflow.py --mode development --dry-run
python workflow.py --mode development --execute-development
```

Research mode is a dry run unless explicitly approved:

```bash
python workflow.py --mode research --dry-run
python workflow.py --mode research --approve-research
```

Research mode is intentionally gated because it is computationally expensive.

## Hardware overrides

Automatic resource settings can be overridden with a JSON file:

```bash
python workflow.py --mode quick --hardware-overrides configs/hardware_overrides.example.json
```

Environment variables are also supported:

- `LOGICLENS_CPU_WORKERS`
- `LOGICLENS_PYSR_PARALLELISM`
- `LOGICLENS_PYSR_PROCS`
- `LOGICLENS_JULIA_THREADS`
- `LOGICLENS_MEMORY_LIMIT_MB`
- `LOGICLENS_CHUNK_SIZE`

Hardware settings affect resource allocation only. Scientific parameters such
as seeds, observation budgets, model hyperparameters and checkpoints remain
defined in `configs/execution_modes.json`.

## Troubleshooting

### Julia import fails

- Confirm internet access for first-time Julia installation.
- Re-run `python verify_environment.py --strict`.
- On Windows, close and reopen the terminal after installing Julia.

### Out-of-memory errors

- Use Quick mode.
- Reduce `memory_limit_mb`, `chunk_size`, `cpu_workers`, or `pysr_procs`.
- Do not run multiple PySR searches concurrently.

### Windows multiprocessing errors

- Run scripts from a terminal, not an interactive notebook.
- Keep `if __name__ == "__main__"` guards.
- Prefer the default serial PySR configuration.

### macOS process limits

- Use the default serial PySR configuration.
- Reduce `cpu_workers` if the system reports process or thread limits.

### Dependency conflicts

- Recreate `.venv`.
- Install only `requirements.txt`.
- Use Python 3.11, 3.12, or 3.13.

## Reproducibility

Run:

```bash
python verify_environment.py --json
```

The report records operating system, architecture, CPU counts, RAM, Python,
Julia, dependency versions and resource settings. Runtime measurements remain
hardware-dependent and should not be compared as bit-for-bit identical results.
