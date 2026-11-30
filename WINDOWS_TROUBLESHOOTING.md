# ParetoSignal v0.4 - Windows setup fixes

## The error: `'py' is not recognized`

The original `install_windows.bat` assumed the Windows `py` launcher existed. The new installer tries `py -3.12`, `py -3.11`, `python`, `python3` and common python.org installation paths. You do **not** need to install the launcher separately if a compatible Python 3.11/3.12 interpreter is accessible.

1. Open a new Command Prompt and run `python --version`.
2. If Python 3.11 or 3.12 is reported, run `install_windows.bat` in this extracted project folder.
3. If Python cannot be found, install a 64-bit Python 3.12/3.11 from https://www.python.org/downloads/windows/ and select Add Python to PATH if offered. Close and reopen Command Prompt, then re-run the installer.
4. If an old `.venv` was created with a wrong Python version, rename `.venv` to `.venv_old` and retry. Do not delete project files or benchmarks.

## What the installer does

`install_windows.bat` defaults to the full dependencies in `requirements-full.txt`: FLAML AutoML, PySR, PyWavelets and tslearn DTW. This avoids treating the Linux-specific pinned dependency list (`requirements-tested.txt`) as a guaranteed Windows lockfile. It uses a project-local `.venv`, runs core tests, and checks optional integrations with `scripts/doctor.py`. Julia may require a first-time download and precompile. A failed optional smoke check is reported clearly; it does not mean baseline functionality is unavailable.

Run `install_core_windows.bat` for a smaller baseline installation if full dependencies fail. Run `launch_windows.bat` to start the dashboard. `compare_smoke_windows.bat` checks the five competitor arms (some may be unavailable in core mode). Only proceed to `compare_full_windows.bat` when smoke tests and optional integrations succeed.

Run `diagnose_windows.bat` for environment diagnostics. Never assume results are scientifically validated until the actual benchmarks have completed successfully on your machine.

If `python` opens the Microsoft Store or says it isn't found, Windows App Execution Aliases may be intercepting `python.exe`. Using an official compatible Python installation and selecting the PATH option is the simplest remedy.

## Windows-specific caveats

- **Full experimental results in the archive were produced under Linux** and should not be reported as Windows measurements.
- The ZIP cannot bundle Julia, PySR or FLAML themselves: they are installed by pip, and Julia may be downloaded on first use.
- For reproducibility, capture machine specifications, Python/package versions, random seeds and experiment settings in each exported report.
- FLAML/PySR dependency or compilation failures can be diagnosed in `validation/dependency_checks.json` and the terminal log.
