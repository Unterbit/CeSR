# CeSR v0.15 installation and upgrades

**Install core first, then launch `app.py`.** Core includes Model Studio, ordinary tabular and signal-feature models, Optuna, and the built-in equation routes. Heavyweight specialist backends are opt-in. No hosted API account, language-model weights, Node.js, or frontend build is required.

Use 64-bit Python **3.12** for the release validation environment. The package accepts Python 3.11 or newer, but optional packages may not supply wheels for every newer Python, OS, or processor. The supplied scripts prefer Python 3.12/3.11 when creating an environment and accept an existing compatible 64-bit Python 3.11+ interpreter.

The current validation environment is Linux with Python 3.12. Windows batch scripts have been reviewed, but native Windows/macOS installation and execution were not completed here. If an optional package has no compatible distribution, keep using core or choose a separately supported Python environment.

## Windows: fresh installation

1. Install 64-bit Python 3.12 if needed, including its Python launcher or terminal access.
2. Extract CeSR into a writable folder, such as `C:\CeSR\CeSR_v0_15`. The project folder contains `app.py`, `cesr.py`, and `pyproject.toml`. Do not run directly inside the ZIP viewer.
3. Double-click **`UPGRADE_CESR_WINDOWS.bat`** or **`install_windows.bat`**. Both default to core setup. When no `.venv` exists, setup creates it and installs the project there.
4. Wait for **CeSR core ready** and read any preceding errors. Then double-click **`START_CESR_WINDOWS.bat`**.
5. Keep the terminal open. The browser should open `http://127.0.0.1:8765`; open that address manually if needed.

From Command Prompt, the equivalent is:

```bat
cd /d "C:\CeSR\CeSR_v0_15"
install_windows.bat core
START_CESR_WINDOWS.bat
```

The installer searches the Windows `py` launcher, terminal Python commands, and common per-user Python 3.12/3.11 paths. A Python interpreter must be runnable and 64-bit. An existing `.venv` is not deleted or replaced when it fails the compatibility check.

## Linux and macOS: fresh installation

Open a terminal in the extracted project folder:

```bash
bash setup_unix.sh
bash launch_unix.sh
```

Setup creates `.venv` only when the path is absent. It reuses a usable existing environment. If your Python installation lacks `venv`, install that component through the provider of your Python installation and retry deliberately; a partly created environment is left in place for inspection.

To choose the interpreter used to create a **new** environment:

```bash
CESR_SETUP_PYTHON=/absolute/path/to/python3.12 bash setup_unix.sh
```

`CESR_SETUP_PYTHON` does not replace an existing `.venv`. `CESR_PYTHON`, described below, selects the interpreter for launch rather than installation.

## Upgrade while preserving a working environment

1. Stop active training, close the old server, and preserve important model bundles and any source changes you made yourself.
2. Extract the new release into a temporary folder. Copy its project source and launcher files into the existing project folder, replacing the old versions. Keep your existing `.venv`, `workspace/`, datasets, and saved output directories in place.
3. Run `UPGRADE_CESR_WINDOWS.bat` on Windows or `bash setup_unix.sh core` on Unix.
4. Launch with `START_CESR_WINDOWS.bat` or `bash launch_unix.sh`.

The installer runs an editable package update in the same `.venv`. It does not recreate a compatible environment, delete saved work, remove optional packages merely because core was selected, initialize Julia, or run training. Pip can install or replace dependencies to satisfy the current requirements. A reused environment is therefore not a frozen copy of the old software stack.

For historical models that depend on older versions, keep their original project/environment intact and install v0.15 in a separate folder. Virtual environments can contain absolute paths: do not move an old `.venv` into a new folder and expect it to remain portable. Do not copy a virtual environment from someone else's computer.

An incompatible or incomplete `.venv` causes setup to stop with an explanation. The script never deletes it to force progress. Repair it deliberately or use another project folder with a fresh environment.

## Use an environment you already manage

The project-local installers manage `.venv`. For Conda, another virtual environment, or another managed Python installation, install directly with that environment's interpreter:

```bash
python -m pip install -e .
python app.py
```

The launchers also accept `CESR_PYTHON`. An explicitly supplied interpreter takes priority over the project `.venv` on both platforms. It must already contain the installed package and core dependencies.

Windows Command Prompt:

```bat
set "CESR_PYTHON=C:\Environments\cesr\Scripts\python.exe"
START_CESR_WINDOWS.bat
```

Unix:

```bash
CESR_PYTHON=/absolute/path/to/environment/bin/python bash launch_unix.sh
```

Launchers check the core imports and start the application; they do not install packages or silently switch to another interpreter after a failed check.

## Ports, browser opening, and saved work

The app binds to `127.0.0.1` and uses port 8765. Both platform launchers forward the app's options:

```bat
START_CESR_WINDOWS.bat --port 8766 --no-browser
```

```bash
bash launch_unix.sh --port 8766 --no-browser
```

Then open `http://127.0.0.1:8766`. Use a port from 1024 to 65535. Closing the browser tab does not stop the server. Press Ctrl+C in the terminal to stop it; active training is interrupted, while saved plans and completed run files remain.

By default, uploads and runs are saved under the project's `workspace/` directory. Choose another location **before launch** if needed:

```bat
set "CESR_WORKSPACE=D:\CeSR_Workspace"
START_CESR_WINDOWS.bat
```

```bash
CESR_WORKSPACE=/absolute/path/to/cesr_workspace bash launch_unix.sh
```

Keep that directory when upgrading if you want Studio to find its existing runs. Failed or interrupted jobs retain diagnostics, but are not resumed automatically. A different workspace starts a separate run history.

## Optional backends

Run installers from the project folder and close the server before changing its environment. Adding one group retains other installed groups. Separate invocations can add several groups; direct pip commands can combine extras in one quoted list.

| Capability | Windows installer argument | Unix installer argument | Direct installation in your selected Python |
| --- | --- | --- | --- |
| Core only | `core` | `core` | `python -m pip install -e .` |
| ROCKET-family, specialist aeon signal learners, wavelets | `signal` | `signal` | `python -m pip install -e ".[signal]"` |
| FreshPRINCE via aeon + TSFresh; aeon also supplies TSF | `reference` | `reference` | `python -m pip install -e ".[reference]"` |
| Hydra and MR-Hydra, including Torch | `hydra` | `hydra` | `python -m pip install -e ".[hydra]"` |
| ResNet and InceptionTime signal classifiers, including TensorFlow | `deep` | `deep` | `python -m pip install -e ".[deep]"` |
| PySR and its Julia-backed equation search | `symbolic` | `symbolic` | `python -m pip install -e ".[symbolic]"` |
| Canonical catch22/catch24 feature backend | `signal-extra` | `signal-extra` | `python -m pip install -e ".[signal_extra]"` |

For example:

```bat
install_windows.bat signal
install_windows.bat reference
```

```bash
bash setup_unix.sh signal
bash setup_unix.sh reference
```

Or, with the intended environment active:

```bash
python -m pip install -e ".[signal,reference]"
```

The existing `ENABLE_SIGNAL_MODELS_WINDOWS.bat` and `ENABLE_SYMBOLIC_WINDOWS.bat` shortcuts still call the corresponding modes. `signal_extra` is also accepted as an installer alias for `signal-extra`.

For compatibility, installer mode **`full` still means `signal` + `symbolic`**. It does not mean all v0.15 optional groups and does not request Torch or TensorFlow. The historical package extra literally named `full` has a different legacy dependency list; use the explicit extras above for a reproducible v0.15 installation.

### Choose downloads and resources deliberately

- **Core** is enough for the browser, common learners, signal feature engineering, sparse equations, and the compact EQL-style adaptation.
- **Signal/reference** add specialist methods. FreshPRINCE's comprehensive feature extraction can still be expensive; adding its implementation does not ensure a short trial completes.
- **Hydra** adds Torch. **Deep** adds TensorFlow. These can be large downloads and can consume more memory and startup time than a short CPU trial allows. They are not needed to launch or use core. Installing these extras is not a GPU-driver setup procedure.
- **Symbolic** installs the Python PySR package. Its first real initialization can download Julia and compile packages. Do readiness work separately from a short search.
- **Signal-extra** may require a C compiler when the platform has no compatible `pycatch22` wheel.

Compatibility rules can exclude an installed family for a particular task, metric, or group/time split. The interpretation and audit distinguish those restrictions from an absent dependency. Do not interpret package detection alone as a completed model fit or published-reference reproduction.

## Verify optional backends

Use the same interpreter for verification and launch. The commands below use `python` for readability; substitute `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Unix when the environment is not activated.

### 1. Check installed requirements and catalogue

```bash
python -m pip check
python cesr.py catalog --input-kind signal_window --json
```

`pip check` detects declared dependency conflicts. The catalogue reports which dependencies are detectable; it does not fit every listed method or promise they are compatible with every dataset.

### 2. Opt in to real reference-adapter integration checks

Install the test extra only if you want these developer checks:

```bash
python -m pip install -e ".[test]"
python -m pytest tests/test_v15_search_reference_adapters.py -m slow -q
```

This command tests installed FreshPRINCE, TSF, Hydra, MR-Hydra, ResNet, and InceptionTime adapters on generated small data, with CV, a refit, and saved-model prediction. Missing dependencies are **skipped**, so read the pass/skip counts. Test forest sizes are reduced, and deep checks use one epoch; these are execution checks, not accuracy or publication benchmarks. Each adapter has a 150-second worker deadline and a 4,096 MiB memory allowance. Run when you can spare the resources, rather than alongside an accuracy experiment.

For older signal adapters, the preserved verification script remains available:

```bash
python scripts/verify_v14_optional_backends.py --timeout 60 --out reports/local_signal_checks.json
```

The historical script name is intentional. It exercises installed signal adapters on generated data and records unavailable backends separately.

### 3. Explicit PySR/Julia readiness

After installing `symbolic`, run:

```bash
python scripts/verify_v14_optional_backends.py --pysr --pysr-timeout 600 --out reports/local_pysr_check.json
```

This permits up to ten minutes for a real Julia-backed fit and portable-prediction check, with a 4,096 MiB worker allowance. It can download software during first initialization. Read the resulting status and error; installing the Python package is not evidence that Julia completed initialization. Core setup does not run this automatically.

For subsequent symbolic training, allow adequate worker memory and trial time on your machine. A CLI example is `--memory-mb 4096 --trial-timeout 180 --budget 600`; those limits are allowances rather than guarantees. The current CLI default is only 30 seconds per trial, while Studio presets use their own limits.

## Predict outside the Studio

Downloaded model bundles contain a fitted pipeline, schema, dependency list, runtime source, and integrity manifest. Keep those files together. With the project installed:

```bash
python cesr.py predict --model CeSR_trained_model.zip --data new_rows.csv --out predictions.csv
```

Or extract the bundle and use a separate compatible prediction environment from that directory:

```bash
python -m pip install -r requirements-predict.txt
python predict.py --data new_rows.csv --out predictions.csv
```

The standalone `predict.py` accepts CSV; the project CLI also supports compatible signal/NPZ input. Image bundles include `predict_images.py` and specific instructions in `README.txt`. Use recorded dependency versions for the selected model, including optional backends when present. Prediction applies saved preprocessing and does not retrain.

Only load trusted model bundles because joblib uses executable Python serialization. Integrity hashes detect modified files but do not establish the author's trustworthiness. Fitted models can contain information about training examples even when the original input files are not bundled.

## Local privacy

The normal Studio workflow processes your uploaded data locally, with no hosted LLM or paid API. Static interface assets are served by the same local app. Uploads, plans, model files, prediction files, and evaluation results remain in `CESR_WORKSPACE` until you manage them.

Installing packages and initializing optional Julia software can require internet access. Research dataset-download commands are separate network operations. The supplied loopback service is intended for a local user; it is not a public hosting or multi-user authentication system.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Core dependencies are missing | Run the core installer in the project folder. For `CESR_PYTHON`, install `-e .` with that exact interpreter. Read the first pip/import error. |
| Existing `.venv` is incompatible or incomplete | Leave it intact for investigation; use a new project folder/environment or repair it deliberately. Do not let an upgrade erase historical work. |
| Python cannot create `venv` | Check that your Python distribution includes its virtual-environment module and that the folder is writable. |
| Browser does not open | Visit the printed `http://127.0.0.1:8765` address manually. Keep the terminal open. |
| Port is already in use | Use `--port 8766`, then open that port. Both launchers forward the option. |
| Optional method is unavailable | Check its extra, current Python/platform support, and the catalogue reason. Restart Studio after installation. |
| Optional model repeatedly times out | Read the timeout phase, completed folds, and resource limits. Complete backend initialization first; then adjust the budget if justified. |
| Run returns a baseline | The run did not establish an eligible improvement. Inspect data roles, metric, candidate failures, coverage, and validation before deciding whether to allocate more time. |
| Old instructions say to run Streamlit with `app.py` | For v0.15 use `python app.py`. The previous interface is `python -m streamlit run research_app.py`. |

For search and evaluation interpretation, continue with the [workflow guide](../README_CESR_V0_15.md) and [audit guide](AUDIT_GUIDE_V15.md). Historical documentation and requirement snapshots describe their original releases, not the default v0.15 installation.
