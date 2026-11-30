# CeSR v0.14 Windows quickstart

The new application lets you describe a prediction task, upload labelled data, train within a time budget, and download a fitted model. **Core setup is enough to use it.** Julia, specialist signal packages, and a language model are optional.

The supplied Windows scripts were inspected during development, but this release has not been run natively on Windows in the current validation environment. Linux tests do not replace that platform check.

## Upgrade an existing CeSR folder

Use this route if your existing CeSR project has a working `.venv\Scripts\python.exe` with 64-bit Python 3.11 or 3.12.

1. Close the old CeSR browser session and its running terminal. Keep a copy of any source files you have edited yourself.
2. Extract the v0.14 download to a temporary folder. Copy the **contents of the v0.14 project folder** into your existing CeSR project folder, replacing the old source and launcher files. The project folder is the one containing `app.py`, `cesr.py`, and `pyproject.toml`.
3. Keep the existing `.venv`, your data, and saved outputs in place. Do not copy a virtual environment from the extracted folder or move an old `.venv` into a different folder; virtual environments can contain absolute paths.
4. Double-click **`UPGRADE_CESR_WINDOWS.bat`** in the updated project folder. It calls core setup, reuses that folder's compatible `.venv`, and runs an editable package update with the current requirements.
5. When setup reports **Core ready**, double-click **`START_CESR_WINDOWS.bat`**.

This is an update of the environment you already use. It does not delete or recreate a compatible `.venv`, remove optional packages, delete model/data files, initialize Julia, or run a long benchmark suite. Pip may install or replace dependencies where v0.14 requirements differ, and internet access can be needed for those downloads.

If you prefer to keep the old release fully isolated, extract v0.14 into a separate folder and follow the fresh-install steps. Install a new environment there; leave the old environment with its old project.

## Fresh installation

1. Install a **64-bit Python 3.11 or 3.12** from [python.org](https://www.python.org/downloads/windows/) if you do not already have one. Selecting the installer option that makes Python available from a terminal can simplify troubleshooting.
2. Extract the project into a writable folder, for example `C:\CeSR\CeSR_v0_14`. Do not launch it from inside the ZIP archive.
3. Double-click **`UPGRADE_CESR_WINDOWS.bat`** or **`install_windows.bat`**. With no existing environment, core setup creates `.venv` and installs the project.
4. Double-click **`START_CESR_WINDOWS.bat`**. Keep the launcher terminal open while using the browser application.

The installer tries the Windows `py` launcher, `python`, `python3`, and typical per-user Python installation paths. It accepts only 64-bit Python 3.11/3.12. If an existing `.venv` uses another version or architecture, it stops and leaves it unchanged; create a separate project folder using a supported interpreter.

## First complete run

1. In **Build a model**, choose **Try a mixed-table example** or another generated example.
2. Review its plain-language goal and interpreted training plan. Start with **Quick** if you only want to exercise the workflow.
3. Click the training button and wait for the actual search to finish.
4. Download the trained model ZIP and report. The displayed selection-validation score was used to choose the model; it is not a separate test result.
5. For your own work, switch to **Upload my data**, describe the prediction task, and upload a CSV/TSV, fixed-length univariate `.ts`, or `.npz` file containing `X` and `y`.
6. Confirm the target and input type. If examples come from repeated people/machines/recordings, assign the group column in advanced settings. If predicting later examples, assign the time column and a suitable chronological gap.
7. Train, then use **Use your model** to predict from a new file. Independent labelled test data can be supplied in the separate evaluation section after training.

Generated examples are demonstrations of the interface and search, not public benchmark results. Unresolved task questions must be resolved before the training button is enabled. Download a result before changing the input or goal: the application clears stale results to keep the displayed model matched to its training configuration.

## Add optional methods only when useful

| What you want | Run in the same project folder |
| --- | --- |
| ROCKET-family methods, other specialist signal learners, and wavelets | `ENABLE_SIGNAL_MODELS_WINDOWS.bat` |
| PySR symbolic regression with its Julia search backend | `ENABLE_SYMBOLIC_WINDOWS.bat` |
| Both groups | `install_windows.bat full` from Command Prompt |

These scripts reuse the same environment. The ordinary signal extra does not include `pycatch22`, because that package can require a local C compiler. To add canonical catch22/catch24 features deliberately, open Command Prompt in the project folder and run:

```bat
.venv\Scripts\python.exe -m pip install -e ".[signal_extra]"
```

Optional PySR initialization may download Julia and compile dependencies when first used. Installing the Python package alone does not prove the Julia backend works. After running `ENABLE_SYMBOLIC_WINDOWS.bat`, perform this explicit one-time readiness check from the project folder, before starting a normal search:

```bat
.venv\Scripts\python.exe scripts\verify_v14_optional_backends.py --pysr --pysr-timeout 600 --out reports\local_pysr_check.json
```

This allows up to ten minutes for an actual Julia-backed fit and portable-prediction check, using a 4,096 MB worker allowance. First initialization can take several minutes and still fail or time out depending on downloads, compilation, available memory, and platform. Read the terminal output and `reports\local_pysr_check.json`; a package installation alone is not a successful fit. Core setup never runs this check automatically.

For a subsequent symbolic run, set **Worker memory limit (MB)** in the dashboard's advanced settings to at least **4096**, provided the computer has enough available memory. Allow at least **90 seconds per trial** and at least **300 seconds overall**, increasing these as needed. In the CLI, example options `--memory-mb 4096 --trial-timeout 120 --budget 600` give additional room. A 2,048 MB worker cap and the CLI's default 30-second trial limit can be too small for Julia. These allowances do not guarantee that PySR will finish or discover a useful equation.

Sparse equation search and the compact CeSR EQL-style network are available through the core architecture without requiring PySR. Inspect failed trial details instead of repeatedly running a short search against a backend that has not completed setup.

The installer argument `full` selects the v0.14 `signal` and `symbolic` extras. The historical Python package extra named `full` remains for older research workflows and has a different dependency list.

## Use the command line

Open Command Prompt in the folder containing `cesr.py`. Using the full environment interpreter path avoids uncertainty over which Python is running:

```bat
.venv\Scripts\python.exe cesr.py inspect --data train.csv --target fault --goal "Predict fault type on new machines" --groups machine_id
.venv\Scripts\python.exe cesr.py train --data train.csv --target fault --goal "Predict fault type on new machines" --groups machine_id --budget 180 --out runs\fault_v14
.venv\Scripts\python.exe cesr.py predict --model runs\fault_v14\model --data new_rows.csv --out predictions.csv
.venv\Scripts\python.exe cesr.py score --model runs\fault_v14\model --data independent_test.csv --target fault --out evaluation.json
```

The training output folder must be new or empty. Add `--input-kind signal_window` for ordered signal sample columns, or `--input-kind tabular` for a feature table. Use `--metric balanced_accuracy` when equal class weighting matches your objective. See `train --help` for group/time, budget, tuning, equation, and deployment-constraint settings.

Quote paths containing spaces:

```bat
.venv\Scripts\python.exe cesr.py predict --model "C:\CeSR Models\fault_v14\model" --data "C:\My Data\new.csv" --out "C:\My Data\predictions.csv"
```

## Reuse a downloaded model

The dashboard ZIP contains a fitted pipeline, schema, report, search records, runtime code, integrity manifest, and dependency list. Keep the files together. You can predict with that ZIP or its extracted folder through the project CLI:

```bat
.venv\Scripts\python.exe cesr.py predict --model CeSR_trained_model.zip --data new_rows.csv --out predictions.csv
```

Alternatively, extract the ZIP into its own folder. With a compatible Python environment, run from that folder:

```bat
python -m pip install -r requirements-predict.txt
python predict.py --data new_rows.csv --out predictions.csv
```

The standalone prediction script accepts CSV. Required input columns are in `schema.json`; extra columns are ignored. The saved preprocessing is applied automatically, and prediction does not retrain the model. Do not edit bundle files before loading, because their hashes are checked.

Only load trusted model bundles: joblib uses Python pickle serialization. Original data files are not copied into the bundle, but fitted estimators can retain training examples or support vectors. A model export is not a guarantee that no information about training examples remains in fitted state.

## Troubleshooting

### The window says core dependencies are missing

Run `UPGRADE_CESR_WINDOWS.bat` from the project folder, then start CeSR again. The launcher does not silently install packages. Read the first pip error if setup fails; the final “could not finish” line is only a summary.

To run the equivalent command yourself:

```bat
.venv\Scripts\python.exe -m pip install -e .
```

### The installer cannot find Python

Install a supported 64-bit Python 3.11/3.12, or create the environment explicitly with its interpreter path:

```bat
"C:\Path\To\Python312\python.exe" -m venv .venv
UPGRADE_CESR_WINDOWS.bat
```

Use your actual installation path. The old `py` command is not required if another supported interpreter is found.

### The browser did not open

Look for the local URL in the launcher terminal and open it manually. You can also run:

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

If the usual port is occupied, specify a different local port:

```bat
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

### Training finishes with a baseline or a backend failure

A baseline result means the run did not establish a stronger predictor. Read the completed/failed trial table and report warnings. Confirm that the target and validation boundary are correct, check class balance, and distinguish dependency failures from a model that simply scored poorly. A small budget may not leave time to initialize a heavy optional backend. Increasing it gives more search opportunity but does not guarantee a better model.

### I use a different existing environment

Install the project in that environment, then start Streamlit directly through its Python. The launchers also accept `CESR_PYTHON` as a full interpreter path when the project has no `.venv`; the Windows launcher prefers the project's `.venv` when it exists. `install_windows.bat` manages only the project-local `.venv`.

### I need the previous CeSR application

```bat
.venv\Scripts\python.exe -m streamlit run legacy_app.py
```

The prior UI is preserved separately, and historical CLI commands remain. Older saved models may depend on their original environment; use the matching historical package versions when necessary. See [README_LEGACY_THROUGH_V0_13.md](README_LEGACY_THROUGH_V0_13.md) for historical material and [README_CESR_V0_14.md](README_CESR_V0_14.md) for the current architecture and scientific limitations.
