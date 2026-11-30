# CeSR v0.16: update once, then open and use it

**If CeSR v0.15 is already installed, use the Quick Update ZIP. You do not need to reinstall Python or your model libraries.** The update changes application source in the folder you already use. Your existing environment, saved runs, datasets, and model files stay in place.

## Existing Windows installation: the short route

1. Close the running CeSR terminal. Closing its browser tab alone does not stop the server.
2. Extract the complete **CeSR_v0_16_Quick_Update.zip** into a temporary folder. Do not run files from inside the ZIP viewer.
3. Double-click **APPLY_CESR_UPDATE.bat**.
4. Select your existing CeSR folder: the one containing `app.py`, `pyproject.toml`, and usually `.venv`.

The updater checks the files and your existing dependencies, applies the source changes, and opens CeSR. It does not run pip, recreate the environment, download models, or initialize Julia.

The Quick Update preserves the reports already in your installation. The full Model Studio ZIP includes the new machine-readable validation records; download that separately when you want to inspect the release evidence. You do not need to install or create another environment to read those records.

For a terminal-based launch, the equivalent command is:

```bat
APPLY_CESR_UPDATE.bat "C:\Path\To\Your\Existing\CeSR"
```

After this update, continue opening **START_CESR_WINDOWS.bat in that same existing folder**. The old `UPGRADE_CESR_WINDOWS.bat` shortcut now checks and opens the app; it no longer runs a package installer. Do not move or copy `.venv` into a different project directory.

The Windows folder chooser and batch wrappers are supplied, but native Windows execution was not available in the development environment. The underlying updater and its rollback behaviour were tested on Linux.

## Existing Linux/macOS installation

Close the old server and extract the complete Quick Update ZIP. From its extracted folder:

```bash
bash APPLY_CESR_UPDATE.sh /absolute/path/to/your/existing/CeSR
```

The script reuses that folder's `.venv/bin/python` and opens CeSR when the update succeeds. There are no package installation commands in this path.

For a separately managed environment, set `CESR_PYTHON` to its existing interpreter. An explicit selection takes precedence over `.venv` and is not silently replaced when it fails:

```bash
CESR_PYTHON=/path/to/environment/bin/python bash APPLY_CESR_UPDATE.sh /path/to/existing/CeSR
```

## What the source updater checks

- The selected folder is a CeSR workbench installation with a supported source version. This patch supports v0.15.0 and can be applied again to the same completed v0.16.0 update without rewriting files.
- Every payload file matches its recorded SHA-256 and size. Paths cannot escape the project or point into environments, workspaces, data, models, or saved runs.
- Existing source matches either the v0.15 release or the already-applied v0.16 file. Unexpected local edits are identified before any source is changed.
- The selected existing interpreter satisfies the unchanged dependency ranges used by Model Studio. Pandas 2.2.3 and Pandas 3.x both satisfy the declared Pandas requirement; no downgrade is requested by this updater.
- A recognizable CeSR server is not still running from the target folder.
- Original versions of touched source files are backed up. Each replacement is atomic, and a failed write or post-update Studio import triggers rollback.

The final application import checks real installed libraries. Streamlit is outside this Studio check because it belongs to the retained `research_app.py` interface. The full installer uses `scripts/check_runtime.py --all` to check every declared dependency, including Streamlit. Optional specialist packages are not installed or upgraded. A missing optional package continues to be shown as unavailable in the model catalogue.

Hashes detect accidental corruption or changed files. They do not establish the trustworthiness of an unknown update author; use the release supplied with this project.

## If an update stops

Read the specific message before repeating anything. An update failure is not an instruction to reinstall the entire environment.

| Message | Next step |
| --- | --- |
| Choose the existing CeSR folder | Select the project folder containing `app.py`, not the extracted patch folder or its `payload` directory. |
| CeSR is still running | Press Ctrl+C in its old terminal, then run the update again. |
| Missing or incompatible package | Check that the original installation and intended interpreter were selected. The checker names the exact package and requirement; it does not install anything. |
| Application files differ from the released source | Preserve or review the listed local edits. An explicit overwrite option is available below, and backs up those exact edits. |
| Update file failed its integrity check | Re-extract the complete original ZIP. Do not edit the manifest to bypass the check. |
| Another update is active or left a lock | Do not launch a second updater. If the first was forcibly terminated, inspect its backup receipt before restoring or removing the stale lock. |

### Local source edits

By default, the updater stops instead of replacing unexpected code changes. To deliberately back up and replace those changes, use the existing environment's Python and the extracted patch's updater:

```bat
"C:\Existing\CeSR\.venv\Scripts\python.exe" apply_update.py --target "C:\Existing\CeSR" --allow-local-changes --launch
```

This option only applies to listed application source. It does not authorize changing `.venv`, datasets, saved runs, configuration directories, or model bundles.

### Backups and rollback

The update prints its backup directory under the existing project's `.cesr_updates` folder. Each receipt records the exact previous and new file hashes. Keep that directory while verifying the update.

To restore one recorded backup without reinstalling anything:

```bat
"C:\Existing\CeSR\.venv\Scripts\python.exe" apply_update.py --rollback "C:\Existing\CeSR\.cesr_updates\BACKUP_DIRECTORY"
```

Run this from the extracted Quick Update folder, with CeSR closed. Rollback refuses to erase source edited after the update. It restores previous files and removes files that this update added. It leaves the environment and saved work intact. After a forced interruption, the receipt and backups remain available even if the original update process did not finish.

## First installation only

Use the full **CeSR_v0_16_Model_Studio.zip** when you do not already have CeSR installed. Extract it into a writable directory and open a terminal there.

| Platform | Initial installation | Normal launch |
| --- | --- | --- |
| Windows | `install_windows.bat core` | `START_CESR_WINDOWS.bat` |
| Linux/macOS | `bash setup_unix.sh core` | `bash launch_unix.sh` |
| An environment you manage | `python -m pip install -e .` | `python app.py` |

Use 64-bit Python 3.11 or newer. Python 3.12 is the validation runtime. Optional libraries may support a narrower set of Python or platform versions.

Core setup creates `.venv` only if it is absent. If a compatible environment with satisfied core requirements and an installed CeSR package already exists, repeated core setup skips pip. When required packages are actually missing, this deliberately invoked installer can install them; the launchers and source updater never do so. Incompatible or incomplete environments are left in place with an explanation.

Core does not fetch Torch, TensorFlow, Julia, or language-model weights. No Node.js installation, frontend build, API key, or cloud account is needed to launch the Studio.

## Optional model libraries

Only add the groups you need. Close the running app before changing its environment. These commands intentionally permit dependency installation and are separate from application updates.

| Installer argument | Adds |
| --- | --- |
| `signal` | ROCKET-family and aeon signal methods, plus wavelets |
| `reference` | FreshPRINCE through TSFresh and aeon; aeon also provides TSF |
| `hydra` | Hydra and MR-Hydra with Torch |
| `deep` | ResNet and InceptionTime with TensorFlow |
| `symbolic` | PySR and its optional Julia-backed search |
| `signal-extra` | Canonical catch22/catch24 features |

For example, use `install_windows.bat signal` or `bash setup_unix.sh signal`. Each mode adds to the existing environment. The legacy installer mode `full` retains its older meaning of `signal` plus `symbolic`; it does not install every optional group.

PySR's first actual initialization may download Julia and compile its packages. Handle that readiness step separately from a short modelling search. An installed architecture is not evidence of a completed fit, compatibility with every validation split, or published-level accuracy.

## Normal use and saved work

Open `http://127.0.0.1:8765` if the browser does not open automatically. Keep the server terminal open. Launch options are forwarded unchanged:

```bat
START_CESR_WINDOWS.bat --port 8766 --no-browser
```

```bash
bash launch_unix.sh --port 8766 --no-browser
```

Uploads and run records live in `workspace/` by default. A previously configured `CESR_WORKSPACE` continues to select its existing location. Closing the server interrupts active training; saved completed runs remain available, and interrupted training does not silently resume.

Models already exported retain their recorded runtime and dependency requirements. The update does not retrain them or rewrite their bundles. Historical v0.15 benchmark reports retain their original interpretation and are not evidence that the v0.16 search policy has the same predictive scores.
