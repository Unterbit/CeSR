#!/usr/bin/env python3
"""Apply a verified CeSR source update to an existing installation, without pip."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid


FORMAT = "cesr-source-update-1"
PROTECTED = {".venv", "venv", "workspace", "data", "datasets", "models", "runs", "outputs",
             "reports", "config", "configs", "experience", "checkpoints", "credentials", "intelligence", "forge-work", ".wrangler", ".git", ".cesr_updates", "node_modules", "__pycache__"}
SOURCE_DIRS = {"paretosignal", "scripts", "tests", "docs", "static", "forge", "nexus", "schemas"}
ROOT_SUFFIXES = {".py", ".toml", ".bat", ".sh", ".md", ".txt"}
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_UPDATE_BYTES = 64 * 1024 * 1024


class UpdateError(RuntimeError):
    pass


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def safe_relative(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value or "\x00" in value:
        raise UpdateError(f"Unsafe update path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or value != path.as_posix() or any(p in {".", "..", ""} for p in value.split("/")):
        raise UpdateError(f"Unsafe update path: {value!r}")
    reserved = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
    if any(p.rstrip(". ") != p or any(ord(c) < 32 for c in p) or p.split(".")[0].casefold() in reserved for p in path.parts):
        raise UpdateError(f"Unsafe Windows file name in update: {value!r}")
    if value.casefold() == 'nexus/wrangler.jsonc' or any(p.casefold() in PROTECTED or p.startswith(".") or
           p.casefold().endswith((".checkpoints", ".sqlite", ".sqlite3", ".sqlite-wal", ".sqlite-shm", ".sqlite3-wal", ".sqlite3-shm", ".db", ".pem", ".key")) for p in path.parts):
        raise UpdateError(f"The update cannot touch environments or user data: {value}")
    if len(path.parts) == 1:
        if path.suffix.lower() not in ROOT_SUFFIXES:
            raise UpdateError(f"Not an application source path: {value}")
    elif path.parts[0] not in SOURCE_DIRS:
        raise UpdateError(f"Not an application source directory: {value}")
    if path.suffix.lower() in {".joblib", ".pickle", ".pkl", ".pyc", ".pth", ".pt", ".zip"}:
        raise UpdateError(f"Source updates cannot contain model or environment files: {value}")
    return value


def safe_path(root: Path, relative: str) -> Path:
    safe_relative(relative)
    result = root / relative
    current = result
    while current != root:
        if current.is_symlink():
            raise UpdateError(f"Symlink in update path: {relative}")
        current = current.parent
    if not result.resolve().is_relative_to(root.resolve()):
        raise UpdateError(f"Update path leaves the selected folder: {relative}")
    if result.exists() and not result.is_file():
        raise UpdateError(f"Expected an application file: {relative}")
    return result


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise UpdateError(f"Cannot read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise UpdateError(f"Expected an object in {path.name}.")
    return value


def load_package(package: Path) -> dict:
    manifest = _read_json(package / "update_manifest.json")
    if manifest.get("format") != FORMAT or not isinstance(manifest.get("files"), list):
        raise UpdateError("This is not a supported CeSR source-update package.")
    if not manifest.get("from_versions") or not manifest.get("to_version"):
        raise UpdateError("Update version information is missing.")
    names, total = set(), 0
    for row in manifest["files"]:
        if not isinstance(row, dict):
            raise UpdateError("Invalid update file entry.")
        relative = safe_relative(row.get("path"))
        if relative.casefold() in names:
            raise UpdateError(f"Duplicate update path: {relative}")
        names.add(relative.casefold())
        if not isinstance(row.get("bytes"), int) or isinstance(row["bytes"], bool) or not 0 <= row["bytes"] <= MAX_FILE_BYTES:
            raise UpdateError(f"Invalid size for {relative}.")
        for field in ("sha256", "previous_sha256"):
            expected = row.get(field)
            if field == "previous_sha256" and expected is None:
                continue
            if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
                raise UpdateError(f"Invalid {field} for {relative}.")
        source = safe_path(package / "payload", relative)
        if not source.is_file():
            raise UpdateError(f"The extracted update is incomplete: {relative} is missing.")
        raw = source.read_bytes()
        if len(raw) != row["bytes"] or digest(raw) != row["sha256"]:
            raise UpdateError(f"Update file failed its integrity check: {relative}")
        total += len(raw)
    if not names or total > MAX_UPDATE_BYTES:
        raise UpdateError("The update is empty or exceeds the source-update size limit.")
    for required in ("pyproject.toml", "scripts/check_runtime.py"):
        if not (package / "payload" / required).is_file():
            raise UpdateError(f"The update is missing its runtime check: {required}")
    return manifest


def project_version(target: Path) -> str:
    if not (target / "app.py").is_file() or not (target / "paretosignal").is_dir():
        raise UpdateError("Choose the existing CeSR folder containing app.py and paretosignal.")
    try:
        import tomllib
        project = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        if project.get("name") != "cesr-workbench":
            raise UpdateError("The selected folder is not a CeSR workbench installation.")
        return str(project["version"])
    except (OSError, ValueError, KeyError) as exc:
        raise UpdateError(f"Cannot identify this CeSR installation: {exc}") from exc


def discover_targets(package: Path, current: Path | None = None) -> list[Path]:
    candidates = [current or Path.cwd(), package, package.parent]
    try:
        candidates += [p for p in package.parent.iterdir() if p.is_dir() and p.name.casefold().startswith("cesr")]
    except OSError:
        pass
    found = {}
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            project_version(resolved)
            found[str(resolved)] = resolved
        except (OSError, UpdateError):
            pass
    return sorted(found.values(), key=str)


def select_target(package: Path, *, graphical: bool = True) -> Path:
    candidates = discover_targets(package)
    if len(candidates) == 1:
        return candidates[0]
    if graphical:
        try:
            import tkinter
            from tkinter import filedialog
            window = tkinter.Tk()
            window.withdraw()
            chosen = filedialog.askdirectory(title="Select your existing CeSR folder (contains app.py)")
            window.destroy()
            if chosen:
                return Path(chosen).resolve()
            raise UpdateError("Update cancelled. No application files were changed.")
        except ImportError:
            pass
        except tkinter.TclError:
            pass
    if not sys.stdin.isatty():
        raise UpdateError("No unique installation was found. Run again with --target followed by your existing CeSR folder.")
    if candidates:
        print("More than one CeSR folder was found. Choose the one you already use:")
        for path in candidates:
            print(f"  {path}")
    entered = input("Existing CeSR folder (or Enter to cancel): ").strip().strip('"')
    if not entered:
        raise UpdateError("Update cancelled. No application files were changed.")
    return Path(entered).expanduser().resolve()


def choose_python(target: Path, explicit: str | None = None) -> Path:
    supplied = explicit or os.environ.get("CESR_PYTHON")
    if supplied:
        resolved = shutil.which(supplied) or supplied
        path = Path(resolved).expanduser().absolute()
        if not path.is_file():
            raise UpdateError(f"The interpreter selected by CESR_PYTHON was not found: {path}")
        return path
    for path in (target / ".venv" / "Scripts" / "python.exe", target / ".venv" / "bin" / "python"):
        if path.is_file():
            return path.absolute()
    return Path(sys.executable).absolute()


def _runtime_check(python: Path, checker: Path, project: Path, *, app: bool = False) -> dict:
    command = [str(python), str(checker), "--project", str(project), "--json"]
    if app:
        command += ["--imports", "--app"]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        result = subprocess.run(command, cwd=project, env=environment, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=120)
        report = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        raise UpdateError(f"The existing Python environment could not be checked: {exc}") from exc
    if result.returncode or not report.get("ok"):
        details = "\n".join(f"  - {p}" for p in report.get("problems", []))
        raise UpdateError("The existing environment needs attention before CeSR can run:\n" + details +
                          "\nNo packages were installed or changed. Check that you selected your working CeSR folder.")
    return report


def _assert_stopped(python: Path, target: Path) -> None:
    code = """import json, pathlib, sys
import psutil
target = pathlib.Path(sys.argv[1]).resolve()
running = []
for process in psutil.process_iter(['pid', 'cmdline', 'cwd']):
    try:
        info = process.info
        args = info.get('cmdline') or []
        cwd = pathlib.Path(info.get('cwd') or '.').resolve()
        direct = any(pathlib.Path(a).name == 'app.py' and
                     ((cwd / a).resolve() == target / 'app.py') for a in args)
        # Inspect actual argv tokens: the process running this inspection has
        # the words "uvicorn" and "app:app" inside its Python -c source.
        uvicorn_executable = any(pathlib.Path(a).name.lower() in ('uvicorn', 'uvicorn.exe') for a in args)
        uvicorn_module = any(a == '-m' and args[i + 1] == 'uvicorn' for i, a in enumerate(args[:-1]))
        uvicorn = cwd == target and (uvicorn_executable or uvicorn_module) and 'app:app' in args
        if direct or uvicorn:
            running.append(info['pid'])
    except (OSError, ValueError, psutil.Error):
        pass
print(json.dumps(running))
"""
    try:
        result = subprocess.run([str(python), "-c", code, str(target)], capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=20)
        running = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        raise UpdateError(f"Could not check whether CeSR is running: {exc}") from exc
    if result.returncode:
        raise UpdateError("Could not check running applications. Close CeSR and check the selected Python environment.")
    if running:
        raise UpdateError("CeSR is still running in the selected folder. Close its terminal (or press Ctrl+C), then run the update again. No files were changed.")


def _atomic_write(path: Path, raw: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".cesr-update-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_journal(backup: Path, value: dict) -> None:
    _atomic_write(backup / "receipt.json", (json.dumps(value, indent=2) + "\n").encode("utf-8"))


def _current_hash(path: Path) -> str | None:
    return digest(path.read_bytes()) if path.is_file() else None


def rollback(backup: Path, *, _during_update: bool = False) -> dict:
    receipt = _read_json(backup / "receipt.json")
    if receipt.get("format") != FORMAT or not isinstance(receipt.get("files"), list):
        raise UpdateError("This is not a CeSR update backup.")
    target = Path(receipt["target"]).resolve()
    project_version(target)
    if not backup.resolve().is_relative_to(target / ".cesr_updates"):
        raise UpdateError("This backup is not inside the recorded CeSR installation's update history.")
    if not _during_update and (target / ".cesr_updates/update.lock").exists():
        raise UpdateError("An update lock is present. Stop or inspect that update before restoring a backup; remove a stale lock only after confirming its process has ended.")
    # Inspect every restore before changing anything. Later edits are never silently lost.
    restores = []
    for row in receipt["files"]:
        path = safe_path(target, row["path"])
        actual = _current_hash(path)
        if actual == row["previous_sha256"]:
            continue
        if actual != row["sha256"]:
            raise UpdateError(f"Cannot roll back {row['path']}: it changed after this update. The backup is preserved.")
        raw = None
        if row["previous_sha256"] is not None:
            original = safe_path(backup / "files", row["path"])
            raw = original.read_bytes()
            if digest(raw) != row["previous_sha256"]:
                raise UpdateError(f"Backup integrity check failed: {row['path']}")
        restores.append((path, raw, row.get("previous_mode", 0o644)))
    for path, raw, mode in reversed(restores):
        if raw is None:
            path.unlink(missing_ok=True)
        else:
            _atomic_write(path, raw, mode)
    receipt["status"] = "rolled_back"
    receipt["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
    _write_journal(backup, receipt)
    return receipt


def apply_update(package: Path, target: Path, *, python: Path | None = None,
                 allow_local_changes: bool = False) -> dict:
    package, target = package.resolve(), target.resolve()
    manifest = load_package(package)
    version = project_version(target)
    if version not in [*manifest["from_versions"], manifest["to_version"]]:
        raise UpdateError(f"This update supports CeSR {', '.join(manifest['from_versions'])}; the selected folder is {version}.")
    python = python or choose_python(target)
    changes, conflicts = [], []
    for row in manifest["files"]:
        path = safe_path(target, row["path"])
        actual = _current_hash(path)
        if actual == row["sha256"]:
            continue
        if actual != row.get("previous_sha256") and not allow_local_changes:
            conflicts.append(row["path"])
        changes.append({**row, "previous_sha256": actual,
                        "previous_mode": stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644})
    if conflicts:
        raise UpdateError("Some application files differ from the released source:\n  - " + "\n  - ".join(conflicts) +
                          "\nNothing was changed. Use --allow-local-changes only if you want to back up and replace these edits.")
    preflight = _runtime_check(python, package / "payload/scripts/check_runtime.py", package / "payload")
    _assert_stopped(python, target)
    if not changes:
        return {"format": FORMAT, "status": "already_current", "target": str(target),
                "version": manifest["to_version"], "files_changed": 0, "packages_changed": False,
                "python": str(python), "runtime": preflight}
    history = target / ".cesr_updates"
    if history.is_symlink():
        raise UpdateError("The update history folder must not be a symlink.")
    history.mkdir(exist_ok=True)
    lock = history / "update.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise UpdateError("Another update is active, or an interrupted update left a lock. Check .cesr_updates before trying again.") from exc
    with os.fdopen(descriptor, "w") as stream:
        stream.write(f"{os.getpid()}\n")
    backup = history / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    receipt = {"format": FORMAT, "status": "preparing", "target": str(target),
               "from_version": version, "to_version": manifest["to_version"], "python": str(python),
               "created_at": datetime.now(timezone.utc).isoformat(), "files": changes,
               "files_changed": len(changes), "packages_changed": False, "runtime": preflight}
    applied = False
    try:
        backup.mkdir()
        for row in changes:
            path = safe_path(target, row["path"])
            if _current_hash(path) != row["previous_sha256"]:
                raise UpdateError(f"Application file changed during preflight: {row['path']}")
            if row["previous_sha256"] is not None:
                raw = path.read_bytes()
                if digest(raw) != row["previous_sha256"]:
                    raise UpdateError(f"Application file changed while backing up: {row['path']}")
                _atomic_write(safe_path(backup / "files", row["path"]), raw, row["previous_mode"])
        receipt["status"] = "applying"
        _write_journal(backup, receipt)
        for row in changes:
            path = safe_path(target, row["path"])
            if _current_hash(path) != row["previous_sha256"]:
                raise UpdateError(f"Application file changed during update: {row['path']}")
            raw = safe_path(package / "payload", row["path"]).read_bytes()
            if digest(raw) != row["sha256"]:
                raise UpdateError(f"Update file changed during installation: {row['path']}")
            applied = True
            _atomic_write(path, raw, row.get("mode", row["previous_mode"]))
        receipt["runtime"] = _runtime_check(python, target / "scripts/check_runtime.py", target, app=True)
        receipt["status"] = "complete"
        receipt["completed_at"] = datetime.now(timezone.utc).isoformat()
        receipt["backup"] = str(backup)
        _write_journal(backup, receipt)
        return receipt
    except BaseException as exc:
        if applied:
            try:
                rollback(backup, _during_update=True)
            except Exception as rollback_error:
                raise UpdateError(f"Update stopped: {exc}\nAutomatic rollback needs attention: {rollback_error}\nBackup: {backup}") from exc
        else:
            receipt["status"] = "not_applied"
            receipt["error"] = str(exc)
            if backup.exists():
                _write_journal(backup, receipt)
        raise UpdateError(f"Update stopped; original application files are preserved or restored. {exc}") from exc
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--python", dest="python_path")
    parser.add_argument("--allow-local-changes", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--rollback", type=Path, help="Restore one recorded backup, provided no later source edits conflict.")
    args = parser.parse_args(argv)
    try:
        if args.rollback:
            metadata = _read_json(args.rollback / "receipt.json")
            target = Path(metadata["target"]).resolve()
            _assert_stopped(choose_python(target, args.python_path), target)
            receipt = rollback(args.rollback.resolve())
            print(f"Previous CeSR source restored in {receipt['target']}. Your Python environment was not changed.")
            return 0
        package = args.package.resolve()
        target = args.target.expanduser().resolve() if args.target else select_target(package, graphical=not args.no_gui)
        python = choose_python(target, args.python_path)
        print(f"Updating the existing installation: {target}", flush=True)
        print("Checking source and existing dependencies. No packages will be downloaded.", flush=True)
        result = apply_update(package, target, python=python, allow_local_changes=args.allow_local_changes)
        print(f"CeSR {result.get('to_version', result.get('version'))} is ready. Application files changed: {result['files_changed']}.")
        if result.get("backup"):
            print(f"Previous application files are backed up in: {result['backup']}")
        print("Your existing Python environment and saved work are preserved.")
        if args.launch:
            return subprocess.call([str(python), str(target / "app.py")], cwd=target)
        print("Start with START_CESR_WINDOWS.bat or bash launch_unix.sh in your existing folder.")
        return 0
    except (UpdateError, OSError) as exc:
        print(f"\nCeSR update could not finish:\n{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
