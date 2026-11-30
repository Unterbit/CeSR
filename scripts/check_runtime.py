#!/usr/bin/env python3
"""Inspect an existing CeSR runtime without installing or changing anything."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys


def release_tuple(value: str) -> tuple[int, ...]:
    match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:\.post\d+)?(?:\+[A-Za-z0-9.]+)?", value)
    if not match:
        raise ValueError(f"Cannot verify non-release package version {value!r}.")
    return tuple(int(part) for part in match.group(1).split("."))


def meets_requirement(version: str, bounds: str) -> bool:
    actual = release_tuple(version)
    for bound in bounds.split(","):
        if not bound.strip():
            continue
        match = re.fullmatch(r"\s*(>=|<=|==|!=|>|<)\s*(\d+(?:\.\d+)*)\s*", bound)
        if not match:
            raise ValueError(f"Unsupported runtime constraint {bound!r}.")
        other = release_tuple(match.group(2))
        length = max(len(actual), len(other))
        left, right = actual + (0,) * (length-len(actual)), other + (0,) * (length-len(other))
        checks = {">=": left >= right, "<=": left <= right, "==": left == right,
                  "!=": left != right, ">": left > right, "<": left < right}
        if not checks[match.group(1)]:
            return False
    return True


def inspect_runtime(project: Path, *, imports: bool = False, app: bool = False,
                    all_dependencies: bool = False) -> dict:
    problems, installed, outside_scope = [], {}, []
    if sys.version_info < (3, 11) or sys.maxsize <= 2**32:
        problems.append("CeSR requires a 64-bit Python 3.11 or newer interpreter.")
    try:
        import tomllib
        spec = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    except (ImportError, OSError, ValueError, KeyError) as exc:
        return {"ok": False, "python": sys.executable, "problems": [f"Cannot read CeSR requirements: {exc}"], "installed": {}}
    for requirement in spec.get("dependencies", []):
        match = re.fullmatch(r"([A-Za-z0-9._-]+)(.*)", requirement)
        if not match:
            problems.append(f"Cannot verify requirement {requirement!r}.")
            continue
        name, bounds = match.groups()
        if name.casefold() == "streamlit" and not all_dependencies:
            outside_scope.append({"package": name, "reason": "Used by the retained research_app.py, not Model Studio."})
            continue
        try:
            version = importlib.metadata.version(name)
            installed[name] = version
            if not meets_requirement(version, bounds):
                problems.append(f"{name} {version} is installed; CeSR requires {requirement}.")
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"Missing package: {requirement}.")
        except ValueError as exc:
            problems.append(f"{name}: {exc}")
    if imports and not problems:
        for name in ("fastapi", "uvicorn", "multipart", "numpy", "pandas", "sklearn", "optuna", "PIL"):
            try:
                importlib.import_module(name)
            except Exception as exc:
                problems.append(f"{name} cannot load: {type(exc).__name__}: {exc}")
    if app and not problems:
        sys.path.insert(0, str(project))
        try:
            importlib.import_module("paretosignal.studio.server")
        except Exception as exc:
            problems.append(f"The Studio cannot load: {type(exc).__name__}: {exc}")
    return {"ok": not problems, "python": sys.executable, "python_version": sys.version.split()[0],
            "project_version": spec.get("version"), "problems": problems, "installed": installed,
            "scope": "all_declared" if all_dependencies else "studio", "outside_scope": outside_scope,
            "packages_changed": False}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--imports", action="store_true", help="Also check actual core imports.")
    parser.add_argument("--app", action="store_true", help="Also import the Studio from the selected project.")
    parser.add_argument("--all", dest="all_dependencies", action="store_true", help="Check every declared dependency, including the legacy research interface.")
    args = parser.parse_args(argv)
    result = inspect_runtime(args.project.resolve(), imports=args.imports, app=args.app,
                             all_dependencies=args.all_dependencies)
    if args.json:
        print(json.dumps(result, indent=2))
    elif result["ok"]:
        print(f"CeSR {result['project_version']}: using your existing Python environment.")
    else:
        print("CeSR could not use the selected Python environment:")
        for problem in result["problems"]:
            print(f"  - {problem}")
        print("No packages were installed or changed. Check that this is your existing CeSR folder.")
        print("For a first installation only, use install_windows.bat core or bash setup_unix.sh core.")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
