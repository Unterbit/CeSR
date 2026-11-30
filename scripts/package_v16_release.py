#!/usr/bin/env python3
"""Package the CeSR application and a verified source-only update for v0.15 users.

This reads source and verification receipts only. It never imports CeSR, loads a
trained model, changes an environment, or evaluates any dataset.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PRODUCT_DIRS = {"paretosignal", "scripts", "tests", "docs", "static", "examples", "benchmarks",
                "advanced_benchmarks", "extras", "third_party", "reports"}
EXCLUDE_PARTS = {"__pycache__", "node_modules", "venv", "workspace", "workspaces", "tmp", "outputs", "models", "runs", "credentials", "secrets", "outbox", "data", "datasets"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".joblib", ".pkl", ".pickle", ".pt", ".pth", ".onnx", ".keras", ".zip", ".partial", ".token", ".pem", ".key", ".p12", ".pfx", ".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm", ".db-journal", ".sqlite-wal", ".sqlite-shm", ".sqlite-journal", ".sqlite3-wal", ".sqlite3-shm", ".sqlite3-journal"}
ROOT_SUFFIXES = {".py", ".toml", ".bat", ".sh", ".md", ".txt"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def load_updater(root):
    spec = importlib.util.spec_from_file_location("cesr_update_packager", root / "scripts/apply_update.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect_source(root):
    result = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        parts = relative.parts
        if any(p.startswith(".") or p.casefold() in EXCLUDE_PARTS or p.casefold().endswith(".egg-info") for p in parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Release source cannot contain symlinks: {relative}")
        if not path.is_file() or path.suffix.lower() in EXCLUDE_SUFFIXES or path.name.casefold() == "credentials.json":
            continue
        if len(parts) == 1:
            if path.suffix.lower() not in ROOT_SUFFIXES or path.name.startswith(("PRODUCT_CONTENTS_", "PRODUCT_MANIFEST_", "AUDIT_EVIDENCE_")):
                continue
        elif parts[0] not in PRODUCT_DIRS:
            continue
        if len(parts) == 2 and parts[0].casefold() == "nexus" and path.name.casefold().startswith("wrangler") and path.name.casefold() not in {"wrangler.jsonc", "wrangler.jsonc.example"}:
            continue
        if relative.as_posix().casefold() == "nexus/wrangler.jsonc":
            # A real account or database binding must never be embedded in a
            # distributed source archive. The bundled config is local-only.
            expected = {"name": "cesr-nexus-local", "main": "src/index.ts", "compatibility_date": "2026-06-01",
                        "d1_databases": [{"binding": "DB", "database_name": "cesr-nexus-local",
                                          "database_id": "00000000-0000-0000-0000-000000000000", "migrations_dir": "migrations"}]}
            try:
                configuration = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError) as exc:
                raise ValueError("Cannot verify the local-only Nexus configuration") from exc
            if configuration != expected:
                raise ValueError("Refusing to package a modified Nexus configuration; use a separate production config")
        if relative.as_posix().casefold() == "nexus/wrangler.jsonc.example":
            expected = {"name": "REPLACE-WITH-AUTHORIZED-PILOT-NAME", "main": "src/index.ts", "compatibility_date": "2026-06-01",
                        "d1_databases": [{"binding": "DB", "database_name": "REPLACE-WITH-PRIVATE-D1-NAME",
                                          "database_id": "REPLACE-WITH-ACTUAL-D1-ID", "migrations_dir": "migrations"}]}
            try:
                configuration = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError) as exc:
                raise ValueError("Cannot verify the example Nexus configuration") from exc
            if configuration != expected:
                raise ValueError("Refusing to package a modified Nexus configuration example")
        if parts[0] == "reports":
            if path.suffix.lower() not in {".json", ".xml", ".txt", ".md", ".csv"}:
                continue
            if any(p in {"product_workflow", "bundles", "candidates"} for p in parts):
                continue
        if path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError(f"Unexpected large source file: {relative}")
        result[relative.as_posix()] = (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
    for required in ("app.py", "pyproject.toml", "scripts/apply_update.py", "scripts/check_runtime.py", "static/index.html"):
        if required not in result:
            raise ValueError(f"Required application file missing: {required}")
    return result


def archive(path, prefix, entries):
    if path.exists():
        raise ValueError(f"Refusing to overwrite an existing release archive: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    import os
    os.close(descriptor)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output:
            for relative, (raw, mode) in sorted(entries.items()):
                info = zipfile.ZipInfo(prefix + relative, date_time=(2026, 11, 30, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | mode) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                output.writestr(info, raw)
        with zipfile.ZipFile(temporary) as stored:
            expected = {prefix + name for name in entries}
            if set(stored.namelist()) != expected or len(stored.namelist()) != len(expected):
                raise ValueError("The archive members do not match the intended release.")
            for name, (raw, _) in entries.items():
                archived = stored.read(prefix + name)  # ZipFile checks CRC while reading.
                if sha(archived) != sha(raw):
                    raise ValueError(f"Archive integrity verification failed: {name}")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path.read_bytes()),
            "files": len(entries), "archive_root": prefix,
            "crc_verified": True, "every_member_sha256_verified": True}


def package_release(root: Path, baseline: Path, output: Path):
    root, baseline, output = root.resolve(), baseline.resolve(), output.resolve()
    if output.is_relative_to(root) or output.is_relative_to(baseline):
        raise ValueError("Release output must be outside the source and baseline trees.")
    old = tomllib.loads((baseline / "pyproject.toml").read_text())["project"]
    new = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    if old.get("name") != "cesr-workbench" or new.get("name") != "cesr-workbench":
        raise ValueError("Both source trees must be CeSR workbench releases.")
    if new["version"] != "0.16.0" or old["version"] != "0.15.0":
        raise ValueError("This release builder expects exact v0.15.0 and v0.16.0 source trees.")
    if old["dependencies"] != new["dependencies"]:
        raise ValueError("A dependency change needs a separate reviewed upgrade path; this is a no-reinstall source update.")
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "CeSR_v0_16_Release_Receipt.json"
    if receipt_path.exists():
        raise ValueError(f"Release receipt already exists: {receipt_path}")
    updater = load_updater(root)
    source = collect_source(root)
    manifest = {"format": "cesr-product-1", "version": new["version"],
                "scope": "Application source and recorded verification; historical results retain their original version.",
                "files": [{"path": name, "bytes": len(raw), "sha256": sha(raw)} for name, (raw, mode) in source.items()]}
    product_entries = dict(source)
    product_entries["PRODUCT_MANIFEST_V16.json"] = (encoded(manifest), 0o644)
    product_entries["START_HERE_V16.txt"] = ((
        "CeSR v0.16\n\nAlready have CeSR v0.15? Use the separate Quick Update ZIP.\n"
        "It updates your existing folder and reuses its Python environment.\n\n"
        "First installation: install_windows.bat core, then START_CESR_WINDOWS.bat.\n"
        "Linux/macOS: bash setup_unix.sh core, then bash launch_unix.sh.\n\n"
        "Read README.md and docs/INSTALLATION_V16.md for priorities, search levels,\n"
        "optional methods, verification scope, and source-only updates.\n"
        "Historical v0.15 benchmark results are not evidence for v0.16 predictive quality.\n"
    ).encode(), 0o644)
    patch_rows, patch_entries = [], {}
    for name, (raw, mode) in source.items():
        try:
            updater.safe_relative(name)
        except updater.UpdateError:
            continue
        old_path = baseline / name
        previous = old_path.read_bytes() if old_path.is_file() else None
        if raw == previous and name not in {"pyproject.toml", "scripts/check_runtime.py"}:
            continue
        patch_rows.append({"path": name, "bytes": len(raw), "sha256": sha(raw),
                           "previous_sha256": sha(previous) if previous is not None else None,
                           "mode": mode})
        patch_entries["payload/" + name] = (raw, mode)
    patch_manifest = {"format": updater.FORMAT, "from_versions": [old["version"]],
                      "to_version": new["version"], "packages_changed": False,
                      "files": patch_rows, "dependencies_unchanged": True,
                      "created_at": datetime.now(timezone.utc).isoformat()}
    patch_entries["update_manifest.json"] = (encoded(patch_manifest), 0o644)
    patch_entries["apply_update.py"] = source["scripts/apply_update.py"]
    for name in ("APPLY_CESR_UPDATE.bat", "APPLY_CESR_UPDATE.sh"):
        patch_entries[name] = source["scripts/update_assets/" + name]
    patch_entries["READ_ME_FIRST.txt"] = ((
        "CeSR v0.16 QUICK UPDATE - for your existing v0.15 installation\n\n"
        "1. Close CeSR's running terminal.\n"
        "2. Extract this entire ZIP. Do not run it inside the ZIP viewer.\n"
        "3. Windows: double-click APPLY_CESR_UPDATE.bat and select the existing\n"
        "   CeSR folder containing app.py. CeSR opens after the update.\n"
        "   Linux/macOS: bash APPLY_CESR_UPDATE.sh /path/to/existing/CeSR\n\n"
        "The updater reuses the existing Python environment. It never runs pip,\n"
        "downloads packages, replaces .venv, or changes saved datasets/models/runs.\n"
        "Only listed changed/new source files are written, after integrity and\n"
        "dependency checks. Original files are backed up under .cesr_updates.\n"
        "If a post-update import fails, the original source is restored.\n\n"
        "Do not create a new environment or repeat the full installer for this update.\n"
        "If application files were edited locally, the updater identifies them and\n"
        "stops. See docs/INSTALLATION_V16.md in the application for deliberate\n"
        "overwrite, backup, and rollback instructions.\n"
        "\nComplete new machine-readable validation records accompany the full Model\n"
        "Studio ZIP. This small patch preserves your existing reports directory.\n"
    ).encode(), 0o644)
    # Validate the exact payload using the same reader that users execute.
    with tempfile.TemporaryDirectory(prefix="cesr-patch-check-") as temp:
        extracted = Path(temp)
        for name, (raw, mode) in patch_entries.items():
            path = extracted / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        checked = updater.load_package(extracted)
        if checked != patch_manifest:
            raise ValueError("Source update manifest did not round-trip.")
    product = archive(output / "CeSR_v0_16_Model_Studio.zip", "CeSR_v0_16/", product_entries)
    patch = archive(output / "CeSR_v0_16_Quick_Update.zip", "CeSR_v0_16_Update/", patch_entries)
    receipt = {"format": "cesr-v16-release-receipt-1", "version": new["version"],
               "created_at": datetime.now(timezone.utc).isoformat(), "product": product, "quick_update": patch,
               "changed_or_new_source_files": len(patch_rows), "dependencies_unchanged": True,
               "user_data_in_update": False, "source_update_manifest_validated": True,
               "models_loaded_or_trained": False}
    receipt_path.write_bytes(encoded(receipt))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = package_release(args.source, args.baseline, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
