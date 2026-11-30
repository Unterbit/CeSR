"""Source updates must preserve the working environment and user work."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location("test_" + name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


update = load_script("apply_update")
runtime = load_script("check_runtime")
packager = load_script("package_v16_release")


def project_text(version):
    return '[project]\nname = "cesr-workbench"\nversion = "' + version + '"\ndependencies = ["pip>=20"]\n'


@pytest.fixture
def installation(tmp_path, monkeypatch):
    target = tmp_path / "Existing CeSR"
    target.mkdir()
    (target / "paretosignal").mkdir()
    (target / "paretosignal/__init__.py").write_text("# existing package\n")
    (target / "app.py").write_text("# original application\n")
    (target / "pyproject.toml").write_text(project_text("0.15.0"))
    protected = {".venv/keep.txt": b"working Python", "workspace/runs/user.json": b"saved run",
                 "models/user.pkl": b"saved model", "datasets/measurements.csv": b"private data"}
    for name, raw in protected.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    package = tmp_path / "Extracted update"
    payload = package / "payload"
    entries = {"app.py": b"# updated application\n", "pyproject.toml": project_text("0.16.0").encode(),
               "scripts/check_runtime.py": (ROOT / "scripts/check_runtime.py").read_bytes(),
               "docs/new-guide.md": b"# New guide\n", "static/index.html": b"<title>Updated Studio</title>"}
    rows = []
    for name, raw in entries.items():
        path = payload / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        previous = target / name
        rows.append({"path": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                     "previous_sha256": hashlib.sha256(previous.read_bytes()).hexdigest() if previous.exists() else None})
    manifest = {"format": update.FORMAT, "from_versions": ["0.15.0"], "to_version": "0.16.0", "files": rows}
    (package / "update_manifest.json").write_text(json.dumps(manifest))
    calls = []
    def ready(python, checker, project, *, app=False):
        calls.append({"project": project, "app": app})
        return {"ok": True, "packages_changed": False, "installed": {"pandas": "3.0.0"}}
    monkeypatch.setattr(update, "_runtime_check", ready)
    monkeypatch.setattr(update, "_assert_stopped", lambda *args: None)
    return target, package, entries, protected, calls


def test_apply_preserves_environment_data_and_saved_runs(installation):
    target, package, entries, protected, calls = installation
    result = update.apply_update(package, target, python=Path(sys.executable))
    assert result["status"] == "complete"
    assert result["packages_changed"] is False
    assert [c["app"] for c in calls] == [False, True]
    for name, raw in entries.items():
        assert (target / name).read_bytes() == raw
    for name, raw in protected.items():
        assert (target / name).read_bytes() == raw
    backup = Path(result["backup"])
    assert (backup / "files/app.py").read_text() == "# original application\n"
    assert not (target / ".cesr_updates/update.lock").exists()


def test_reapplying_same_patch_is_idempotent(installation):
    target, package, _, _, _ = installation
    update.apply_update(package, target)
    backups = list((target / ".cesr_updates").iterdir())
    result = update.apply_update(package, target)
    assert result["status"] == "already_current"
    assert result["files_changed"] == 0
    assert list((target / ".cesr_updates").iterdir()) == backups


def test_manual_rollback_restores_original_and_removes_added_source(installation):
    target, package, _, protected, _ = installation
    result = update.apply_update(package, target)
    restored = update.rollback(Path(result["backup"]))
    assert restored["status"] == "rolled_back"
    assert (target / "app.py").read_text() == "# original application\n"
    assert not (target / "docs/new-guide.md").exists()
    assert update.project_version(target) == "0.15.0"
    for name, raw in protected.items():
        assert (target / name).read_bytes() == raw


def test_tampered_payload_is_rejected_before_any_target_change(installation):
    target, package, _, _, _ = installation
    (package / "payload/app.py").write_text("# modified transfer\n")
    with pytest.raises(update.UpdateError, match="integrity"):
        update.apply_update(package, target)
    assert (target / "app.py").read_text() == "# original application\n"
    assert not (target / ".cesr_updates").exists()


@pytest.mark.parametrize("name", ["../app.py", "/app.py", "scripts/../../app.py", "scripts\\unsafe.py",
                                  ".venv/config.py", "workspace/app.py", "data/new.py", "scripts/.env", "C:/app.py"])
def test_unsafe_and_user_data_paths_are_rejected(name):
    with pytest.raises(update.UpdateError):
        update.safe_relative(name)


def test_symlinked_target_directory_does_not_write_outside_installation(installation, tmp_path):
    target, package, _, _, _ = installation
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (target / "scripts").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Host cannot create a test symlink")
    with pytest.raises(update.UpdateError, match="Symlink"):
        update.apply_update(package, target)
    assert list(outside.iterdir()) == []


def test_modified_source_is_reported_without_overwriting_it(installation):
    target, package, _, _, _ = installation
    (target / "app.py").write_text("# local customization\n")
    with pytest.raises(update.UpdateError, match="application files differ"):
        update.apply_update(package, target)
    assert (target / "app.py").read_text() == "# local customization\n"
    assert not (target / ".cesr_updates").exists()


def test_explicit_local_change_override_keeps_exact_backup(installation):
    target, package, _, _, _ = installation
    (target / "app.py").write_text("# local customization\n")
    result = update.apply_update(package, target, allow_local_changes=True)
    assert (Path(result["backup"]) / "files/app.py").read_text() == "# local customization\n"
    update.rollback(Path(result["backup"]))
    assert (target / "app.py").read_text() == "# local customization\n"


def test_source_changed_during_preflight_is_preserved(installation, monkeypatch):
    target, package, _, _, _ = installation
    def race(*args, **kwargs):
        (target / "app.py").write_text("# concurrent edit\n")
        return {"ok": True}
    monkeypatch.setattr(update, "_runtime_check", race)
    with pytest.raises(update.UpdateError, match="changed during preflight"):
        update.apply_update(package, target)
    assert (target / "app.py").read_text() == "# concurrent edit\n"
    assert not (target / ".cesr_updates/update.lock").exists()


def test_failed_mid_update_write_rolls_back_every_changed_source(installation, monkeypatch):
    target, package, _, protected, _ = installation
    original = update._atomic_write
    def fail_one(path, raw, mode=0o644):
        if path == target / "scripts/check_runtime.py":
            raise OSError("simulated disk failure")
        return original(path, raw, mode)
    monkeypatch.setattr(update, "_atomic_write", fail_one)
    with pytest.raises(update.UpdateError, match="restored"):
        update.apply_update(package, target)
    assert (target / "app.py").read_text() == "# original application\n"
    assert update.project_version(target) == "0.15.0"
    assert not (target / "docs/new-guide.md").exists()
    for name, raw in protected.items():
        assert (target / name).read_bytes() == raw


def test_post_update_import_failure_restores_old_version(installation, monkeypatch):
    target, package, _, _, _ = installation
    def probe(*args, app=False):
        if app:
            raise update.UpdateError("simulated incompatible import")
        return {"ok": True}
    monkeypatch.setattr(update, "_runtime_check", probe)
    with pytest.raises(update.UpdateError, match="restored"):
        update.apply_update(package, target)
    assert update.project_version(target) == "0.15.0"
    assert (target / "app.py").read_text() == "# original application\n"
    assert not (target / "scripts/check_runtime.py").exists()


def test_rollback_refuses_to_erase_later_edits(installation):
    target, package, _, _, _ = installation
    result = update.apply_update(package, target)
    (target / "app.py").write_text("# later edit\n")
    with pytest.raises(update.UpdateError, match="changed after"):
        update.rollback(Path(result["backup"]))
    assert (target / "app.py").read_text() == "# later edit\n"
    assert update.project_version(target) == "0.16.0"


def test_dependency_failure_does_not_apply_source(installation, monkeypatch):
    target, package, _, _, _ = installation
    def fail(*args, **kwargs):
        raise update.UpdateError("Missing package: numpy")
    monkeypatch.setattr(update, "_runtime_check", fail)
    with pytest.raises(update.UpdateError, match="Missing package"):
        update.apply_update(package, target)
    assert not (target / ".cesr_updates").exists()
    assert update.project_version(target) == "0.15.0"


def test_existing_lock_prevents_overlapping_updates(installation):
    target, package, _, _, _ = installation
    (target / ".cesr_updates").mkdir()
    (target / ".cesr_updates/update.lock").write_text("another update")
    with pytest.raises(update.UpdateError, match="Another update"):
        update.apply_update(package, target)
    assert update.project_version(target) == "0.15.0"
    assert (target / ".cesr_updates/update.lock").read_text() == "another update"


def test_unknown_release_is_rejected(installation):
    target, package, _, _, _ = installation
    (target / "pyproject.toml").write_text(project_text("0.14.0"))
    with pytest.raises(update.UpdateError, match="supports CeSR"):
        update.apply_update(package, target)
    assert not (target / ".cesr_updates").exists()


def test_runtime_range_accepts_both_pandas_generations():
    assert runtime.meets_requirement("2.2.3", ">=2.2")
    assert runtime.meets_requirement("3.0.0", ">=2.2")
    assert not runtime.meets_requirement("2.1.4", ">=2.2")
    assert not runtime.meets_requirement("1.8.0", ">=1.7,<1.8")


def test_real_runtime_probe_only_reads_installed_metadata(tmp_path):
    (tmp_path / "pyproject.toml").write_text(project_text("0.16.0"))
    result = runtime.inspect_runtime(tmp_path)
    assert result["ok"]
    assert result["packages_changed"] is False
    assert "pip" in result["installed"]


def test_studio_scope_does_not_require_legacy_streamlit(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text(project_text("0.16.0").replace('["pip>=20"]', '["pip>=20", "streamlit>=1.40"]'))
    actual = runtime.importlib.metadata.version
    def installed(name):
        if name == "streamlit":
            raise runtime.importlib.metadata.PackageNotFoundError(name)
        return actual(name)
    monkeypatch.setattr(runtime.importlib.metadata, "version", installed)
    studio = runtime.inspect_runtime(tmp_path)
    assert studio["ok"] and studio["scope"] == "studio"
    assert studio["outside_scope"][0]["package"] == "streamlit"
    full = runtime.inspect_runtime(tmp_path, all_dependencies=True)
    assert not full["ok"] and full["scope"] == "all_declared"
    assert full["problems"] == ["Missing package: streamlit>=1.40."]


def test_rollback_does_not_compete_with_another_update(installation):
    target, package, _, _, _ = installation
    result = update.apply_update(package, target)
    (target / ".cesr_updates/update.lock").write_text("another update")
    with pytest.raises(update.UpdateError, match="lock is present"):
        update.rollback(Path(result["backup"]))
    assert update.project_version(target) == "0.16.0"


def test_ambiguous_discovery_returns_both_folders_without_choosing(tmp_path):
    package = tmp_path / "update"
    package.mkdir()
    for name in ("CeSR One", "CeSR Two"):
        target = tmp_path / name
        target.mkdir()
        (target / "app.py").write_text("# app")
        (target / "paretosignal").mkdir()
        (target / "pyproject.toml").write_text(project_text("0.15.0"))
    found = update.discover_targets(package, current=package)
    assert [p.name for p in found] == ["CeSR One", "CeSR Two"]


def test_packaged_patch_contains_ui_and_excludes_user_data(installation, tmp_path):
    baseline, _, _, _, _ = installation
    source = tmp_path / "new source"
    shutil.copytree(baseline, source)
    (source / "pyproject.toml").write_text(project_text("0.16.0"))
    (source / "app.py").write_text("# new application\n")
    (source / "static").mkdir()
    (source / "static/index.html").write_text("<title>New Studio</title>")
    (source / "static/app.js").write_text("// real UI changes\n")
    for name in ("apply_update.py", "check_runtime.py", "update_assets/APPLY_CESR_UPDATE.bat", "update_assets/APPLY_CESR_UPDATE.sh"):
        path = source / "scripts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "scripts" / name, path)
    receipt = packager.package_release(source, baseline, tmp_path / "deliverables")
    assert receipt["dependencies_unchanged"]
    for key in ("product", "quick_update"):
        assert receipt[key]["every_member_sha256_verified"]
        with zipfile.ZipFile(receipt[key]["path"]) as archive:
            names = archive.namelist()
            assert not any("/.venv/" in n or "/workspace/" in n or "/models/" in n or "/datasets/" in n for n in names)
            if key == "quick_update":
                assert "CeSR_v0_16_Update/payload/static/index.html" in names
                assert "CeSR_v0_16_Update/payload/static/app.js" in names
                archive.extractall(tmp_path / "extracted")
    patch = tmp_path / "extracted/CeSR_v0_16_Update"
    result = update.apply_update(patch, baseline)
    assert result["status"] == "complete"
    assert (baseline / "static/app.js").read_text() == "// real UI changes\n"


def _mock_unix_environment(tmp_path, *, fail_runtime=False):
    project = tmp_path / "CeSR with spaces"
    project.mkdir()
    interpreter = project / ".venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$CESR_TEST_LOG"\n' +
                           ('if [[ "${1:-}" == "scripts/check_runtime.py" ]]; then exit 1; fi\n' if fail_runtime else '') +
                           'exit 0\n')
    interpreter.chmod(0o755)
    for name in ("launch_unix.sh", "setup_unix.sh"):
        shutil.copyfile(ROOT / name, project / name)
    log = tmp_path / "commands.log"
    environment = dict(os.environ, CESR_TEST_LOG=str(log))
    environment.pop("CESR_PYTHON", None)
    return project, interpreter, log, environment


def test_unix_launcher_reuses_environment_and_forwards_options(tmp_path):
    project, _, log, environment = _mock_unix_environment(tmp_path)
    result = subprocess.run(["bash", "launch_unix.sh", "--port", "8766", "--no-browser"],
                            cwd=project, env=environment, capture_output=True, text=True)
    assert result.returncode == 0
    commands = log.read_text().splitlines()
    assert commands == ["scripts/check_runtime.py", "app.py --port 8766 --no-browser"]


def test_repeated_core_setup_skips_package_installation(tmp_path):
    project, _, log, environment = _mock_unix_environment(tmp_path)
    result = subprocess.run(["bash", "setup_unix.sh", "core"], cwd=project, env=environment,
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert "Package installation was skipped" in result.stdout
    commands = log.read_text()
    assert "-m pip" not in commands
    assert "-m venv" not in commands


def test_launcher_stops_on_runtime_failure_without_installing(tmp_path):
    project, _, log, environment = _mock_unix_environment(tmp_path, fail_runtime=True)
    result = subprocess.run(["bash", "launch_unix.sh"], cwd=project, env=environment,
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert log.read_text().splitlines() == ["scripts/check_runtime.py"]


def test_explicit_missing_interpreter_is_not_silently_replaced(tmp_path):
    project, _, log, environment = _mock_unix_environment(tmp_path)
    environment["CESR_PYTHON"] = str(tmp_path / "nonexistent Python")
    result = subprocess.run(["bash", "launch_unix.sh"], cwd=project, env=environment,
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert not log.exists()
    assert "not found" in result.stdout
