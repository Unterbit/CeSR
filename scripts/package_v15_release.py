#!/usr/bin/env python3
"""Verify and package the completed CeSR v0.15 product and full audit evidence.

This is a standard-library, read-only verifier: it never imports CeSR, loads a
serialized model, trains, or evaluates predictions. It intentionally refuses to
open benchmark data until all 21 registered evaluation outcomes and the final
release-analysis completion flags exist. Run only after evaluation has finished.

    python scripts/package_v15_release.py --output-dir /path/outside/project

Both ZIPs contain CeSR_v0_15/. Extract them into the same parent directory to
merge the evidence overlay. The product alone is a summary-only evidence export.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BASE = "reports/v15_validation"
ARCHIVE_ROOT = "CeSR_v0_15/"
VERSION = "0.15.0"
STUDY_COUNTS = {"primary": 7, "diagnostics": 12, "wind_budget": 2}
WORKFLOW_RECEIPTS = ("inspect.json", "run.json", "predictions_response.json", "evaluation_response.json")
REQUIRED_XML = ("full_tests.xml", "search_policy_tests.xml", "reference_adapter_tests.xml",
                "final_audit_tests.xml", "final_studio_tests.xml")
ARCHIVE_NAMES = {"product": "CeSR_v0_15_Model_Studio.zip", "evidence": "CeSR_v0_15_Audit_Evidence.zip"}
MANIFEST_NAMES = {"product": "PRODUCT_MANIFEST_V15.json", "evidence": "AUDIT_EVIDENCE_MANIFEST_V15.json"}
NOTICE_NAMES = {"product": "PRODUCT_CONTENTS_V15.txt", "evidence": "AUDIT_EVIDENCE_CONTENTS_V15.txt"}
CACHE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", ".git",
               ".venv", "venv", "node_modules", ".ipynb_checkpoints", "private_cache", "private_caches"}
PRIVATE_NAMES = {".env", ".DS_Store", "Thumbs.db", ".coverage", "id_rsa", "id_ed25519"}
TEMP_SUFFIXES = (".pyc", ".pyo", ".tmp", ".partial", ".part", ".lock", ".swp", "~")
MODEL_SUFFIXES = {".joblib", ".pkl", ".pickle", ".pt", ".pth", ".h5", ".keras", ".onnx"}
ARCHIVE_SUFFIXES = {".zip", ".tar", ".gz", ".tgz", ".7z"}
TERMINAL_EVALUATIONS = {"complete", "training_failed", "evaluation_failed", "reference_not_completed"}
BLOCK_SIZE = 1024 * 1024


class ReleaseIntegrityError(RuntimeError):
    """A declared release boundary or recorded identity does not match."""


def require(condition, message):
    if not condition:
        raise ReleaseIntegrityError(message)


def canonical_digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def normalized_relative(value):
    require(isinstance(value, str) and value and "\\" not in value, f"Unsafe relative path: {value!r}")
    path = PurePosixPath(value)
    require(not path.is_absolute() and not any(p in {".", ".."} for p in value.split("/"))
            and path.as_posix() == value and ":" not in value, f"Unsafe relative path: {value!r}")
    return path.as_posix()


def child_path(parent, relative):
    return parent + "/" + normalized_relative(relative)


def by_id(rows, key, label):
    require(isinstance(rows, list), f"{label} must be a list.")
    result = {}
    for row in rows:
        ident = row.get(key)
        require(isinstance(ident, str) and ident and ident not in result, f"Duplicate/missing {key} in {label}: {ident!r}")
        result[ident] = row
    return result


def timestamp(value, label):
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ReleaseIntegrityError(f"Invalid timestamp in {label}: {value!r}") from exc
    require(result.utcoffset() is not None, f"Timezone missing from {label}.")
    return result


def excluded_cache(relative):
    path = PurePosixPath(relative)
    return (any(p in CACHE_PARTS or p.endswith(".egg-info") for p in path.parts)
            or path.name in PRIVATE_NAMES or path.name.startswith(".env.")
            or path.name.startswith("DELIVERY_SHA256") or path.name.endswith(TEMP_SUFFIXES))


class Repository:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.checked = {}
        self._cache = {}

    def path(self, relative):
        relative = normalized_relative(relative)
        path = self.root / relative
        require(path.resolve().is_relative_to(self.root), f"Path escapes project: {relative}")
        for parent in (path, *path.parents):
            if parent == self.root:
                break
            require(not parent.is_symlink(), f"Symlinks are not release artifacts: {relative}")
        require(path.is_file(), f"Required release file is missing: {relative}")
        return path

    @staticmethod
    def signature(path):
        value = path.stat()
        return value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_ino

    def read(self, relative):
        path = self.path(relative)
        before = self.signature(path)
        raw = path.read_bytes()
        require(before == self.signature(path), f"File changed while reading: {relative}")
        self._cache[relative] = (before, hashlib.sha256(raw).hexdigest())
        try:
            return json.loads(raw)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ReleaseIntegrityError(f"Invalid JSON: {relative}") from exc

    def sha(self, relative):
        path = self.path(relative)
        before = self.signature(path)
        cached = self._cache.get(relative)
        if cached and cached[0] == before:
            return cached[1]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
                digest.update(block)
        require(before == self.signature(path), f"File changed while hashing: {relative}")
        value = digest.hexdigest()
        self._cache[relative] = (before, value)
        return value

    def verify(self, relative, expected):
        require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
                f"Missing/invalid SHA-256 for {relative}")
        require(self.sha(relative) == expected, f"SHA-256 mismatch: {relative}")
        previous = self.checked.setdefault(relative, expected)
        require(previous == expected, f"Conflicting registered identities: {relative}")

    def tree(self, relative):
        folder = self.root / normalized_relative(relative)
        require(folder.is_dir() and not folder.is_symlink(), f"Required release directory is missing: {relative}")
        found, excluded = set(), []
        for path in sorted(folder.rglob("*")):
            rel = path.relative_to(self.root).as_posix()
            require(not path.is_symlink(), f"Symlinks are not release artifacts: {rel}")
            if path.is_file():
                if excluded_cache(rel):
                    excluded.append(rel)
                else:
                    self.path(rel)
                    found.add(rel)
        return found, excluded


def completion_gate(repo):
    """Read JSON metadata only. No dataset or model bytes may be opened here."""
    analysis = repo.read(f"{BASE}/release_analysis.json")
    meta = analysis.get("meta", {})
    require(meta.get("version") == VERSION and meta.get("evaluation_complete") is True
            and meta.get("all_studies_sealed") is True,
            "Packaging requires release_analysis.meta evaluation_complete=true and all_studies_sealed=true.")
    studies = {}
    for name, expected_count in STUDY_COUNTS.items():
        prefix = f"{BASE}/{name}"
        plan = repo.read(f"{prefix}/protocol.json")
        jobs = by_id(plan.get("jobs"), "run_id", f"{name} jobs")
        require(len(jobs) == expected_count, f"{name}: expected {expected_count} declared fits.")
        outcomes = {}
        for run_id in jobs:
            require("/" not in run_id and "\\" not in run_id and run_id not in {".", ".."}, "Unsafe run ID.")
            outcome = repo.read(f"{prefix}/runs/{run_id}/evaluation.json")
            require(outcome.get("run_id") == run_id and outcome.get("status") in TERMINAL_EVALUATIONS,
                    f"{name}/{run_id}: evaluation is incomplete.")
            require(outcome.get("completed_at"), f"{name}/{run_id}: evaluation completion time is missing.")
            outcomes[run_id] = outcome
        summary = repo.read(f"{prefix}/summary.json")
        summarized = by_id(summary.get("runs"), "run_id", f"{name} summary")
        require(summary.get("registered_runs") == summary.get("completed_outcomes") == expected_count
                and set(summarized) == set(jobs)
                and summary.get("variants")
                and all(v.get("all_registered_outcomes_present") is True for v in summary["variants"]),
                f"{name}: the full registered outcome denominator is missing.")
        studies[name] = {"plan": plan, "jobs": jobs, "outcomes": outcomes, "summary": summary,
                         "summarized": summarized}
    require(sum(len(s["outcomes"]) for s in studies.values()) == 21, "All 21 terminal evaluations are required.")
    analyzed = by_id(analysis.get("studies"), "id", "release analysis studies")
    require(set(analyzed) == set(STUDY_COUNTS), "Release analysis omits or adds a study.")
    for name, study in studies.items():
        rows = by_id(analyzed[name].get("rows"), "run_id", f"{name} analysis rows")
        require(set(rows) == set(study["jobs"]), f"{name}: release analysis does not cover all fits.")
        for run_id, result in study["outcomes"].items():
            for field in ("status", "score", "reference_completed"):
                require(rows[run_id].get(field) == result.get(field)
                        and study["summarized"][run_id].get(field) == result.get(field),
                        f"{name}/{run_id}: {field} differs across recorded summaries.")
    return analysis, studies


def verify_bundle(repo, bundle, *, expected_count=None):
    """Verify serialized bytes and manifest links without deserializing anything."""
    manifest = repo.read(f"{bundle}/manifest.json")
    require(manifest.get("format") == "cesr-model-1", f"Unknown bundle manifest: {bundle}")
    files = manifest.get("files")
    require(isinstance(files, dict) and files, f"Empty bundle file manifest: {bundle}")
    required = {f"{bundle}/manifest.json"}
    for relative, expected in files.items():
        path = child_path(bundle, relative)
        repo.verify(path, expected)
        required.add(path)
    repo.verify(f"{bundle}/model.joblib", manifest.get("model_sha256"))
    candidate_manifest = f"{bundle}/candidates/manifest.json"
    if expected_count is not None or (repo.root / candidate_manifest).is_file():
        candidates = repo.read(candidate_manifest)
        require(candidates.get("version") == "cesr-candidates-1" and candidates.get("test_data_used") is False,
                f"Candidate selection boundary is invalid: {candidate_manifest}")
        models = candidates.get("models")
        require(isinstance(models, list) and (expected_count is None or len(models) == expected_count),
                f"Retained candidate count differs from its training receipt: {candidate_manifest}")
        identities = set()
        for model in models:
            identity = str(model.get("trial"))
            require(identity not in identities, f"Duplicate retained trial in {candidate_manifest}: {identity}")
            identities.add(identity)
            require(model.get("evidence") == "selection_cv", f"Unexpected retained candidate evidence: {candidate_manifest}")
            for kind in ("model", "oof"):
                path = child_path(bundle, model.get(f"{kind}_path"))
                repo.verify(path, model.get(f"{kind}_sha256"))
                required.add(path)
        required.add(candidate_manifest)
    return required


def verify_release(repo):
    # This gate precedes every model/data read, including hashing.
    analysis, studies = completion_gate(repo)
    print("All 21 terminal outcomes found; checking frozen identities.", file=sys.stderr, flush=True)
    orchestration = repo.read(f"{BASE}/orchestration_protocol.json")
    barrier = repo.read(f"{BASE}/all_studies_sealed.json")
    require(set(orchestration.get("studies", [])) == set(STUDY_COUNTS)
            and set(barrier.get("studies", [])) == set(STUDY_COUNTS)
            and barrier.get("test_evaluation_begins_after_this_record") is True,
            "Global all-studies-before-TEST ordering is not recorded.")
    repo.verify("scripts/run_v15_studies.py", orchestration.get("driver_sha256"))
    progress = repo.read(f"{BASE}/orchestration_progress.json")
    progress_ids = {(r.get("study"), r.get("run_id")) for r in progress.get("completed", [])}
    expected_ids = {(name, run_id) for name, s in studies.items() for run_id in s["jobs"]}
    require(progress.get("total") == 21 and len(progress.get("completed", [])) == 21 and progress_ids == expected_ids,
            "Orchestration progress does not contain all 21 terminal fits.")
    source_files, required_evidence, seals_at, starts_at = {}, set(), [], []
    run_statuses = Counter()
    candidate_count = 0
    for name, study in studies.items():
        prefix = f"{BASE}/{name}"
        plan = study["plan"]
        require(plan.get("format") == "cesr-frozen-audit-1"
                and plan.get("plan_sha256") == canonical_digest({k: v for k, v in plan.items() if k != "plan_sha256"}),
                f"{name}: protocol identity changed.")
        require(study["summary"].get("plan_sha256") == plan["plan_sha256"], f"{name}: summary belongs to another plan.")
        require(isinstance(plan.get("source_files"), dict) and plan["source_files"], f"{name}: no frozen source map.")
        if source_files:
            require(source_files == plan["source_files"], "The three registered source snapshots differ.")
        source_files = plan["source_files"]
        frozen = repo.read(f"{prefix}/seal.json")
        repo.verify(f"{prefix}/seal.json", barrier.get("seal_hashes", {}).get(name))
        require(frozen.get("seal_sha256") == canonical_digest({k: v for k, v in frozen.items() if k != "seal_sha256"})
                and frozen.get("plan_sha256") == plan["plan_sha256"]
                and frozen.get("all_training_finished_before_test") is True, f"{name}: invalid training seal.")
        sealed_runs = by_id(frozen.get("runs"), "run_id", f"{name} seal")
        require(set(sealed_runs) == set(study["jobs"]), f"{name}: seal omits or adds a declared fit.")
        sealed_at = timestamp(frozen.get("sealed_at"), f"{name} seal")
        seals_at.append(sealed_at)
        marker = repo.read(f"{prefix}/evaluation_started.json")
        require(marker.get("plan_sha256") == plan["plan_sha256"] and marker.get("seal_sha256") == frozen["seal_sha256"],
                f"{name}: evaluation marker belongs to another freeze.")
        starts_at.append(timestamp(marker.get("started_at"), f"{name} evaluation marker"))
        for run_id, job in study["jobs"].items():
            run = f"{prefix}/runs/{run_id}"
            receipt_path = f"{run}/training_receipt.json"
            receipt = repo.read(receipt_path)
            sealed = sealed_runs[run_id]
            repo.verify(receipt_path, sealed.get("receipt_sha256"))
            require(receipt.get("status") in {"complete", "failed"}
                    and receipt.get("status") == sealed.get("status")
                    and receipt.get("test_opened") is False
                    and receipt.get("plan_sha256") == plan["plan_sha256"]
                    and receipt.get("artifact_hashes") == sealed.get("artifact_hashes"),
                    f"{name}/{run_id}: training receipt violates its frozen boundary.")
            require(timestamp(receipt.get("completed_at"), receipt_path) <= sealed_at,
                    f"{name}/{run_id}: training completed after sealing.")
            for field in ("run_id", "dataset", "variant", "role", "settings"):
                require(receipt.get(field) == job.get(field), f"{name}/{run_id}: receipt {field} differs from protocol.")
            required_evidence.add(receipt_path)
            for relative, expected in receipt["artifact_hashes"].items():
                path = child_path(run, relative)
                repo.verify(path, expected)
                required_evidence.add(path)
            if receipt["status"] == "complete":
                bundle = child_path(run, receipt.get("bundle"))
                require(receipt["artifact_hashes"], f"{name}/{run_id}: completed delivery has no frozen artifacts.")
                require(type(receipt.get("candidate_count")) is int and receipt["candidate_count"] >= 1,
                        f"{name}/{run_id}: completed retained-candidate count is missing.")
                bundle_files = verify_bundle(repo, bundle, expected_count=receipt["candidate_count"])
                frozen_paths = {child_path(run, p) for p in receipt["artifact_hashes"]}
                require(bundle_files <= frozen_paths, f"{name}/{run_id}: a required bundle artifact was not frozen.")
                required_evidence.update(bundle_files)
                candidate_count += receipt["candidate_count"]
            result = study["outcomes"][run_id]
            run_statuses[result["status"]] += 1
            require(result.get("plan_sha256") == plan["plan_sha256"]
                    and result.get("seal_sha256") == frozen["seal_sha256"]
                    and result.get("model_refitted") is False and result.get("selection_changed") is False,
                    f"{name}/{run_id}: result does not use the declared frozen selection.")
            require(result.get("reference_completed") == receipt.get("reference_completed")
                    and result.get("model_delivery_status") == receipt.get("model_delivery_status"),
                    f"{name}/{run_id}: result changes the recorded model/reference completion status.")
            for field in ("run_id", "dataset", "variant", "role"):
                require(result.get(field) == job.get(field), f"{name}/{run_id}: result {field} differs from protocol.")
            starts_at.append(timestamp(result.get("started_at"), f"{run}/evaluation.json"))
            require(timestamp(result.get("completed_at"), f"{run}/evaluation.json") >= starts_at[-1],
                    f"{name}/{run_id}: reversed evaluation timestamps.")
            if job.get("role") == "reference_reproduction" and receipt.get("reference_completed") is not True:
                require(result.get("score") is None and result["status"] in {"reference_not_completed", "training_failed"}
                        and (result.get("comparison") or {}).get("reference_met") is not True,
                        f"{name}/{run_id}: baseline-only delivery is mislabeled as reference reproduction.")
            if result["status"] == "complete":
                required_evidence.add(f"{run}/selected_predictions.csv")
            for candidate in result.get("candidates", []):
                ident = candidate.get("candidate_id", "")
                if candidate.get("status") == "complete" and ident.startswith("trial-"):
                    required_evidence.add(child_path(run, f"candidate-{ident[6:]}-predictions.csv"))
        print(f"Verified {name}: {len(study['jobs'])} frozen fits.", file=sys.stderr, flush=True)
    require(min(starts_at) >= max(seals_at), "An evaluation timestamp precedes the last study seal.")
    for relative, expected in source_files.items():
        repo.verify(relative, expected)
    require(analysis["meta"].get("source_hash") == canonical_digest(source_files), "Release analysis source identity differs.")
    require(analysis["meta"].get("environment_hash") == canonical_digest(studies["primary"]["plan"]["environment"]),
            "Release analysis environment identity differs.")
    inputs = repo.read(f"{BASE}/release_analysis_inputs.sha256.json")
    require(isinstance(inputs, dict) and inputs, "Release analysis input hashes are missing.")
    for relative, expected in inputs.items():
        repo.verify(relative, expected)

    # All completion/freeze checks above passed. Opening original TRAIN/TEST
    # bytes below is provenance verification only; no model is loaded or fitted.
    historic = repo.read("reports/v13_fresh/study_plan.json")
    historical_datasets = by_id(historic.get("datasets"), "name", "v13 official datasets")
    declared_datasets = {d["name"] for d in studies["primary"]["plan"]["datasets"]}
    require(len(historical_datasets) == 7 and set(historical_datasets) == declared_datasets,
            "The archived official split list must contain the seven registered public datasets.")
    data_files = {}
    for dataset in historical_datasets.values():
        for partition in ("train", "test"):
            entry = dataset[partition]
            relative = normalized_relative(entry["path"])
            prefix = "benchmark_data/v13_fresh_train/" if partition == "train" else "benchmark_holdout/v13_fresh/"
            require(relative.startswith(prefix), f"Unexpected official {partition} location: {relative}")
            repo.verify(relative, entry.get("sha256"))
            data_files[relative] = entry["sha256"]
    for study in studies.values():
        plan = study["plan"]
        for dataset in plan["datasets"]:
            for partition in ("train", "test"):
                original = dataset[partition]
                historical = historical_datasets[dataset["name"]][partition]
                declared_path = PurePosixPath(original["path"])
                try:
                    relative = declared_path.relative_to(PurePosixPath(plan["repo"])).as_posix()
                except ValueError as exc:
                    raise ReleaseIntegrityError("Registered dataset path escapes the original project.") from exc
                require(relative == historical["path"] and original["sha256"] == historical["sha256"],
                        f"Registered data differs from archived provenance: {dataset['name']} {partition}")
    comparators = repo.read("reports/v13_fresh/sources/published_comparators.json")
    comparator_datasets = by_id(comparators.get("datasets"), "name", "published comparators")
    require(set(comparator_datasets) == declared_datasets, "Comparator metadata omits or adds a registered dataset.")
    csv_files = {}
    for dataset in comparator_datasets.values():
        for partition in ("train", "test"):
            require(dataset.get(f"{partition}_sha256") == historical_datasets[dataset["name"]][partition]["sha256"],
                    f"Comparator {partition} identity differs: {dataset['name']}")
        for source in dataset.get("source_tables", []):
            relative = normalized_relative(source["relative_path"])
            require(relative.startswith("reports/v12_analysis/sources/") and relative.endswith(".csv"),
                    f"Unexpected comparator source table: {relative}")
            expected = source.get("sha256")
            require(relative not in csv_files or csv_files[relative] == expected,
                    f"Conflicting comparator source identities: {relative}")
            csv_files[relative] = expected
    require(len(csv_files) == 66, f"Expected all 66 distinct comparator CSVs; found {len(csv_files)}.")
    for relative, expected in csv_files.items():
        repo.verify(relative, expected)
    for relative in required_evidence:
        repo.path(relative)
    for relative in REQUIRED_XML:
        repo.path(f"{BASE}/{relative}")
    for relative in WORKFLOW_RECEIPTS:
        repo.path(f"{BASE}/product_workflow/{relative}")
    workflow_bundles = sorted((repo.root / BASE / "product_workflow/workspace/runs").glob("*/bundle/manifest.json"))
    require(workflow_bundles, "The recorded actual API workflow model bundle is missing.")
    for path in workflow_bundles:
        required_evidence.update(verify_bundle(repo, path.parent.relative_to(repo.root).as_posix()))
    return {
        "analysis": analysis, "studies": studies, "source_files": source_files,
        "required_evidence": required_evidence, "analysis_inputs": set(inputs),
        "data_files": data_files, "csv_files": csv_files,
        "checks": {
            "all_21_terminal_outcomes_present": True, "all_studies_sealed_before_any_evaluation": True,
            "orchestration_driver_sha256_verified": True, "registered_source_sha256_verified": True,
            "sealed_receipt_and_artifact_sha256_verified": True, "candidate_model_and_oof_sha256_verified": True,
            "bundle_manifest_sha256_verified": True, "release_analysis_inputs_sha256_verified": True,
            "official_split_sha256_verified": True, "comparator_source_sha256_verified": True,
            "models_deserialized": False, "models_trained_or_evaluated": False,
            "registered_runs": 21, "distinct_public_datasets": 7, "official_split_files": len(data_files),
            "comparator_source_csvs": len(csv_files), "retained_candidates": candidate_count,
            "evaluation_status_counts": dict(sorted(run_statuses.items())),
            "source_files": len(source_files), "hashed_recorded_files": len(repo.checked),
        },
    }


def collect_files(repo, verified):
    product, evidence = set(), set()
    omitted = {"product": [], "evidence": []}
    product_trees = ("paretosignal", "scripts", "static", "tests", "docs", "third_party", ".streamlit",
                     "examples", "benchmarks", "advanced_benchmarks")
    for directory in product_trees:
        files, skipped = repo.tree(directory)
        omitted["product"].extend(skipped)
        for relative in files:
            path = PurePosixPath(relative)
            if path.suffix.lower() in MODEL_SUFFIXES | ARCHIVE_SUFFIXES:
                omitted["product"].append(relative)
                continue
            if directory in {"examples", "benchmarks", "advanced_benchmarks"}:
                require(repo.path(relative).stat().st_size <= 8 * 1024 * 1024,
                        f"Example exceeds the declared small-example scope: {relative}")
            product.add(relative)
    for path in sorted(repo.root.iterdir()):
        if path.is_file() and path.suffix.lower() in {".py", ".md", ".txt", ".toml", ".bat", ".sh"}:
            relative = path.name
            if excluded_cache(relative) or relative.startswith("test_results"):
                omitted["product"].append(relative)
            else:
                product.add(relative)
    # Extra tool source remains usable; historical sample recordings/reports are
    # outside this release's compact generated-example and benchmark scopes.
    for path in sorted((repo.root / "extras").rglob("*")):
        if path.is_file():
            relative = path.relative_to(repo.root).as_posix()
            if not excluded_cache(relative) and path.suffix.lower() in {".py", ".md", ".txt"}:
                product.add(relative)
            else:
                omitted["product"].append(relative)
    product.update(verified["source_files"])
    compact = {f"{BASE}/{name}" for name in (
        "release_analysis.json", "release_analysis_inputs.sha256.json", "primary_scores.csv", "dom_validation.json",
        "orchestration_protocol.json", "orchestration_progress.json", "all_studies_sealed.json")}
    compact.update(path.relative_to(repo.root).as_posix() for path in (repo.root / BASE).glob("*.xml"))
    for study in STUDY_COUNTS:
        compact.update(f"{BASE}/{study}/{name}" for name in
                       ("protocol.json", "seal.json", "evaluation_started.json", "summary.json", "SUMMARY.md"))
        compact.add(f"{BASE}/configs/{study}.json")
    compact.update(f"{BASE}/product_workflow/{name}" for name in WORKFLOW_RECEIPTS)
    compact.update(("reports/v14_validation/public_summary.json", "reports/v13_fresh/sources/published_comparators.json"))
    product.update(compact)
    evidence_tree, skipped = repo.tree(BASE)
    # Only the three registered studies, their orchestration/analysis/validation
    # records and the recorded generated-data API workflow belong to this audit.
    allowed_directories = set(STUDY_COUNTS) | {"configs", "orchestration_logs", "product_workflow"}
    for relative in evidence_tree:
        remainder = PurePosixPath(relative).relative_to(BASE)
        if len(remainder.parts) == 1 or remainder.parts[0] in allowed_directories:
            evidence.add(relative)
        else:
            omitted["evidence"].append(relative)
    omitted["evidence"].extend(skipped)
    provenance, skipped = repo.tree("reports/v13_fresh/sources")
    evidence.update(provenance)
    omitted["evidence"].extend(skipped)
    evidence.update(verified["data_files"])
    evidence.update(verified["csv_files"])
    evidence.update(("reports/v13_fresh/study_plan.json", "reports/v13_fresh/primary_v13.csv",
                     "reports/v14_validation/public_summary.json", "reports/v14_validation/public_protocol.json"))
    require(verified["required_evidence"] <= evidence,
            "Evidence selection would omit required frozen artifacts: " + ", ".join(sorted(verified["required_evidence"] - evidence)[:5]))
    require(verified["analysis_inputs"] <= (product | evidence),
            "The combined release would omit recorded analysis inputs.")
    for relative in product | evidence:
        require(not excluded_cache(relative), f"A required release file conflicts with cache/private-file exclusions: {relative}")
        repo.path(relative)
    require(not any(p.startswith(("benchmark_data/", "benchmark_holdout/", "workspace/", "outputs/", "comparison_reports/"))
                    for p in product), "Product unexpectedly contains public partitions or local workspaces.")
    require(not any("/runs/" in p and p.startswith(BASE + "/") for p in product),
            "Product must remain a compact summary-only evidence export.")
    require("README.md" in product and "README_CESR_V0_15.md" in product and "VALIDATION_CESR_V0_15.md" in product,
            "Current v0.15 product documentation is missing.")
    readme = repo.path("README.md").read_text(encoding="utf-8")
    require(readme.startswith("# CeSR v0.15"), "The product main README is not v0.15.")
    return {"product": product, "evidence": evidence}, omitted


def scopes():
    return {
        "product": {
            "evidence_completeness": "summary_only_until_full_audit_evidence_archive_is_merged",
            "included": [
                "All current executable source, static assets, tests, docs, launchers, dependency files and third-party notices.",
                "Small example tables/plots/code and generated benchmarks, excluding serialized historical models.",
                "All exact frozen source files and the recorded orchestration driver.",
                "Compact v0.15 release analysis, all three protocols/seals/summaries/configurations, XML receipts and DOM checks.",
                "Four top-level recorded actual API workflow JSON receipts.",
                "v0.14 public summary and the v0.13 published comparator extraction JSON.",
            ],
            "excluded": [
                "Public TRAIN/TEST partitions and publication source CSVs (supplied in the evidence archive).",
                "Per-run v0.15 fitted bundles, retained models/OOF arrays, predictions and full logs (supplied in evidence).",
                "Local workspace, environments, caches, private/temporary files, package metadata and old DELIVERY manifests.",
                "Old outputs/comparison_reports/validation trees, historical serialized models and unrelated public datasets.",
                "Historical extras sample recordings and sample-report outputs; extra-tool source/docs remain included.",
            ],
        },
        "evidence": {
            "evidence_completeness": "full_recorded_v15_audit_artifacts; requires_matching_product_source_for_reexecution",
            "included": [
                "Every file in the three declared v0.15 study trees: receipts, protocols, seals, runs, bundles, candidates, OOF arrays, predictions and logs.",
                "Orchestration records/logs, release analysis, XML/DOM validation receipts and the full recorded generated-data API workflow.",
                "Seven original official TRAIN and TEST partitions (14 files), their v0.13 provenance records and source archives.",
                "All 66 unique original source CSVs referenced by published_comparators.json.",
                "v0.13 study plan and primary result CSV; v0.14 public summary and protocol.",
            ],
            "excluded": [
                "Executable project source (supplied in the matching product archive; frozen copies inside bundles are retained).",
                "Unrelated historical runs/models, local workspace outside the recorded workflow, environments, caches and temporary/private files.",
                "Output release ZIPs and old DELIVERY manifests.",
            ],
        },
    }


def notice(kind):
    common = (
        "CeSR v0.15 release contents\n\n"
        "Both ZIPs use the root CeSR_v0_15/. Extract them into the same parent directory and merge that root.\n"
        "See docs/AUDIT_EVIDENCE_LAYOUT_V15.md for portability and interpretation.\n"
        "Recorded protocols contain original absolute paths. Preserve them and register new studies for a new machine.\n"
        "SHA-256 and ZIP CRC checks verify the archived bytes against recorded identities; they do not establish scientific validity or authenticity of external claims.\n"
        "The public results are single-seed development re-evaluations on seven previously exposed datasets.\n"
        "A completed baseline is not a completed requested reference. Current architecture defaults do not establish exact publication-recipe reproduction.\n\n"
    )
    if kind == "product":
        common += (
            "PRODUCT: runnable app/source plus SUMMARY-ONLY audit evidence.\n"
            "This ZIP deliberately omits full run artifacts, model candidates, OOF arrays, prediction CSVs and public benchmark partitions.\n"
            "Merge CeSR_v0_15_Audit_Evidence.zip to obtain all recorded artifacts and datasets before attempting full artifact verification or rerunning the study.\n"
            "Historical example documents and tables illustrate capabilities; their presence is not new v0.15 validation evidence.\n"
        )
    else:
        common += (
            "EVIDENCE: complete recorded artifacts of all 21 registered v0.15 fits, including terminal failures, and the actual generated-data API workflow.\n"
            "Use together with CeSR_v0_15_Model_Studio.zip. Source/runtime dependencies and hardware are not installed by extraction.\n"
            "Models are retained as serialized bytes. The release packager verified their hashes without loading or executing them.\n"
            "This evidence does not include original authors' per-example predictions or fully reconstructed publication training recipes.\n"
        )
    for heading in ("included", "excluded"):
        common += "\n" + heading.upper() + "\n" + "\n".join("- " + s for s in scopes()[kind][heading]) + "\n"
    return common.encode("utf-8")


def zip_info(relative, created, mode=0o644):
    info = zipfile.ZipInfo(ARCHIVE_ROOT + relative, date_time=created.timetuple()[:6])
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | mode) << 16
    return info


def write_archive(repo, files, temporary, kind, verified, excluded, created):
    entries = {}
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for index, relative in enumerate(sorted(files), 1):
            path = repo.path(relative)
            before = repo.signature(path)
            mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
            digest, size = hashlib.sha256(), 0
            with path.open("rb") as source, archive.open(zip_info(relative, created, mode), "w", force_zip64=True) as target:
                for block in iter(lambda: source.read(BLOCK_SIZE), b""):
                    target.write(block)
                    digest.update(block)
                    size += len(block)
            require(before == repo.signature(path), f"File changed while packaging: {relative}")
            expected = repo.checked.get(relative)
            if expected is not None:
                require(digest.hexdigest() == expected, f"A verified file changed before packaging: {relative}")
            entries[relative] = {"sha256": digest.hexdigest(), "bytes": size}
            if index % 250 == 0:
                print(f"{kind}: archived {index}/{len(files)} source files.", file=sys.stderr, flush=True)
        raw = notice(kind)
        notice_name = NOTICE_NAMES[kind]
        require(notice_name not in entries and MANIFEST_NAMES[kind] not in entries, "Generated manifest/notice name collides with a source file.")
        archive.writestr(zip_info(notice_name, created), raw)
        entries[notice_name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        manifest = {
            "format": "cesr-v15-content-manifest-1", "version": VERSION, "archive_kind": kind,
            "created_utc": created.isoformat(), "archive_root": ARCHIVE_ROOT,
            "companion_archive": ARCHIVE_NAMES["evidence" if kind == "product" else "product"],
            "scope": scopes()[kind], "verification": verified["checks"],
            "registered_plans": {name: s["plan"]["plan_sha256"] for name, s in verified["studies"].items()},
            "frozen_source_files": verified["source_files"],
            "excluded_files_within_selected_trees": sorted(set(excluded)),
            "file_count_excluding_this_manifest": len(entries), "uncompressed_bytes_excluding_this_manifest": sum(v["bytes"] for v in entries.values()),
            "manifest_self_hash": "Excluded to avoid self-reference; the external release receipt hashes the complete ZIP.",
            "files": entries,
        }
        raw_manifest = json_bytes(manifest)
        archive.writestr(zip_info(MANIFEST_NAMES[kind], created), raw_manifest)
    return manifest, hashlib.sha256(raw_manifest).hexdigest()


def verify_archive(path, manifest, expected_manifest_sha):
    kind = manifest["archive_kind"]
    expected_names = {ARCHIVE_ROOT + p for p in manifest["files"]} | {ARCHIVE_ROOT + MANIFEST_NAMES[kind]}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == expected_names, "ZIP member inventory differs from its content manifest.")
        # Reading every member to EOF verifies its ZIP CRC as well as our SHA-256.
        for relative, details in manifest["files"].items():
            digest, size = hashlib.sha256(), 0
            with archive.open(ARCHIVE_ROOT + relative) as stream:
                for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
                    digest.update(block)
                    size += len(block)
            require(digest.hexdigest() == details["sha256"] and size == details["bytes"], f"Archived SHA-256/size mismatch: {relative}")
        raw = archive.read(ARCHIVE_ROOT + MANIFEST_NAMES[kind])
        require(hashlib.sha256(raw).hexdigest() == expected_manifest_sha and json.loads(raw) == manifest,
                "Archived content manifest differs from the verified manifest.")
        uncompressed_bytes = sum(info.file_size for info in archive.infolist())
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size,
            "file_count": len(expected_names), "manifest_sha256": expected_manifest_sha,
            "crc_verified": True, "every_file_sha256_verified": True,
            "uncompressed_bytes": uncompressed_bytes}


def package(root, output_dir, *, check_only=False):
    repo = Repository(root)
    output_dir = Path(output_dir).expanduser().resolve()
    require(not output_dir.is_relative_to(repo.root), "Place --output-dir outside the project to prevent recursive release inclusion.")
    receipt_path = output_dir / "CeSR_v0_15_Release_Receipt.json"
    targets = {kind: output_dir / filename for kind, filename in ARCHIVE_NAMES.items()}
    if not check_only:
        require(not any(p.exists() for p in [receipt_path, *targets.values()]),
                "A release archive or receipt already exists in this output directory. Choose a new directory.")
    verified = verify_release(repo)
    files, omitted = collect_files(repo, verified)
    if check_only:
        return {"check_only": True, "checks": verified["checks"],
                "selected_file_counts": {k: len(v) for k, v in files.items()}, "scope": scopes()}
    output_dir.mkdir(parents=True, exist_ok=True)
    created = datetime.now(timezone.utc)
    manifests, receipts, staged = {}, {}, {}
    try:
        for kind in ARCHIVE_NAMES:
            handle, filename = tempfile.mkstemp(prefix=ARCHIVE_NAMES[kind] + ".", suffix=".partial", dir=output_dir)
            os.close(handle)
            temporary = Path(filename)
            staged[kind] = temporary
            manifests[kind], manifest_sha = write_archive(repo, files[kind], temporary, kind, verified, omitted[kind], created)
            print(f"Verifying {kind} ZIP CRC and every member SHA-256.", file=sys.stderr, flush=True)
            receipts[kind] = verify_archive(temporary, manifests[kind], manifest_sha)
        shared = set(manifests["product"]["files"]) & set(manifests["evidence"]["files"])
        require(all(manifests["product"]["files"][p] == manifests["evidence"]["files"][p] for p in shared),
                "Shared product/evidence paths differ; overlay would change recorded content.")
        # Recheck mutable metadata/source/artifact identities immediately before
        # publishing either ZIP. This detects edits during long compression jobs.
        for relative, expected in repo.checked.items():
            require(repo.sha(relative) == expected, f"Verified source/evidence changed during packaging: {relative}")
        for kind, path in staged.items():
            require(not targets[kind].exists(), f"Release target appeared during packaging: {targets[kind]}")
            path.rename(targets[kind])
            receipts[kind].update(path=str(targets[kind]), archive_root=ARCHIVE_ROOT,
                                  manifest=MANIFEST_NAMES[kind], scope=scopes()[kind])
        receipt = {"format": "cesr-v15-release-receipt-1", "version": VERSION,
                   "created_utc": created.isoformat(), "checks": verified["checks"],
                   "overlay_shared_paths": len(shared), "overlay_shared_paths_identical": True,
                   "archives": receipts}
        with receipt_path.open("xb") as stream:
            stream.write(json_bytes(receipt))
        receipt["release_receipt_path"] = str(receipt_path)
        return receipt
    finally:
        for path in staged.values():
            if path.exists():
                path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="New release directory outside the project.")
    parser.add_argument("--repo", type=Path, default=ROOT, help="Project root (default: this script's parent project).")
    parser.add_argument("--check-only", action="store_true", help="After the evaluation-complete gate, verify all recorded bytes and inventories without writing ZIPs.")
    args = parser.parse_args()
    try:
        result = package(args.repo, args.output_dir, check_only=args.check_only)
    except (ReleaseIntegrityError, FileNotFoundError, zipfile.BadZipFile, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Release packaging stopped: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
