#!/usr/bin/env python3
"""Frozen operational development re-evaluation of the seven archived v13 tasks.

Run phases in order: plan, train, seal, evaluate, summarize. The TEST partitions
were exposed during v13 development; they are never described as fresh evidence.
The plan reads their expected hashes from the archived v13 manifest, without
opening TEST files. All seven training outcomes must be sealed before TEST is
opened. Failed tasks remain in the seven-task denominator and are not retried.

This script deliberately has no budget, metric, candidate, or per-dataset tuning
overrides. Training uses only the same labelled TRAIN data. Publication scores
are reporting references and are not passed to AutoML.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time
import traceback


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EVIDENCE = "development_re_evaluation"
EVIDENCE_LABEL = "Development re-evaluation: these official TEST outcomes were already exposed in v13."
FORMAT = "cesr-v14-public-development-1"
DATASETS = (
    "ECGFiveDays", "SwedishLeaf", "CricketX", "SonyAIBORobotSurface2",
    "Meat", "WindTurbinePower", "NaturalGasPricesSentiment",
)
REFERENCE_PATHS = (
    "reports/v13_fresh/study_plan.json",
    "reports/v13_fresh/sources/published_comparators.json",
    "reports/v13_fresh/primary_v13.csv",
)
PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
    "optuna", "psutil", "sympy", "PyWavelets", "aeon", "sktime", "numba",
    "llvmlite", "pycatch22", "pysr", "juliacall", "juliapkg", "torch",
    "xgboost", "lightgbm", "catboost", "tslearn", "statsmodels",
)


class ProtocolError(RuntimeError):
    """A frozen benchmark identity or phase boundary was violated."""


def now():
    return datetime.now(timezone.utc).isoformat()


def document(**values):
    return {"format": FORMAT, "evidence_class": EVIDENCE,
            "evidence_label": EVIDENCE_LABEL, **values}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
        return
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixed_settings():
    from paretosignal.automl.contracts import SearchSettings
    return SearchSettings(time_budget_s=120.0, trial_timeout_s=30.0,
                          max_trials=40, shortlist_size=24, folds=3, seed=42,
                          selection_tolerance=0.005,  # Preserve the registered v0.14 protocol.
                          history_path=None, symbolic="off", signal_backends=True).to_dict()


def source_snapshot(repo):
    repo = Path(repo)
    # AutoML's signal adapters reuse frozen v13 representations and wrappers.
    # Freeze the local package dependencies too, without changing them.
    files = set((repo / "paretosignal").rglob("*.py"))
    files.update(repo.glob("requirements*.txt"))
    files.update(repo / name for name in (
        "paretosignal/__init__.py", "pyproject.toml", "scripts/validate_v14_public.py",
    ) if (repo / name).is_file())
    if not files or not (repo / "paretosignal/automl/contracts.py").is_file():
        raise ProtocolError("AutoML source and contracts are required for a source freeze.")
    return {file.relative_to(repo).as_posix(): sha256_file(file)
            for file in sorted(files) if file.is_file()}


def environment_snapshot():
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(), "packages": versions}


def resolve_inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ProtocolError(f"Path escapes its recorded root: {relative}")
    return path


def run_dir(out, name):
    if name not in DATASETS:
        raise ProtocolError(f"Unregistered dataset: {name}")
    return Path(out) / "public" / name


def verify_data_file(repo, record):
    path = resolve_inside(repo, record["path"])
    if not path.is_file() or sha256_file(path) != record["sha256"]:
        raise ProtocolError(f"Archived data identity mismatch: {record['path']}")
    return path


def make_plan(repo, out):
    """Freeze the protocol using archived metadata; never open a TEST file."""
    repo, out = Path(repo), Path(out)
    if (out / "public_protocol.json").exists() or (out / "public").exists():
        raise ProtocolError("A plan or public results already exist; this protocol cannot be overwritten.")
    old_plan = read_json(repo / REFERENCE_PATHS[0])
    old_targets = read_json(repo / REFERENCE_PATHS[1])
    with (repo / REFERENCE_PATHS[2]).open(newline="", encoding="utf-8") as handle:
        old_scores = {row["dataset"]: row for row in csv.DictReader(handle)}
    metadata = {row["name"]: row for row in old_plan["datasets"]}
    targets = {row["name"]: row for row in old_targets["datasets"]}
    if set(metadata) != set(DATASETS) or set(targets) != set(DATASETS) or set(old_scores) != set(DATASETS):
        raise ProtocolError("The archived reference must contain exactly the seven registered v13 tasks.")
    datasets = []
    for name in DATASETS:
        old, target, score = metadata[name], targets[name], old_scores[name]
        metric = "accuracy" if old["task"] == "classification" else "rmse"
        if target["metric"] != metric or score["published_metric"] != metric:
            raise ProtocolError(f"Reference metric mismatch for {name}.")
        if abs(float(score["published_value"]) - target["published_value"]) > 1e-12:
            raise ProtocolError(f"Publication reference mismatch for {name}.")
        for split in ("train", "test"):
            if old[split]["sha256"] != target[f"{split}_sha256"]:
                raise ProtocolError(f"Reference archive identity mismatch for {name}/{split}.")
        verify_data_file(repo, old["train"])
        # Copy the already recorded TEST hash. Do not hash or parse TEST here.
        splits = {split: {key: old[split][key] for key in (
            "path", "sha256", "bytes", "archive_doi", "archive_member",
        ) if key in old[split]} for split in ("train", "test")}
        datasets.append({"name": name, "task": old["task"], "primary_metric": metric,
                         "n_train": old["n_train"], "n_test": old["n_test"],
                         "n_features": old["n_features"], "domain": old.get("domain"),
                         **splits, "published_value": float(target["published_value"]),
                         "published_models": target["published_models"],
                         "published_method_count": target["published_method_count"],
                         "paper_doi": target.get("paper_doi"),
                         "publication_source_tables": target.get("source_tables", []),
                         "v13_value": float(score[metric]),
                         "known_exact_train_test_overlap_rows": int(score["row_overlap"] or 0)})
    plan = document(
        created_utc=now(), stage="plan", status="registered", datasets=datasets,
        settings=fixed_settings(), max_dataset_workers=2,
        source_files=source_snapshot(repo), environment=environment_snapshot(),
        reference_files={name: sha256_file(repo / name) for name in REFERENCE_PATHS},
        protocol={
            "data_policy": "Original archived TRAIN and TEST partitions; no substitutions or conversions.",
            "test_file_access": "Expected TEST hashes are copied from v13 metadata; TEST bytes are first opened only after all seven training outcomes are sealed.",
            "development_scope": EVIDENCE_LABEL,
            "split": "Three shuffled stratified folds for classification, three shuffled KFold folds for regression; seed 42. Official outer partition retained.",
            "target_use": "Publication and v13 targets are reporting references only; neither is supplied to AutoML.",
            "history": "Disabled for every task; no previous CV or TEST outcomes supplied to routing.",
            "budgets": "120 seconds shared search budget per dataset, 30 seconds per trial; loading, serialization and cleanup measured separately or in total wall time.",
            "workers": "At most two dataset processes; one numerical thread per trial by default.",
            "failures": "One registered training attempt per task. Terminal failures remain in the denominator of seven. No post-TEST retry, tuning, substitution or protocol revision.",
            "selection": "Only completed full-CV candidates are eligible; default practical tolerance and optional ensemble behavior are frozen in settings.",
            "cv_interpretation": "Selection CV is optimistic after pipeline and parameter search, not independent generalization evidence.",
            "comparison": "Compare frozen predictions with the exact archived publication split-0 point target. Best published target is chosen retrospectively across 40 classification or 21 regression methods; compute is not matched.",
            "point_tolerance": 1e-12,
            "no_equivalence_claim": "Meeting a point target does not establish statistical equivalence, universal superiority, or performance on new tasks.",
            "overlap": "Retain the official split, including the two previously identified SwedishLeaf train/test duplicate rows; report this limitation.",
            "error_analysis": "Classification correct/error counts, confusion and per-class recall; regression RMSE/MAE/R2, signed/absolute residuals, largest errors, worst-decile squared-error concentration and targets outside the TRAIN range.",
            "selection_audit": "Report registered/compatible/shortlisted/attempted/full-CV-completed coverage and failures. Untried models and candidate TEST oracles are not evaluated, so a globally best methodology cannot be inferred.",
        },
    )
    plan["plan_sha256"] = digest(plan)
    write_json(out / "public_protocol.json", plan, exclusive=True)
    return plan


def verify_plan(repo, out):
    plan = read_json(Path(out) / "public_protocol.json")
    stored = plan.get("plan_sha256")
    if stored != digest({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise ProtocolError("The registered protocol was changed.")
    if plan.get("evidence_class") != EVIDENCE or tuple(d["name"] for d in plan["datasets"]) != DATASETS:
        raise ProtocolError("The evidence label or registered seven-task suite was changed.")
    if plan["settings"] != fixed_settings() or plan["max_dataset_workers"] != 2:
        raise ProtocolError("SearchSettings differ from the fixed operational protocol.")
    current = source_snapshot(repo)
    if current != plan["source_files"]:
        changed = sorted(k for k in set(current) | set(plan["source_files"])
                         if current.get(k) != plan["source_files"].get(k))
        raise ProtocolError("Frozen source changed: " + ", ".join(changed))
    if environment_snapshot() != plan["environment"]:
        raise ProtocolError("The frozen Python/dependency environment changed.")
    for path, expected in plan["reference_files"].items():
        if sha256_file(resolve_inside(repo, path)) != expected:
            raise ProtocolError(f"Archived comparison metadata changed: {path}")
    return plan


def _failure_receipt(plan, dataset, message, *, elapsed_s=None, error_type="TrainingFailure"):
    return document(stage="train", dataset=dataset["name"], terminal_status="failed",
                    plan_sha256=plan["plan_sha256"], completed_utc=now(),
                    train_sha256=dataset["train"]["sha256"], test_data_read=False,
                    settings=plan["settings"], total_wall_s=elapsed_s,
                    error_type=error_type, error=message, selected_pipeline=None,
                    model_status=None, bundle=None)


def read_dataset(path):
    from paretosignal.automl.data import load_dataset
    return load_dataset(path, input_kind="signal_window")


def _train_one(repo_text, out_text, dataset):
    repo, out = Path(repo_text), Path(out_text)
    plan = verify_plan(repo, out)
    folder = run_dir(out, dataset["name"])
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    write_json(folder / "train_started.json", document(stage="train", dataset=dataset["name"],
               started_utc=now(), plan_sha256=plan["plan_sha256"], test_data_read=False), exclusive=True)
    with (folder / "train.log").open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        print(EVIDENCE_LABEL, flush=True)
        engine = None
        try:
            from paretosignal.automl.contracts import SearchSettings, TaskSpec
            from paretosignal.automl.engine import AutoML
            import numpy as np
            path = verify_data_file(repo, dataset["train"])
            data = read_dataset(path)
            if data.X.shape != (dataset["n_train"], dataset["n_features"]) or len(data.y) != dataset["n_train"]:
                raise ProtocolError("TRAIN shape differs from the archived manifest.")
            if data.task_hint is not None and data.task_hint != dataset["task"]:
                raise ProtocolError("TRAIN task metadata differs from the archived manifest.")
            task = TaskSpec(task=dataset["task"], input_kind="signal_window", split="iid",
                            metric=dataset["primary_metric"],
                            goal="Predict the supplied labels of fixed-length signal windows.")
            engine = AutoML(task, SearchSettings(**plan["settings"]))
            engine.fit(data.X, data.y, feature_names=data.feature_names)
            verify_plan(repo, out)
            engine.report_["benchmark"] = document(plan_sha256=plan["plan_sha256"],
                                                   dataset=dataset["name"], stage="train",
                                                   test_data_read=False)
            engine.report_["warnings"].append(EVIDENCE_LABEL)
            bundle = engine.save(folder / "bundle")
            if dataset["task"] == "classification":
                labels, counts = np.unique(data.y, return_counts=True)
                target_summary = {"class_counts": {str(label): int(count) for label, count in zip(labels, counts)}}
            else:
                target_summary = {"min": float(np.min(data.y)), "max": float(np.max(data.y)),
                                  "mean": float(np.mean(data.y)), "std": float(np.std(data.y))}
            report = read_json(Path(bundle) / "report.json")
            receipt = document(stage="train", dataset=dataset["name"], terminal_status="complete",
                plan_sha256=plan["plan_sha256"], completed_utc=now(),
                train_sha256=dataset["train"]["sha256"], test_data_read=False,
                settings=plan["settings"], total_wall_s=time.monotonic() - started,
                target_summary=target_summary, selected_pipeline=report["selected_pipeline"],
                model_status=report["status"], validation_score=report["validation_score"],
                validation_score_kind=report["validation_score_kind"], search=report["search"],
                bundle="bundle", bundle_manifest_sha256=sha256_file(Path(bundle) / "manifest.json"))
        except Exception as exc:
            traceback.print_exc()
            receipt = _failure_receipt(plan, dataset, str(exc), elapsed_s=time.monotonic() - started,
                                       error_type=type(exc).__name__)
            if engine is not None:
                from paretosignal.automl.artifacts import json_safe
                receipt["partial_search_trace"] = json_safe(getattr(engine, "leaderboard_", []))
    write_json(folder / "train_complete.json", receipt, exclusive=True)
    return {"dataset": dataset["name"], "terminal_status": receipt["terminal_status"],
            "total_wall_s": receipt["total_wall_s"], "evidence_class": EVIDENCE}


def train_all(repo, out, *, workers=2):
    if workers not in (1, 2):
        raise ProtocolError("The frozen protocol allows one or two concurrent dataset workers.")
    repo, out = Path(repo), Path(out)
    plan = verify_plan(repo, out)
    if (out / "sealed_models.json").exists() or (out / "evaluation_started.json").exists():
        raise ProtocolError("Training is closed after sealing or TEST access; no retry or retuning is permitted.")
    pending = []
    for dataset in plan["datasets"]:
        folder = run_dir(out, dataset["name"])
        receipt = folder / "train_complete.json"
        if receipt.exists():
            _verify_training_receipt(plan, dataset, folder)
            continue
        if (folder / "train_started.json").exists():
            # A previous interrupted attempt is a failure, not a free budget reset.
            write_json(receipt, _failure_receipt(plan, dataset, "Previous training attempt was interrupted before a terminal receipt.",
                                                error_type="InterruptedAttempt"), exclusive=True)
            continue
        pending.append(dataset)
    started = time.monotonic()
    if pending:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            jobs = {pool.submit(_train_one, str(repo), str(out), dataset): dataset for dataset in pending}
            for future in as_completed(jobs):
                dataset = jobs[future]
                try:
                    result = future.result()
                except Exception as exc:
                    folder = run_dir(out, dataset["name"])
                    receipt = folder / "train_complete.json"
                    if not receipt.exists():
                        write_json(receipt, _failure_receipt(plan, dataset, str(exc), error_type=type(exc).__name__), exclusive=True)
                    result = {"dataset": dataset["name"], "terminal_status": "failed", "error": str(exc)}
                print(json.dumps(document(stage="train_progress", **result)), flush=True)
    verify_plan(repo, out)
    result = document(stage="train", plan_sha256=plan["plan_sha256"], workers=workers,
                      invoked_utc=now(), phase_wall_s=time.monotonic() - started,
                      completed_datasets=len(plan["datasets"]))
    write_json(out / "training_phase.json", result)
    return result


def _verify_training_receipt(plan, dataset, folder):
    path = folder / "train_complete.json"
    if not path.is_file():
        raise ProtocolError(f"All seven training outcomes must be terminal before TEST access; missing {dataset['name']}.")
    receipt = read_json(path)
    if (receipt.get("plan_sha256") != plan["plan_sha256"] or
        receipt.get("dataset") != dataset["name"] or
        receipt.get("evidence_class") != EVIDENCE or
        receipt.get("train_sha256") != dataset["train"]["sha256"] or
        receipt.get("settings") != plan["settings"] or
        receipt.get("test_data_read") is not False or
        receipt.get("terminal_status") not in {"complete", "failed"}):
        raise ProtocolError(f"Invalid training receipt for {dataset['name']}.")
    if receipt["terminal_status"] == "failed" and (receipt.get("bundle") is not None or receipt.get("selected_pipeline") is not None):
        raise ProtocolError("A failed run cannot claim an eligible selected model.")
    return receipt


def _bundle_files(folder):
    return {path.relative_to(folder).as_posix(): sha256_file(path)
            for path in sorted(folder.rglob("*")) if path.is_file()}


def _verify_bundle(plan, dataset, folder, receipt):
    bundle = resolve_inside(folder, receipt["bundle"])
    manifest_path = bundle / "manifest.json"
    if sha256_file(manifest_path) != receipt["bundle_manifest_sha256"]:
        raise ProtocolError(f"Bundle manifest changed for {dataset['name']}.")
    manifest = read_json(manifest_path)
    for name, expected in manifest["files"].items():
        file = resolve_inside(bundle, name)
        if not file.is_file() or sha256_file(file) != expected:
            raise ProtocolError(f"Bundle file changed for {dataset['name']}: {name}")
    if sha256_file(bundle / "model.joblib") != manifest["model_sha256"]:
        raise ProtocolError(f"Model hash changed for {dataset['name']}.")
    report = read_json(bundle / "report.json")
    if (report.get("test_data_used_for_selection") is not False or
        report.get("settings") != plan["settings"] or
        report.get("metric") != dataset["primary_metric"] or
        report.get("selected_pipeline") != receipt["selected_pipeline"] or
        report.get("selection", {}).get("full_fidelity_only") is not True or
        report.get("validation_score_kind") != "selection_cv"):
        raise ProtocolError(f"Model selection provenance is invalid for {dataset['name']}.")
    return bundle


def seal_models(repo, out):
    out = Path(out)
    plan = verify_plan(repo, out)
    if (out / "sealed_models.json").exists() or (out / "evaluation_started.json").exists():
        raise ProtocolError("Models were already sealed or TEST evaluation began.")
    entries = []
    for dataset in plan["datasets"]:
        folder = run_dir(out, dataset["name"])
        receipt = _verify_training_receipt(plan, dataset, folder)
        entry = {"dataset": dataset["name"], "terminal_status": receipt["terminal_status"],
                 "receipt_sha256": sha256_file(folder / "train_complete.json"), "bundle_files": None}
        if receipt["terminal_status"] == "complete":
            entry["bundle_files"] = _bundle_files(_verify_bundle(plan, dataset, folder, receipt))
        entries.append(entry)
    seal = document(stage="seal", sealed_utc=now(), plan_sha256=plan["plan_sha256"],
                    all_training_terminal=True, test_files_opened=False, entries=entries,
                    successful_models=sum(e["terminal_status"] == "complete" for e in entries),
                    failed_models=sum(e["terminal_status"] == "failed" for e in entries))
    seal["seal_sha256"] = digest(seal)
    write_json(out / "sealed_models.json", seal, exclusive=True)
    return seal


def verify_seal(repo, out):
    out = Path(out)
    plan = verify_plan(repo, out)
    if not (out / "sealed_models.json").is_file():
        raise ProtocolError("All seven training outcomes must be sealed before TEST access.")
    seal = read_json(out / "sealed_models.json")
    if (seal.get("seal_sha256") != digest({k: v for k, v in seal.items() if k != "seal_sha256"}) or
        seal.get("plan_sha256") != plan["plan_sha256"] or
        seal.get("all_training_terminal") is not True or
        tuple(e["dataset"] for e in seal["entries"]) != DATASETS):
        raise ProtocolError("The all-task model seal is invalid or changed.")
    for dataset, entry in zip(plan["datasets"], seal["entries"]):
        folder = run_dir(out, dataset["name"])
        receipt = _verify_training_receipt(plan, dataset, folder)
        if sha256_file(folder / "train_complete.json") != entry["receipt_sha256"]:
            raise ProtocolError(f"Sealed training receipt changed: {dataset['name']}")
        if receipt["terminal_status"] != entry["terminal_status"]:
            raise ProtocolError(f"Sealed terminal status changed: {dataset['name']}")
        if receipt["terminal_status"] == "complete":
            bundle = _verify_bundle(plan, dataset, folder, receipt)
            if _bundle_files(bundle) != entry["bundle_files"]:
                raise ProtocolError(f"Sealed bundle changed: {dataset['name']}")
    return plan, seal


def _load_bundle(path):
    from paretosignal.automl.artifacts import load_bundle
    return load_bundle(path)


def prediction_analysis(actual, predicted, task, training_targets=None):
    import numpy as np
    from sklearn import metrics
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim != 1 or predicted.shape != actual.shape or not len(actual):
        raise ProtocolError("Prediction and target shapes differ.")
    if task == "classification":
        actual, predicted = actual.astype(str), predicted.astype(str)
        labels = sorted(set(actual) | set(predicted))
        confusion = metrics.confusion_matrix(actual, predicted, labels=labels)
        per_class = []
        for index, label in enumerate(labels):
            support, predicted_count, correct = int(confusion[index].sum()), int(confusion[:, index].sum()), int(confusion[index, index])
            per_class.append({"label": label, "support": support, "predicted_count": predicted_count,
                              "correct": correct, "errors": support - correct,
                              "recall": correct / support if support else None,
                              "precision": correct / predicted_count if predicted_count else 0.0})
        errors = np.flatnonzero(actual != predicted).tolist()
        scores = {"accuracy": float(metrics.accuracy_score(actual, predicted)),
                  "balanced_accuracy": float(metrics.balanced_accuracy_score(actual, predicted)),
                  "f1_macro": float(metrics.f1_score(actual, predicted, average="macro", zero_division=0)),
                  "n": len(actual), "correct": len(actual) - len(errors), "errors": len(errors)}
        analysis = {"labels": labels, "confusion_matrix": confusion.tolist(), "per_class": per_class,
                    "error_row_indices": errors,
                    "largest_confusions": sorted([{"actual": labels[i], "predicted": labels[j], "count": int(confusion[i, j])}
                         for i in range(len(labels)) for j in range(len(labels)) if i != j and confusion[i, j]],
                         key=lambda x: (-x["count"], x["actual"], x["predicted"]))[:10]}
        rows = [{"row_index": i, "actual": a, "prediction": p, "correct": bool(a == p)}
                for i, (a, p) in enumerate(zip(actual, predicted))]
    else:
        actual, predicted = actual.astype(float), predicted.astype(float)
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise ProtocolError("Regression labels and predictions must be finite.")
        residual = predicted - actual
        absolute, square = np.abs(residual), residual ** 2
        scores = {"rmse": float(np.sqrt(np.mean(square))), "mae": float(np.mean(absolute)),
                  "r2": float(metrics.r2_score(actual, predicted)) if len(actual) > 1 else None, "n": len(actual)}
        rows = [{"row_index": i, "actual": float(a), "prediction": float(p),
                 "signed_error": float(residual[i]), "absolute_error": float(absolute[i]),
                 "squared_error": float(square[i])} for i, (a, p) in enumerate(zip(actual, predicted))]
        worst = np.argsort(-square, kind="stable")
        tail_n = max(1, math.ceil(0.1 * len(actual)))
        analysis = {"mean_signed_error": float(np.mean(residual)), "median_absolute_error": float(np.median(absolute)),
                    "p90_absolute_error": float(np.quantile(absolute, 0.9)), "max_absolute_error": float(absolute.max()),
                    "worst_decile_rows": tail_n, "worst_decile_squared_error_fraction": float(square[worst[:tail_n]].sum() / square.sum()) if square.sum() else 0.0,
                    "largest_errors": [rows[int(i)] for i in worst[:10]]}
        if training_targets and {"min", "max"}.issubset(training_targets):
            outside = (actual < training_targets["min"]) | (actual > training_targets["max"])
            analysis["outside_train_target_range"] = {"train_min": training_targets["min"], "train_max": training_targets["max"],
                "count": int(outside.sum()), "rmse": float(np.sqrt(np.mean(square[outside]))) if outside.any() else None,
                "mae": float(absolute[outside].mean()) if outside.any() else None}
    return scores, analysis, rows


def _verify_evaluation(plan, seal, dataset, folder):
    result = read_json(folder / "evaluation.json")
    if (result.get("plan_sha256") != plan["plan_sha256"] or result.get("seal_sha256") != seal["seal_sha256"] or
        result.get("dataset") != dataset["name"] or result.get("evidence_class") != EVIDENCE or
        result.get("model_refitted") is not False or
        result.get("status") not in {"complete", "failed", "skipped_training_failed"}):
        raise ProtocolError(f"Invalid evaluation receipt for {dataset['name']}.")
    if result["status"] == "complete":
        if result.get("test_sha256") != dataset["test"]["sha256"] or not result.get("metrics"):
            raise ProtocolError(f"Invalid TEST identity or score for {dataset['name']}.")
        if sha256_file(folder / "test_predictions.csv.gz") != result["predictions_sha256"]:
            raise ProtocolError(f"Frozen TEST predictions changed for {dataset['name']}.")
    elif result.get("metrics") is not None:
        raise ProtocolError("An unsuccessful evaluation cannot supply a primary score.")
    return result


def evaluate_all(repo, out):
    repo, out = Path(repo), Path(out)
    # This verifies every training receipt and every successful bundle before the
    # first TEST file can be opened, including on a resumed evaluation.
    plan, seal = verify_seal(repo, out)
    marker = out / "evaluation_started.json"
    if marker.exists():
        opened = read_json(marker)
        if opened.get("plan_sha256") != plan["plan_sha256"] or opened.get("seal_sha256") != seal["seal_sha256"]:
            raise ProtocolError("TEST access marker belongs to another frozen run.")
    else:
        write_json(marker, document(stage="evaluate", started_utc=now(),
                   plan_sha256=plan["plan_sha256"], seal_sha256=seal["seal_sha256"]), exclusive=True)
    started = time.monotonic()
    for dataset in plan["datasets"]:
        folder = run_dir(out, dataset["name"])
        if (folder / "evaluation.json").exists():
            _verify_evaluation(plan, seal, dataset, folder)
            continue
        receipt = read_json(folder / "train_complete.json")
        result = document(stage="evaluate", dataset=dataset["name"], plan_sha256=plan["plan_sha256"],
                          seal_sha256=seal["seal_sha256"], completed_utc=now(), model_refitted=False,
                          test_data_used_for_selection=False, metrics=None, test_access_attempted=False)
        if receipt["terminal_status"] == "failed":
            result.update(status="skipped_training_failed", error=receipt.get("error"))
        else:
            with (folder / "evaluate.log").open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
                print(EVIDENCE_LABEL, flush=True)
                try:
                    import pandas as pd
                    bundle = _load_bundle(folder / receipt["bundle"])
                    result["test_access_attempted"] = True
                    path = verify_data_file(repo, dataset["test"])
                    data = read_dataset(path)
                    if data.X.shape != (dataset["n_test"], dataset["n_features"]) or len(data.y) != dataset["n_test"]:
                        raise ProtocolError("TEST shape differs from the archived manifest.")
                    prediction_started = time.monotonic()
                    predictions = bundle.predict(data.X)
                    prediction_seconds = time.monotonic() - prediction_started
                    scores, errors, rows = prediction_analysis(data.y, predictions, dataset["task"], receipt.get("target_summary"))
                    frame = pd.DataFrame([{"evidence_class": EVIDENCE, "dataset": dataset["name"], **row} for row in rows])
                    frame.to_csv(folder / "test_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
                    result.update(status="complete", test_sha256=dataset["test"]["sha256"],
                        metrics=scores, error_analysis=errors, predict_wall_s=prediction_seconds,
                        predictions_sha256=sha256_file(folder / "test_predictions.csv.gz"),
                        prediction_timing="One complete batch on this host, including transforms; not a deployment guarantee.")
                except Exception as exc:
                    traceback.print_exc()
                    result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        result["completed_utc"] = now()
        write_json(folder / "evaluation.json", result, exclusive=True)
        print(json.dumps(document(stage="evaluation_progress", dataset=dataset["name"], status=result["status"])), flush=True)
    verify_seal(repo, out)
    terminal = document(stage="evaluate", completed_utc=now(), plan_sha256=plan["plan_sha256"],
                        seal_sha256=seal["seal_sha256"], phase_wall_s=time.monotonic() - started,
                        evaluations={d["name"]: sha256_file(run_dir(out, d["name"]) / "evaluation.json") for d in plan["datasets"]})
    if not (out / "evaluation_complete.json").exists():
        write_json(out / "evaluation_complete.json", terminal, exclusive=True)
    return terminal


def point_comparison(value, reference, metric, tolerance=1e-12):
    if value is None:
        return {"raw_difference": None, "improvement_margin": None, "matches_or_exceeds": False, "status": "unscored"}
    raw = float(value) - float(reference)
    improvement = raw if metric == "accuracy" else -raw
    return {"raw_difference": raw, "improvement_margin": improvement,
            "matches_or_exceeds": improvement >= -tolerance,
            "status": "matches_or_exceeds_point" if improvement >= -tolerance else "below_point"}


def coverage_report(report, trace):
    complete = [row for row in trace if row.get("status") == "complete" and row.get("stage") != "screen"]
    attempted_ids = {row.get("pipeline_id", row.get("id")) for row in trace}
    completed_ids = {row.get("pipeline_id", row.get("id")) for row in complete}
    failures = [row for row in trace if row.get("status") not in {"complete", "pruned"}]
    return {"catalogue_templates": report.get("catalogue", {}).get("total_for_task"),
            "available_compatible_templates": report.get("catalogue", {}).get("available_compatible"),
            "shortlisted_templates": report.get("catalogue", {}).get("shortlisted"),
            "attempted_configurations": len(trace), "attempted_distinct_pipeline_ids": len(attempted_ids - {None}),
            "full_cv_completed_configurations": len(complete), "full_cv_completed_distinct_pipeline_ids": len(completed_ids - {None}),
            "attempted_families": sorted({str(row.get("family")) for row in trace if row.get("family")}),
            "full_cv_completed_families": sorted({str(row.get("family")) for row in complete if row.get("family")}),
            "status_counts": dict(Counter(row.get("status", "unknown") for row in trace)),
            "stage_counts": dict(Counter(row.get("stage", "unknown") for row in trace)),
            "failures": [{key: row.get(key) for key in ("pipeline_id", "family", "stage", "status", "error", "elapsed_s")} for row in failures],
            "excluded_templates": report.get("catalogue", {}).get("excluded", [])}


def summarize(repo, out):
    out = Path(out)
    plan, seal = verify_seal(repo, out)
    completion = read_json(out / "evaluation_complete.json")
    if completion.get("plan_sha256") != plan["plan_sha256"] or completion.get("seal_sha256") != seal["seal_sha256"]:
        raise ProtocolError("The completed evaluation does not belong to this sealed run.")
    rows, recalls, regression_rows, coverage_rows = [], [], [], []
    errors, coverage = {}, {}
    for dataset in plan["datasets"]:
        folder = run_dir(out, dataset["name"])
        if sha256_file(folder / "evaluation.json") != completion["evaluations"].get(dataset["name"]):
            raise ProtocolError(f"Completed evaluation changed: {dataset['name']}")
        evaluation = _verify_evaluation(plan, seal, dataset, folder)
        training = read_json(folder / "train_complete.json")
        scores = evaluation.get("metrics") or {}
        value = scores.get(dataset["primary_metric"])
        publication = point_comparison(value, dataset["published_value"], dataset["primary_metric"])
        old = point_comparison(value, dataset["v13_value"], dataset["primary_metric"])
        row = {"evidence_class": EVIDENCE, "dataset": dataset["name"], "task": dataset["task"],
               "train_status": training["terminal_status"], "model_status": training.get("model_status"),
               "evaluation_status": evaluation["status"], "metric": dataset["primary_metric"],
               "v14_value": value, "v13_value": dataset["v13_value"], "published_value": dataset["published_value"],
               "v14_minus_published": publication["raw_difference"], "improvement_margin_vs_published": publication["improvement_margin"],
               "matches_or_exceeds_published_point": publication["matches_or_exceeds"], "published_comparison": publication["status"],
               "v14_minus_v13": old["raw_difference"], "matches_or_exceeds_v13_point": old["matches_or_exceeds"],
               "published_models": "; ".join(dataset["published_models"]),
               "selected_pipeline": (training.get("selected_pipeline") or {}).get("pipeline_id"),
               "selected_family": (training.get("selected_pipeline") or {}).get("family"),
               "selected_representation": (training.get("selected_pipeline") or {}).get("representation"),
               "selection_cv_score": training.get("validation_score"),
               "test_minus_selection_cv": value - training["validation_score"] if value is not None and training.get("validation_score") is not None else None,
               "n_train": dataset["n_train"], "n_test": dataset["n_test"], "n_features": dataset["n_features"],
               "known_train_test_overlap_rows": dataset["known_exact_train_test_overlap_rows"],
               "total_training_wall_s": training.get("total_wall_s"), "predict_wall_s": evaluation.get("predict_wall_s"),
               "failure": training.get("error") or evaluation.get("error"), **scores}
        rows.append(row)
        errors[dataset["name"]] = evaluation.get("error_analysis")
        if dataset["task"] == "classification":
            recalls.extend({"evidence_class": EVIDENCE, "dataset": dataset["name"], **item}
                           for item in (evaluation.get("error_analysis") or {}).get("per_class", []))
        elif value is not None:
            analysis = evaluation["error_analysis"]
            regression_rows.append({"evidence_class": EVIDENCE, "dataset": dataset["name"], **scores,
                                    **{k: analysis[k] for k in ("mean_signed_error", "median_absolute_error", "p90_absolute_error", "max_absolute_error", "worst_decile_squared_error_fraction")}})
        report, trace = {}, training.get("partial_search_trace", [])
        if training["terminal_status"] == "complete":
            report = read_json(folder / "bundle/report.json")
            trace = read_json(folder / "bundle/search_trace.json")
        detail = coverage_report(report, trace)
        coverage[dataset["name"]] = detail
        coverage_rows.append({"evidence_class": EVIDENCE, "dataset": dataset["name"],
            "train_status": training["terminal_status"], "total_training_wall_s": training.get("total_wall_s"),
            "search_wall_s": report.get("search", {}).get("elapsed_s"), "budget_s": plan["settings"]["time_budget_s"],
            "peak_worker_tree_rss_mb": report.get("search", {}).get("peak_worker_tree_rss_mb"),
            "predict_wall_s": evaluation.get("predict_wall_s"),
            **{key: detail[key] for key in ("catalogue_templates", "available_compatible_templates", "shortlisted_templates", "attempted_configurations", "attempted_distinct_pipeline_ids", "full_cv_completed_configurations", "full_cv_completed_distinct_pipeline_ids")},
            "failed_configurations": len(detail["failures"]),
            "attempted_families": "; ".join(detail["attempted_families"]),
            "full_cv_completed_families": "; ".join(detail["full_cv_completed_families"])})
    summary = document(stage="summarize", created_utc=now(), plan_sha256=plan["plan_sha256"], seal_sha256=seal["seal_sha256"],
        task_denominator=7, successfully_scored=sum(row["v14_value"] is not None for row in rows),
        matches_or_exceeds_published_point=sum(row["matches_or_exceeds_published_point"] for row in rows),
        matches_or_exceeds_v13_point=sum(row["matches_or_exceeds_v13_point"] for row in rows),
        training_failures=sum(row["train_status"] == "failed" for row in rows),
        evaluation_failures=sum(row["evaluation_status"] == "failed" for row in rows),
        total_training_wall_s=sum(row["total_training_wall_s"] or 0.0 for row in rows),
        training_wall_unknown_tasks=sum(row["total_training_wall_s"] is None for row in rows),
        total_predict_wall_s=sum(row["predict_wall_s"] or 0.0 for row in rows),
        comparisons=rows, limitations=[EVIDENCE_LABEL, plan["protocol"]["comparison"],
            plan["protocol"]["no_equivalence_claim"], plan["protocol"]["cv_interpretation"],
            plan["protocol"]["overlap"], plan["protocol"]["selection_audit"],
            "One fixed seed and one registered operational budget; this is not a budget scaling or routing ablation study."],
        selection_policy_unchanged_after_test=True, history_used=False)
    write_json(out / "public_summary.json", summary)
    write_json(out / "public_error_analysis.json", document(stage="summarize", datasets=errors))
    write_json(out / "public_coverage.json", document(stage="summarize", datasets=coverage))
    write_csv(out / "public_comparisons.csv", rows)
    write_csv(out / "public_per_class_recall.csv", recalls,
              ["evidence_class", "dataset", "label", "support", "predicted_count", "correct", "errors", "recall", "precision"])
    write_csv(out / "public_regression_errors.csv", regression_rows,
              ["evidence_class", "dataset", "rmse", "mae", "r2", "n", "mean_signed_error", "median_absolute_error", "p90_absolute_error", "max_absolute_error", "worst_decile_squared_error_fraction"])
    write_csv(out / "public_compute_coverage.csv", coverage_rows)
    return summary


@contextmanager
def output_lock(out):
    """Prevent simultaneous phases; a crashed process releases its OS lock."""
    import fcntl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".public_protocol.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProtocolError("Another public-protocol phase is running.") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def main(argv=None):
    parser = argparse.ArgumentParser(description=EVIDENCE_LABEL)
    parser.add_argument("phase", choices=("plan", "train", "seal", "evaluate", "summarize"))
    parser.add_argument("--out", type=Path, default=REPO / "reports/v14_validation")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2,
                        help="Concurrent dataset training processes; numerical trials use one thread.")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    try:
        with output_lock(out):
            if args.phase == "plan":
                result = make_plan(REPO, out)
            elif args.phase == "train":
                result = train_all(REPO, out, workers=args.workers)
            elif args.phase == "seal":
                result = seal_models(REPO, out)
            elif args.phase == "evaluate":
                result = evaluate_all(REPO, out)
            else:
                result = summarize(REPO, out)
        print(json.dumps(document(stage=args.phase, status="complete", output=str(out),
                                  plan_sha256=result.get("plan_sha256"),
                                  matches_or_exceeds_published_point=result.get("matches_or_exceeds_published_point"))), flush=True)
        return 0
    except (ProtocolError, FileNotFoundError, KeyError, ValueError) as exc:
        print(json.dumps(document(stage=args.phase, status="blocked", error=str(exc))), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
